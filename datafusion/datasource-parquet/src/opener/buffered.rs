// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::time::Duration;

use arrow::array::{ArrayRef, AsArray, RecordBatch};
use arrow::datatypes::{
    DataType, Int8Type, Int16Type, Int32Type, Int64Type, Schema, SchemaRef, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use bytes::{Bytes, BytesMut};
use datafusion_common::instant::Instant;
use datafusion_common::{
    DataFusionError, Result, internal_datafusion_err, resources_datafusion_err,
};
use datafusion_datasource::morsel::{Morsel, MorselPlan, MorselPlanner};
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_physical_expr::PhysicalExpr;
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_plan::metrics::{
    BaselineMetrics, Count, ExecutionPlanMetricsSet, Gauge, Label, MetricBuilder, Time,
};
use futures::future::{BoxFuture, FutureExt, Shared};
use futures::{StreamExt, TryStreamExt, stream};
use object_store::{ObjectStore, ObjectStoreExt, path::Path};
use parking_lot::Mutex;
use parquet::DecodeResult;
use parquet::arrow::arrow_reader::metrics::ArrowReaderMetrics;
use parquet::arrow::arrow_reader::{
    ArrowReaderMetadata, ParquetRecordBatchReader, RowSelection, RowSelectionPolicy,
    RowSelector,
};
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::arrow::push_decoder::{ParquetPushDecoder, ParquetPushDecoderBuilder};
use parquet::basic::Type as PhysicalType;
use parquet::errors::ParquetError;
use parquet::file::metadata::ParquetMetaData;
use parquet::file::page_index::offset_index::PageLocation;
use parquet::schema::types::ColumnDescriptor;
use tokio::sync::{mpsc, oneshot, watch};

use crate::decoder_projection::DecoderProjection;
use crate::metrics::{
    ByteProgress, ParquetFileMetrics, RowFilterSkippedFullyMatchedMetric,
};
use crate::push_decoder::{RgPlanEntry, RowFilterContext, RowGroupPruner};
use crate::row_filter::PrebuiltRowFilterCandidate;

/// Per-row-group selection compatibility wrapper for `parquet` 59 (which takes
/// `with_row_groups` + `with_row_selection` separately instead of `parquet` 60's
/// `RowGroupSelection`).
#[derive(Debug, Clone)]
pub(super) struct RowGroupSelection {
    rg_index: usize,
    selection: Option<RowSelection>,
}

impl RowGroupSelection {
    pub(super) fn new(rg_index: usize, selection: Option<RowSelection>) -> Self {
        Self {
            rg_index,
            selection,
        }
    }

    pub(super) fn selection(&self) -> Option<&RowSelection> {
        self.selection.as_ref()
    }
}

fn apply_row_group_selections(
    mut builder: ParquetPushDecoderBuilder,
    selections: &[RowGroupSelection],
    metadata: &ParquetMetaData,
) -> ParquetPushDecoderBuilder {
    let rg_indices: Vec<usize> = selections.iter().map(|s| s.rg_index).collect();
    builder = builder.with_row_groups(rg_indices);
    if selections.iter().any(|s| s.selection.is_some()) {
        let mut combined: Vec<RowSelector> = Vec::new();
        for s in selections {
            match &s.selection {
                Some(sel) => combined.extend(sel.iter().copied()),
                None => {
                    let rows = metadata.row_group(s.rg_index).num_rows() as usize;
                    if rows > 0 {
                        combined.push(RowSelector::select(rows));
                    }
                }
            }
        }
        builder = builder.with_row_selection(RowSelection::from(combined));
    }
    builder
}

const DEFAULT_ADAPTIVE_PROBE_RGS_PER_MODE: usize = 2;
const DEFAULT_ADAPTIVE_REPROBE_INTERVAL: usize = 64;
const ADAPTIVE_REPROBE_RGS_PER_MODE: usize = 1;
const MIN_RGS_FOR_ADAPTIVE_PROBE: usize = 12;
const WIDE_NON_PRED_LEAF_THRESHOLD: usize = 8;
const WIDE_BYTE_RATIO_MIN_NON_PRED_LEAVES: usize = 4;
const WIDE_NON_PRED_BYTE_MULTIPLIER: u64 = 9;
const RF_BANDIT_WARMUP: usize = 2;
const RF_BANDIT_EXECUTE_INTERVAL: usize = 16;
const RF_BANDIT_OBSERVE_INTERVAL: usize = 2;
const RF_BANDIT_INITIAL_LIKELINESS: u32 = 100;
const RF_BANDIT_SEED: u64 = 0x517c_c1b7_2722_0a95;

/// Execution mode policy for native morsel per-row-group `RowFilter` vs.
/// `BulkDecode` switching.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AdaptiveRowFilterMode {
    /// Dynamically probe `RowFilter` vs. `BulkDecode` per row group and commit
    /// the lower-cost mode, with periodic re-probing.
    #[default]
    Adaptive,
    /// Always execute surviving row groups in `RowFilter` mode.
    ForceRowFilter,
    /// Always execute surviving row groups in `BulkDecode` mode.
    ForceBulk,
    /// Deterministically alternate `RowFilter` and `BulkDecode` across
    /// successive row groups (for exact parity testing).
    AlternateForTest,
}

/// Configuration for runtime-adaptive per-row-group `RowFilter` vs. `BulkDecode`
/// switching in the native morsel Parquet path.
///
/// Attach via `SessionConfig::with_extension` to override defaults in tests or
/// benchmarks. Only affects the native buffered morsel path; stock `FileStream`
/// never uses it.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct AdaptiveRowFilterConfig {
    /// Mode selection policy (default: [`AdaptiveRowFilterMode::Adaptive`]).
    pub mode: AdaptiveRowFilterMode,
    /// Number of row groups probed per mode before committing (default: 2).
    pub probe_rgs_per_mode: usize,
    /// Re-probe every N committed row groups (`0` disables re-probing; default: 64).
    pub reprobe_interval: usize,
    /// Optional deterministic per-row cost override `(rf_ns_per_row, bulk_ns_per_row)`
    /// for tests so convergence assertions never depend on noisy wall-clock timing.
    pub test_mode_costs_ns_per_row: Option<(u64, u64)>,
}

impl Default for AdaptiveRowFilterConfig {
    fn default() -> Self {
        Self {
            mode: AdaptiveRowFilterMode::Adaptive,
            probe_rgs_per_mode: DEFAULT_ADAPTIVE_PROBE_RGS_PER_MODE,
            reprobe_interval: DEFAULT_ADAPTIVE_REPROBE_INTERVAL,
            test_mode_costs_ns_per_row: None,
        }
    }
}

/// Per-row-group execution mode chosen by [`AdaptiveRowFilterContext`].
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RgFilterMode {
    RowFilter,
    BulkDecode,
}

impl RgFilterMode {
    fn other(self) -> Self {
        match self {
            Self::RowFilter => Self::BulkDecode,
            Self::BulkDecode => Self::RowFilter,
        }
    }
}

/// Callback returning `(is_infallible, heuristic_cost)` for a physical
/// predicate expression over a given schema.
pub type ConjunctAnalyzer =
    Arc<dyn Fn(&Arc<dyn PhysicalExpr>, &Schema) -> (bool, u64) + Send + Sync>;

/// Callback returning `true` for a redundant dynamic range conjunct that can be
/// omitted from row-level `RowFilter` evaluation when an accompanying membership
/// predicate (e.g. a split-block Bloom filter) survives on the same leaf column.
#[doc(hidden)]
pub type RowFilterSkipPredicate =
    Arc<dyn Fn(&Arc<dyn PhysicalExpr>) -> bool + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControllerPhase {
    InitialProbe {
        dispatched_rf: usize,
        dispatched_bulk: usize,
    },
    Committed {
        winner: RgFilterMode,
        rgs_since_probe: usize,
        next_reprobe_interval: usize,
    },
    Reprobe {
        current_winner: RgFilterMode,
        dispatched_rf: usize,
        dispatched_bulk: usize,
    },
}

#[derive(Debug, Default)]
struct ProbeWindowStats {
    rf_samples: usize,
    rf_cost_ns: u128,
    rf_rows: u128,
    rf_output_samples: usize,
    rf_output_rows: u128,
    rf_output_tracked_rows: u128,
    bulk_samples: usize,
    bulk_cost_ns: u128,
    bulk_rows: u128,
    bulk_output_samples: usize,
    bulk_output_rows: u128,
    bulk_output_tracked_rows: u128,
}

impl ProbeWindowStats {
    fn reset(&mut self) {
        *self = Self::default();
    }

    fn rf_cost_per_row(&self) -> f64 {
        self.rf_cost_ns as f64 / self.rf_rows.max(1) as f64
    }

    fn bulk_cost_per_row(&self) -> f64 {
        self.bulk_cost_ns as f64 / self.bulk_rows.max(1) as f64
    }

    /// Observed surviving-row fraction only when every sample in this probe
    /// window reported `output_rows`, preventing partial-reporting bias.
    fn observed_surviving_ratio(&self) -> Option<f64> {
        if self.rf_output_samples != self.rf_samples
            || self.bulk_output_samples != self.bulk_samples
        {
            return None;
        }
        let tracked_in = self
            .rf_output_tracked_rows
            .saturating_add(self.bulk_output_tracked_rows);
        if tracked_in == 0 {
            return None;
        }
        let tracked_out = self
            .rf_output_rows
            .saturating_add(self.bulk_output_rows)
            .min(tracked_in);
        Some(tracked_out as f64 / tracked_in as f64)
    }
}

fn scaled_reprobe_interval(base: usize, ratio: f64) -> usize {
    if base == 0 {
        return 0;
    }
    if ratio >= 2.0 {
        base.saturating_mul(4)
    } else if ratio >= 1.5 {
        base.saturating_mul(2)
    } else {
        base
    }
}

struct ControllerState {
    phase: ControllerPhase,
    epoch: u64,
    stats: ProbeWindowStats,
    last_observed_surviving_ratio: Option<f64>,
}

type CandidateSignature = Arc<Vec<String>>;
type RowFilterOrderKey = (CandidateSignature, u64);

/// Per-file pre-analyzed `RowFilter` ordering plan computed from that file's
/// surviving candidates (after per-file stats elision and constant folding).
enum FileRowFilterPlan {
    /// Permutation disabled (`<= 1` candidate or at least one fallible/volatile
    /// candidate in this file): always preserve exact left-to-right order.
    FixedIdentity(Vec<usize>),
    /// All `>= 2` candidates in this file are strictly infallible: share a
    /// bandit keyed by the exact candidate signature across files with the same
    /// surviving candidate list.
    Adaptive {
        signature: CandidateSignature,
        initial_order: Vec<usize>,
    },
}

fn candidate_list_signature(
    candidates: &[PrebuiltRowFilterCandidate],
) -> CandidateSignature {
    let sig: Vec<String> = candidates
        .iter()
        .map(|cand| {
            let schema = cand.projected_schema();
            let cols: Vec<&str> =
                schema.fields().iter().map(|f| f.name().as_str()).collect();
            let exprs: Vec<String> = cand
                .physical_exprs()
                .iter()
                .map(|e| format!("{e}"))
                .collect();
            format!("cols=[{}];exprs=[{}]", cols.join(","), exprs.join(" AND "))
        })
        .collect();
    Arc::new(sig)
}

fn build_file_row_filter_plan(
    candidates: &[PrebuiltRowFilterCandidate],
    analyzer: Option<&ConjunctAnalyzer>,
) -> FileRowFilterPlan {
    let n = candidates.len();
    if n <= 1 {
        return FileRowFilterPlan::FixedIdentity((0..n).collect());
    }
    let mut costs = Vec::with_capacity(n);
    let mut tiers = Vec::with_capacity(n);
    for cand in candidates {
        let (cand_infallible, cand_cost, cand_tier) = if let Some(analyze) = analyzer {
            let mut inf = true;
            let mut total_cost = 0u64;
            let mut max_tier = 0u8;
            for expr in cand.physical_exprs() {
                let (e_inf, e_cost) = analyze(expr, cand.projected_schema());
                inf &= e_inf;
                total_cost = total_cost.saturating_add(e_cost);
                // Tier 0: cheap fixed-width / null / dynamic / Bloom filters
                // Tier 1: non-pattern string/binary comparisons (`=`, `<>`, range, `IN`)
                // Tier 2: positive `LIKE` pattern predicates (typically selective)
                // Tier 3: negated `NOT LIKE` and regex predicates (typically less selective)
                let e_tier = if e_cost < 25 {
                    0
                } else if e_cost < 150 {
                    1
                } else if e_cost < 220 {
                    2
                } else {
                    3
                };
                max_tier = max_tier.max(e_tier);
            }
            (
                inf,
                if total_cost == 0 { 100 } else { total_cost },
                max_tier,
            )
        } else {
            (!cand.has_fallible(), cand.required_bytes() as u64, 0)
        };
        if !cand_infallible {
            // Exact DuckDB safety invariant: preserve left-to-right order
            // whenever any surviving candidate in this file can throw or is
            // volatile.
            return FileRowFilterPlan::FixedIdentity((0..n).collect());
        }
        costs.push(cand_cost);
        tiers.push(cand_tier);
    }
    let mut initial_order: Vec<usize> = (0..n).collect();
    // Sort by expression cost tier first so cheap fixed-width comparisons and
    // simple string comparisons (e.g. `SearchPhrase <> ''`) evaluate before
    // expensive `LIKE`/regex predicates regardless of compression ratios; within
    // a tier, decode smaller columns first (e.g. Date32 `l_shipdate` before
    // wider join keys), breaking ties by expression cost and original order.
    initial_order.sort_by_key(|&idx| {
        (
            tiers[idx],
            candidates[idx].required_bytes(),
            costs[idx],
            idx,
        )
    });
    FileRowFilterPlan::Adaptive {
        signature: candidate_list_signature(candidates),
        initial_order,
    }
}

struct RowFilterOrderBandit {
    /// Incumbent candidate order used during warmup/execute and for concurrent
    /// RGs dispatched while a bounded trial swap is in flight.
    permutation: Vec<usize>,
    /// Trial candidate order during `observe` (only `RF_BANDIT_OBSERVE_INTERVAL`
    /// RGs are dispatched with this order so concurrent file lanes never flood
    /// a bad swap across 16+ row groups).
    trial_permutation: Vec<usize>,
    trial_dispatched: usize,
    swap_likeliness: Vec<u32>,
    disable_permutations: bool,
    epoch: u64,
    iteration_count: usize,
    swap_idx: usize,
    right_random_border: u32,
    runtime_sum: f64,
    prev_mean: f64,
    observe: bool,
    warmup: bool,
    rng_state: u64,
}

impl RowFilterOrderBandit {
    fn new(initial_order: Vec<usize>) -> Self {
        let n = initial_order.len();
        let pairs = n.saturating_sub(1);
        Self {
            permutation: initial_order,
            trial_permutation: Vec::new(),
            trial_dispatched: 0,
            swap_likeliness: vec![RF_BANDIT_INITIAL_LIKELINESS; pairs],
            disable_permutations: n <= 1,
            epoch: 1,
            iteration_count: 0,
            swap_idx: 0,
            right_random_border: (RF_BANDIT_INITIAL_LIKELINESS as usize * pairs) as u32,
            runtime_sum: 0.0,
            prev_mean: 0.0,
            observe: false,
            warmup: true,
            rng_state: RF_BANDIT_SEED,
        }
    }

    fn next_random_u32(&mut self, upper_exclusive: u32) -> u32 {
        let mut x = self.rng_state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng_state = x;
        let mixed = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
        ((mixed >> 32) as u32) % upper_exclusive
    }

    fn peek_order(&self) -> Vec<usize> {
        self.permutation.clone()
    }

    fn current_order(&mut self) -> (Vec<usize>, Option<u64>) {
        if self.disable_permutations {
            return (self.permutation.clone(), None);
        }
        if self.observe {
            if self.trial_dispatched < RF_BANDIT_OBSERVE_INTERVAL {
                self.trial_dispatched += 1;
                return (self.trial_permutation.clone(), Some(self.epoch));
            }
            // Bounded trial RGs already in flight: keep concurrent file lanes
            // on the proven incumbent order until the trial finishes.
            return (self.permutation.clone(), None);
        }
        (self.permutation.clone(), Some(self.epoch))
    }

    fn report(&mut self, epoch: u64, cost_per_row: f64) {
        if self.disable_permutations || epoch != self.epoch {
            return;
        }
        self.iteration_count += 1;
        self.runtime_sum += cost_per_row;

        if self.warmup {
            if self.iteration_count == RF_BANDIT_WARMUP {
                self.iteration_count = 0;
                self.runtime_sum = 0.0;
                self.observe = false;
                self.warmup = false;
            }
            return;
        }

        if self.observe && self.iteration_count == RF_BANDIT_OBSERVE_INTERVAL {
            let trial_mean = self.runtime_sum / self.iteration_count as f64;
            if self.prev_mean - trial_mean <= 0.0 {
                if self.swap_likeliness[self.swap_idx] > 1 {
                    self.swap_likeliness[self.swap_idx] /= 2;
                }
            } else {
                self.permutation = self.trial_permutation.clone();
                self.swap_likeliness[self.swap_idx] = RF_BANDIT_INITIAL_LIKELINESS;
            }
            self.epoch = self.epoch.wrapping_add(1);
            self.observe = false;
            self.trial_dispatched = 0;
            self.iteration_count = 0;
            self.runtime_sum = 0.0;
        } else if !self.observe && self.iteration_count == RF_BANDIT_EXECUTE_INTERVAL {
            self.prev_mean = self.runtime_sum / self.iteration_count as f64;
            let random_number = self.next_random_u32(self.right_random_border);
            self.swap_idx = (random_number / RF_BANDIT_INITIAL_LIKELINESS) as usize;
            let likeliness =
                random_number - RF_BANDIT_INITIAL_LIKELINESS * self.swap_idx as u32;
            if self.swap_likeliness[self.swap_idx] > likeliness {
                self.trial_permutation = self.permutation.clone();
                self.trial_permutation
                    .swap(self.swap_idx, self.swap_idx + 1);
                self.trial_dispatched = 0;
                self.observe = true;
                self.epoch = self.epoch.wrapping_add(1);
            }
            self.iteration_count = 0;
            self.runtime_sum = 0.0;
        }
    }
}

struct AdaptiveMetrics {
    row_filter_rgs: Count,
    bulk_decode_rgs: Count,
    fast_path_bulk_rgs: Count,
    mode_switches: Count,
}

/// Query-wide runtime-adaptive controller shared across all file lanes and
/// workers of one native buffered Parquet scan.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub struct AdaptiveRowFilterContext {
    config: AdaptiveRowFilterConfig,
    num_files: usize,
    has_dynamic_join_filter: bool,
    /// Optional wider projection `(ProjectionExprs, bulk_schema)` used when
    /// `ParquetScan` narrowed its output schema away from static predicate
    /// columns, so `BulkDecode` row groups still decode predicate columns.
    bulk_projection: Option<(ProjectionExprs, SchemaRef)>,
    analyzer: Option<ConjunctAnalyzer>,
    skip_row_filter_conjunct: Option<RowFilterSkipPredicate>,
    prefer_rf_wave1: bool,
    skip_bulk_probe: bool,
    track_output_selectivity: bool,
    alt_seq: AtomicUsize,
    controller: Mutex<ControllerState>,
    rf_orders: Mutex<HashMap<CandidateSignature, RowFilterOrderBandit>>,
    metrics: AdaptiveMetrics,
}

impl fmt::Debug for AdaptiveRowFilterContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AdaptiveRowFilterContext")
            .field("config", &self.config)
            .field("num_files", &self.num_files)
            .field("has_dynamic_join_filter", &self.has_dynamic_join_filter)
            .field("has_bulk_projection", &self.bulk_projection.is_some())
            .finish_non_exhaustive()
    }
}

impl AdaptiveRowFilterContext {
    pub fn new(
        config: AdaptiveRowFilterConfig,
        num_files: usize,
        has_dynamic_join_filter: bool,
        bulk_projection: Option<(ProjectionExprs, SchemaRef)>,
        analyzer: Option<ConjunctAnalyzer>,
        metrics_set: &ExecutionPlanMetricsSet,
    ) -> Self {
        let metrics = AdaptiveMetrics {
            row_filter_rgs: MetricBuilder::new(metrics_set)
                .counter("adaptive_row_filter_rgs", 0),
            bulk_decode_rgs: MetricBuilder::new(metrics_set)
                .counter("adaptive_bulk_decode_rgs", 0),
            fast_path_bulk_rgs: MetricBuilder::new(metrics_set)
                .counter("adaptive_fast_path_bulk_rgs", 0),
            mode_switches: MetricBuilder::new(metrics_set)
                .counter("adaptive_mode_switches", 0),
        };
        Self {
            config,
            num_files: num_files.max(1),
            has_dynamic_join_filter,
            bulk_projection,
            analyzer,
            skip_row_filter_conjunct: None,
            prefer_rf_wave1: false,
            skip_bulk_probe: false,
            track_output_selectivity: false,
            alt_seq: AtomicUsize::new(0),
            controller: Mutex::new(ControllerState {
                phase: ControllerPhase::InitialProbe {
                    dispatched_rf: 0,
                    dispatched_bulk: 0,
                },
                epoch: 1,
                stats: ProbeWindowStats::default(),
                last_observed_surviving_ratio: None,
            }),
            rf_orders: Mutex::new(HashMap::new()),
            metrics,
        }
    }

    #[doc(hidden)]
    pub fn with_row_filter_skip(mut self, pred: RowFilterSkipPredicate) -> Self {
        self.skip_row_filter_conjunct = Some(pred);
        self
    }

    #[doc(hidden)]
    pub fn with_prefer_rf_wave1(mut self, prefer: bool) -> Self {
        self.prefer_rf_wave1 = prefer;
        self
    }

    #[doc(hidden)]
    pub fn with_skip_bulk_probe(mut self, skip: bool) -> Self {
        self.skip_bulk_probe = skip;
        self
    }

    #[doc(hidden)]
    pub fn with_track_output_selectivity(mut self, track: bool) -> Self {
        self.track_output_selectivity = track;
        self
    }

    fn is_observed_high_pruning(&self) -> bool {
        self.track_output_selectivity
            && self
                .controller
                .lock()
                .last_observed_surviving_ratio
                .is_some_and(|sel| sel <= 0.25)
    }

    pub(crate) fn analyzer(&self) -> Option<&ConjunctAnalyzer> {
        self.analyzer.as_ref()
    }

    pub(crate) fn skip_row_filter_conjunct(&self) -> Option<&RowFilterSkipPredicate> {
        self.skip_row_filter_conjunct.as_ref()
    }

    fn build_file_row_filter_plan(
        &self,
        candidates: &[PrebuiltRowFilterCandidate],
    ) -> FileRowFilterPlan {
        build_file_row_filter_plan(candidates, self.analyzer.as_ref())
    }

    pub(crate) fn bulk_projection(&self) -> Option<&(ProjectionExprs, SchemaRef)> {
        self.bulk_projection.as_ref()
    }

    pub(crate) fn has_dynamic_join_filter(&self) -> bool {
        self.has_dynamic_join_filter
    }

    pub(crate) fn is_force_bulk(&self) -> bool {
        self.config.mode == AdaptiveRowFilterMode::ForceBulk
    }

    fn allows_narrow_bulk_split(&self) -> bool {
        self.config.mode == AdaptiveRowFilterMode::Adaptive
            && self.config.test_mode_costs_ns_per_row.is_none()
            && !self.skip_bulk_probe
            && !self.prefer_rf_wave1
            && !self.has_dynamic_join_filter
    }

    fn assign_bulk_split_rg(self: &Arc<Self>, input_rows: u64) -> RgProbeHandle {
        self.metrics.bulk_decode_rgs.add(1);
        RgProbeHandle {
            controller: Arc::clone(self),
            mode: RgFilterMode::BulkDecode,
            input_rows,
            output_rows: 0,
            has_output_rows: false,
            cpu_ns: 0,
            bytes_fetched: 0,
            track_mode_epoch: None,
            rf_order_key: None,
            finished: false,
        }
    }

    fn assign_rg(
        self: &Arc<Self>,
        can_skip_columns: bool,
        skip_bulk_probe_rg: bool,
        file_surviving_rgs: usize,
        input_rows: u64,
    ) -> RgProbeHandle {
        let (mode, track_mode_epoch) = match self.config.mode {
            AdaptiveRowFilterMode::ForceRowFilter => {
                self.metrics.row_filter_rgs.add(1);
                (RgFilterMode::RowFilter, None)
            }
            AdaptiveRowFilterMode::ForceBulk => {
                self.metrics.bulk_decode_rgs.add(1);
                (RgFilterMode::BulkDecode, None)
            }
            AdaptiveRowFilterMode::AlternateForTest => {
                let seq = self.alt_seq.fetch_add(1, Ordering::Relaxed);
                if seq.is_multiple_of(2) {
                    self.metrics.row_filter_rgs.add(1);
                    (RgFilterMode::RowFilter, None)
                } else {
                    self.metrics.bulk_decode_rgs.add(1);
                    (RgFilterMode::BulkDecode, None)
                }
            }
            AdaptiveRowFilterMode::Adaptive => {
                let probe_target = self.config.probe_rgs_per_mode.max(1);
                let min_rgs_for_probe = probe_target
                    .saturating_mul(4)
                    .max(MIN_RGS_FOR_ADAPTIVE_PROBE);
                let estimated_scan_rgs =
                    file_surviving_rgs.saturating_mul(self.num_files);
                if input_rows == 0 {
                    self.metrics.bulk_decode_rgs.add(1);
                    (RgFilterMode::BulkDecode, None)
                } else if !can_skip_columns {
                    // Fast-path metadata gate: zero non-predicate payload columns,
                    // <= 1 predicate candidate, and no dynamic join filter ->
                    // RowFilter cannot skip any column; BulkDecode is strictly
                    // dominant without probing.
                    self.metrics.fast_path_bulk_rgs.add(1);
                    self.metrics.bulk_decode_rgs.add(1);
                    (RgFilterMode::BulkDecode, None)
                } else if (self.skip_bulk_probe || skip_bulk_probe_rg)
                    && self.config.test_mode_costs_ns_per_row.is_none()
                {
                    self.metrics.row_filter_rgs.add(1);
                    (RgFilterMode::RowFilter, None)
                } else if estimated_scan_rgs < min_rgs_for_probe {
                    // Tiny scan with too few row groups to amortize A/B probing:
                    // execute directly in RowFilter mode.
                    self.metrics.row_filter_rgs.add(1);
                    (RgFilterMode::RowFilter, None)
                } else {
                    let mut guard = self.controller.lock();
                    let ControllerState {
                        phase,
                        epoch: state_epoch,
                        stats,
                        ..
                    } = &mut *guard;
                    let (chosen, epoch) = match phase {
                        ControllerPhase::InitialProbe {
                            dispatched_rf,
                            dispatched_bulk,
                        } => {
                            if *dispatched_rf < probe_target
                                || *dispatched_bulk < probe_target
                            {
                                let mode = if *dispatched_rf <= *dispatched_bulk {
                                    *dispatched_rf += 1;
                                    RgFilterMode::RowFilter
                                } else {
                                    *dispatched_bulk += 1;
                                    RgFilterMode::BulkDecode
                                };
                                (mode, Some(*state_epoch))
                            } else {
                                // All probe RGs are already in flight. Never
                                // over-dispatch slow BulkDecode probes while
                                // waiting: prefer whichever mode has completed
                                // samples faster (or RowFilter as the lower-
                                // regret default while wave 1 finishes).
                                let mode = if stats.rf_samples > 0
                                    && stats.bulk_samples > 0
                                {
                                    if stats.bulk_cost_per_row() < stats.rf_cost_per_row()
                                    {
                                        RgFilterMode::BulkDecode
                                    } else {
                                        RgFilterMode::RowFilter
                                    }
                                } else if self.has_dynamic_join_filter
                                    || self.prefer_rf_wave1
                                {
                                    // Keep wave-1 overflow on RowFilter until both
                                    // probe modes report samples so BulkDecode's
                                    // 1-hop pipeline latency does not override the
                                    // lower-regret RowFilter default.
                                    RgFilterMode::RowFilter
                                } else if stats.bulk_samples > 0 && stats.rf_samples == 0
                                {
                                    RgFilterMode::BulkDecode
                                } else if stats.rf_samples > 0 && stats.bulk_samples == 0
                                {
                                    RgFilterMode::RowFilter
                                } else {
                                    RgFilterMode::BulkDecode
                                };
                                (mode, None)
                            }
                        }
                        ControllerPhase::Committed {
                            winner,
                            rgs_since_probe,
                            next_reprobe_interval,
                        } => {
                            let current = *winner;
                            if *next_reprobe_interval > 0
                                && *rgs_since_probe >= *next_reprobe_interval
                            {
                                let challenger = current.other();
                                *state_epoch = state_epoch.wrapping_add(1);
                                stats.reset();
                                let (dispatched_rf, dispatched_bulk) = match challenger {
                                    RgFilterMode::RowFilter => (1, 0),
                                    RgFilterMode::BulkDecode => (0, 1),
                                };
                                *phase = ControllerPhase::Reprobe {
                                    current_winner: current,
                                    dispatched_rf,
                                    dispatched_bulk,
                                };
                                (challenger, Some(*state_epoch))
                            } else {
                                *rgs_since_probe += 1;
                                (current, None)
                            }
                        }
                        ControllerPhase::Reprobe {
                            current_winner,
                            dispatched_rf,
                            dispatched_bulk,
                        } => {
                            let current = *current_winner;
                            let challenger = current.other();
                            if *dispatched_rf < ADAPTIVE_REPROBE_RGS_PER_MODE
                                || *dispatched_bulk < ADAPTIVE_REPROBE_RGS_PER_MODE
                            {
                                let (chal_cnt, cur_cnt) = match challenger {
                                    RgFilterMode::RowFilter => {
                                        (dispatched_rf, dispatched_bulk)
                                    }
                                    RgFilterMode::BulkDecode => {
                                        (dispatched_bulk, dispatched_rf)
                                    }
                                };
                                let mode = if *chal_cnt < ADAPTIVE_REPROBE_RGS_PER_MODE
                                    && *chal_cnt <= *cur_cnt
                                {
                                    *chal_cnt += 1;
                                    challenger
                                } else {
                                    *cur_cnt += 1;
                                    current
                                };
                                (mode, Some(*state_epoch))
                            } else {
                                (current, None)
                            }
                        }
                    };
                    drop(guard);
                    match chosen {
                        RgFilterMode::RowFilter => self.metrics.row_filter_rgs.add(1),
                        RgFilterMode::BulkDecode => self.metrics.bulk_decode_rgs.add(1),
                    }
                    (chosen, epoch)
                }
            }
        };

        RgProbeHandle {
            controller: Arc::clone(self),
            mode,
            input_rows,
            output_rows: 0,
            has_output_rows: false,
            cpu_ns: 0,
            bytes_fetched: 0,
            track_mode_epoch,
            rf_order_key: None,
            finished: false,
        }
    }

    fn peek_row_filter_order(&self, plan: &FileRowFilterPlan) -> Vec<usize> {
        match plan {
            FileRowFilterPlan::FixedIdentity(identity) => identity.clone(),
            FileRowFilterPlan::Adaptive {
                signature,
                initial_order,
            } => self
                .rf_orders
                .lock()
                .get(signature)
                .map_or_else(|| initial_order.clone(), RowFilterOrderBandit::peek_order),
        }
    }

    fn row_filter_order(
        &self,
        plan: &FileRowFilterPlan,
    ) -> (Vec<usize>, Option<RowFilterOrderKey>) {
        match plan {
            FileRowFilterPlan::FixedIdentity(identity) => (identity.clone(), None),
            FileRowFilterPlan::Adaptive {
                signature,
                initial_order,
            } => {
                let mut orders = self.rf_orders.lock();
                let bandit = orders
                    .entry(Arc::clone(signature))
                    .or_insert_with(|| RowFilterOrderBandit::new(initial_order.clone()));
                let (order, epoch) = bandit.current_order();
                let key = epoch.map(|e| (Arc::clone(signature), e));
                (order, key)
            }
        }
    }

    fn report_mode_sample(
        &self,
        mode: RgFilterMode,
        epoch: u64,
        input_rows: u64,
        output_rows: Option<u64>,
        total_cpu_ns: u64,
        bytes_fetched: u64,
    ) {
        if input_rows == 0 {
            return;
        }
        // Account for both worker CPU (`decode + process + RowFilter`) and
        // compressed I/O bytes fetched (`0.5 ns/byte`), so page-index / column
        // skipping gets credited cleanly without distorting warm-cache CPU.
        let cost_ns = if let Some((rf_per_row, bulk_per_row)) =
            self.config.test_mode_costs_ns_per_row
        {
            let per_row = match mode {
                RgFilterMode::RowFilter => rf_per_row,
                RgFilterMode::BulkDecode => bulk_per_row,
            };
            (per_row as u128).saturating_mul(input_rows as u128)
        } else {
            (total_cpu_ns as u128).saturating_add((bytes_fetched as u128) / 2)
        };
        let probe_target = self.config.probe_rgs_per_mode.max(1);
        let mut state = self.controller.lock();
        if epoch != state.epoch {
            return;
        }
        match mode {
            RgFilterMode::RowFilter => {
                state.stats.rf_samples += 1;
                state.stats.rf_cost_ns = state.stats.rf_cost_ns.saturating_add(cost_ns);
                state.stats.rf_rows =
                    state.stats.rf_rows.saturating_add(input_rows as u128);
                if let Some(out) = output_rows {
                    state.stats.rf_output_samples += 1;
                    state.stats.rf_output_rows =
                        state.stats.rf_output_rows.saturating_add(out as u128);
                    state.stats.rf_output_tracked_rows = state
                        .stats
                        .rf_output_tracked_rows
                        .saturating_add(input_rows as u128);
                }
            }
            RgFilterMode::BulkDecode => {
                state.stats.bulk_samples += 1;
                state.stats.bulk_cost_ns =
                    state.stats.bulk_cost_ns.saturating_add(cost_ns);
                state.stats.bulk_rows =
                    state.stats.bulk_rows.saturating_add(input_rows as u128);
                if let Some(out) = output_rows {
                    state.stats.bulk_output_samples += 1;
                    state.stats.bulk_output_rows =
                        state.stats.bulk_output_rows.saturating_add(out as u128);
                    state.stats.bulk_output_tracked_rows = state
                        .stats
                        .bulk_output_tracked_rows
                        .saturating_add(input_rows as u128);
                }
            }
        }
        match state.phase {
            ControllerPhase::InitialProbe { .. } => {
                if state.stats.rf_samples >= probe_target
                    && state.stats.bulk_samples >= probe_target
                {
                    if let Some(sel) = state.stats.observed_surviving_ratio() {
                        state.last_observed_surviving_ratio = Some(sel);
                    }
                    let rf_cost = state.stats.rf_cost_per_row();
                    let bulk_cost = state.stats.bulk_cost_per_row();
                    let (winner, ratio) = if bulk_cost < rf_cost {
                        (RgFilterMode::BulkDecode, rf_cost / bulk_cost.max(1e-9))
                    } else {
                        (RgFilterMode::RowFilter, bulk_cost / rf_cost.max(1e-9))
                    };
                    let next_reprobe_interval =
                        scaled_reprobe_interval(self.config.reprobe_interval, ratio);
                    state.phase = ControllerPhase::Committed {
                        winner,
                        rgs_since_probe: 0,
                        next_reprobe_interval,
                    };
                    self.metrics.mode_switches.add(1);
                }
            }
            ControllerPhase::Reprobe { current_winner, .. } => {
                if state.stats.rf_samples >= ADAPTIVE_REPROBE_RGS_PER_MODE
                    && state.stats.bulk_samples >= ADAPTIVE_REPROBE_RGS_PER_MODE
                {
                    let observed_sel = state.stats.observed_surviving_ratio();
                    if let Some(sel) = observed_sel {
                        state.last_observed_surviving_ratio = Some(sel);
                    }
                    let rf_cost = state.stats.rf_cost_per_row();
                    let bulk_cost = state.stats.bulk_cost_per_row();
                    // 5% hysteresis margin avoids thrashing on measurement noise.
                    // When already committed to RowFilter on a high-pruning scan
                    // (>= 75% rows pruned), require a stronger 25% win margin for
                    // a 1-RG BulkDecode reprobe to overthrow RowFilter so cross-RG
                    // skew does not spuriously flip mid-scan, while high-selectivity
                    // scans (> 50% passing) still switch cleanly at 5%.
                    let rf_to_bulk_margin =
                        if self.config.test_mode_costs_ns_per_row.is_none()
                            && observed_sel.is_some_and(|sel| sel <= 0.25)
                        {
                            0.75
                        } else {
                            0.95
                        };
                    let new_winner = match current_winner {
                        RgFilterMode::RowFilter => {
                            if bulk_cost < rf_cost * rf_to_bulk_margin {
                                RgFilterMode::BulkDecode
                            } else {
                                RgFilterMode::RowFilter
                            }
                        }
                        RgFilterMode::BulkDecode => {
                            if rf_cost < bulk_cost * 0.95 {
                                RgFilterMode::RowFilter
                            } else {
                                RgFilterMode::BulkDecode
                            }
                        }
                    };
                    let ratio = match new_winner {
                        RgFilterMode::BulkDecode => rf_cost / bulk_cost.max(1e-9),
                        RgFilterMode::RowFilter => bulk_cost / rf_cost.max(1e-9),
                    };
                    if new_winner != current_winner {
                        self.metrics.mode_switches.add(1);
                    }
                    let next_reprobe_interval =
                        scaled_reprobe_interval(self.config.reprobe_interval, ratio);
                    state.phase = ControllerPhase::Committed {
                        winner: new_winner,
                        rgs_since_probe: 0,
                        next_reprobe_interval,
                    };
                }
            }
            ControllerPhase::Committed { .. } => {}
        }
    }

    fn report_rf_order_sample(
        &self,
        signature: &CandidateSignature,
        order_epoch: u64,
        input_rows: u64,
        total_cpu_ns: u64,
        bytes_fetched: u64,
    ) {
        if input_rows == 0 {
            return;
        }
        let cost_ns = (total_cpu_ns as u128).saturating_add((bytes_fetched as u128) / 2);
        let cost_per_row = cost_ns as f64 / input_rows as f64;
        if let Some(bandit) = self.rf_orders.lock().get_mut(signature) {
            bandit.report(order_epoch, cost_per_row);
        }
    }
}

/// Per-row-group telemetry and mode handle carried from file-lane planning
/// through `FilteredRowGroupPlanner` / `BufferedReader` to the pipeline worker.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub struct RgProbeHandle {
    controller: Arc<AdaptiveRowFilterContext>,
    mode: RgFilterMode,
    input_rows: u64,
    output_rows: u64,
    has_output_rows: bool,
    cpu_ns: u64,
    bytes_fetched: u64,
    track_mode_epoch: Option<u64>,
    rf_order_key: Option<RowFilterOrderKey>,
    finished: bool,
}

impl RgProbeHandle {
    /// Lightweight non-reporting handle for subsequent (`slice_idx > 0`)
    /// `BulkDecode` slices of a split row group so workers still route them
    /// through `BulkFilterPlan` without double-counting RG telemetry samples.
    fn bulk_slice(controller: Arc<AdaptiveRowFilterContext>) -> Self {
        Self {
            controller,
            mode: RgFilterMode::BulkDecode,
            input_rows: 0,
            output_rows: 0,
            has_output_rows: false,
            cpu_ns: 0,
            bytes_fetched: 0,
            track_mode_epoch: None,
            rf_order_key: None,
            finished: true,
        }
    }

    pub fn mode(&self) -> RgFilterMode {
        self.mode
    }

    pub fn is_bulk(&self) -> bool {
        self.mode == RgFilterMode::BulkDecode
    }

    pub fn needs_worker_timing(&self) -> bool {
        self.track_mode_epoch.is_some() || self.rf_order_key.is_some()
    }

    /// Record post-filter surviving row count for this row group so
    /// [`AdaptiveRowFilterContext`] can observe pruning selectivity.
    pub fn add_output_rows(&mut self, rows: u64) {
        self.has_output_rows = true;
        self.output_rows = self.output_rows.saturating_add(rows);
    }

    /// Record zero surviving rows on reader-side empty row groups only when
    /// worker-side non-empty row groups also report output rows (avoiding
    /// selectivity bias on dynamic-join or residual-filter scans).
    fn record_zero_output_rows_if_tracked(&mut self) {
        if self.controller.track_output_selectivity {
            self.add_output_rows(0);
        }
    }

    fn add_cpu_ns(&mut self, ns: u64) {
        self.cpu_ns = self.cpu_ns.saturating_add(ns);
    }

    fn add_bytes_fetched(&mut self, bytes: u64) {
        self.bytes_fetched = self.bytes_fetched.saturating_add(bytes);
    }

    fn set_rf_order_key(&mut self, key: Option<RowFilterOrderKey>) {
        self.rf_order_key = key;
    }

    /// Record final worker CPU (`decode + process`) for this row group and
    /// report completed telemetry to [`AdaptiveRowFilterContext`].
    pub fn finish(mut self, worker_cpu_ns: u64) {
        if self.finished {
            return;
        }
        self.finished = true;
        let total_cpu_ns = self.cpu_ns.saturating_add(worker_cpu_ns);
        if let Some(epoch) = self.track_mode_epoch {
            self.controller.report_mode_sample(
                self.mode,
                epoch,
                self.input_rows,
                self.has_output_rows.then_some(self.output_rows),
                total_cpu_ns,
                self.bytes_fetched,
            );
        }
        if let Some((sig, order_epoch)) = self.rf_order_key.take() {
            self.controller.report_rf_order_sample(
                &sig,
                order_epoch,
                self.input_rows,
                total_cpu_ns,
                self.bytes_fetched,
            );
        }
    }
}

struct CaptureSlot {
    active: bool,
    handle: Option<RgProbeHandle>,
}

thread_local! {
    static INTO_STREAM_CAPTURE: RefCell<CaptureSlot> = const {
        RefCell::new(CaptureSlot {
            active: false,
            handle: None,
        })
    };
}

struct CaptureGuard;

impl Drop for CaptureGuard {
    fn drop(&mut self) {
        INTO_STREAM_CAPTURE.with(|cell| {
            let mut slot = cell.borrow_mut();
            slot.active = false;
            slot.handle = None;
        });
    }
}

fn publish_into_stream_handle(handle: RgProbeHandle) -> bool {
    INTO_STREAM_CAPTURE.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.active {
            slot.handle = Some(handle);
            true
        } else {
            false
        }
    })
}

/// Synchronously capture the [`RgProbeHandle`] (if any) emitted by
/// `BufferedReader::into_stream` during `f()`.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
pub fn capture_rg_handle<R>(f: impl FnOnce() -> R) -> (R, Option<RgProbeHandle>) {
    INTO_STREAM_CAPTURE.with(|cell| {
        let mut slot = cell.borrow_mut();
        slot.active = true;
        slot.handle = None;
    });
    let _guard = CaptureGuard;
    let res = f();
    let handle = INTO_STREAM_CAPTURE.with(|cell| cell.borrow_mut().handle.take());
    (res, handle)
}

const DEFAULT_MIN_ROW_GROUP_ROWS: usize = 1 << 20;
const DEFAULT_AUTO_MIN_ROW_GROUP_ROWS: usize = (1 << 18) + 1;
const DEFAULT_TARGET_SLICE_ROWS: usize = 1 << 17;
const DEFAULT_REMOTE_TWO_PHASE_MIN_ROW_GROUP_ROWS: usize = 1_000_000;
const DEFAULT_REMOTE_TWO_PHASE_MIN_SLICE_ROWS: usize = 1 << 19; // 512 Ki
const DEFAULT_NARROW_BULK_SPLIT_MAX_PAYLOAD_BYTES: usize = 32;
const DEFAULT_SPLIT_BUFFER_CAP_BYTES: usize = 256 << 20;
const DEFAULT_MAX_SLICE_COMPRESSED_BYTES: usize = 16 << 20;
const DEFAULT_MAX_COALESCED_REQUEST_BYTES: usize = 1 << 20;
const DEFAULT_PREFETCH_COALESCED_MAX_BYTES: usize = 8 << 20;
const DEFAULT_MAX_PREFETCH_BATCH_BYTES: usize = 64 << 20;
const MIN_SPLIT_CAP_FOR_WORK_UNIT_PREFETCH: usize = 64 << 20;
const MIN_POOL_LIMIT_FOR_WORK_UNIT_PREFETCH: usize = 128 << 20;
const DEFAULT_MAX_DECODED_BYTES: usize = 128 << 20;
const DEFAULT_MAX_DECODE_AMPLIFICATION: f64 = 2.0;

/// Configuration for experimental intra-row-group Parquet morsel splitting.
///
/// Attach via `SessionConfig::with_extension` to override defaults in tests or
/// benchmarks. Only affects the native buffered Parquet morselizer; stock
/// `FileStream` never uses it.
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ParquetSplitConfig {
    /// Enable intra-row-group splitting for eligible large row groups.
    pub enabled: bool,
    /// Minimum row-group row count to consider splitting (default: 1 Mi rows).
    pub min_row_group_rows: usize,
    /// Target rows per sub-row-group slice (default: 128 Ki rows).
    pub target_slice_rows: usize,
    /// Query-wide compressed split-buffer byte cap across in-flight I/O,
    /// brokers, ready readers, and claimed workers (default: 256 MiB).
    pub split_buffer_cap_bytes: usize,
    /// Per-slice compressed byte cap, including dictionary and shared pages
    /// (default: 16 MiB).
    pub max_slice_compressed_bytes: usize,
    /// Maximum coalesced range request size (default: 1 MiB). A single page
    /// larger than this (within `max_slice_compressed_bytes`) is fetched as-is.
    pub max_coalesced_request_bytes: usize,
    /// Conservative per-slice decoded workspace ceiling (default: 128 MiB).
    pub max_decoded_bytes: usize,
    /// Maximum ratio of summed per-slice requested bytes to unique requested
    /// bytes before rejecting a row group (default: 2.0).
    pub max_decode_amplification: f64,
    /// Optional upper bound on total surviving row groups across the scan;
    /// when `Some(limit)`, splitting is skipped once the scan has at least
    /// `limit` surviving row groups (`None` = always split eligible RGs).
    pub max_surviving_row_groups: Option<usize>,
    /// Optional target slice count per row group; when `Some(k)`, scales the
    /// slice row target up to `max(target_slice_rows, rg_rows.div_ceil(k))`
    /// so very large row groups stay near `k` slices (~2–4× workers).
    pub target_slices_per_rg: Option<usize>,
    /// Allow uniform row-range splitting when a row group lacks a Parquet
    /// `OffsetIndex` (sharing compressed column chunks once via the range
    /// broker within `split_buffer_cap_bytes`).
    pub allow_unindexed: bool,
    /// Batch-prefetch ranges across multiple slices of an admitted split row
    /// group into the range broker (bounded by available budget headroom) so
    /// high-latency / remote stores do not pay one sequential round-trip per
    /// slice.
    pub prefetch_rg_ranges: bool,
    /// Allow splitting row groups that require two-phase `RowFilter` execution
    /// (Phase-1 predicate decode + Phase-2 payload fetches). Enabled by default
    /// for both local and remote stores; on remote stores, two-phase splits use
    /// coarser minimum row-group/slice thresholds (`two_phase_min_row_group_rows`,
    /// `two_phase_min_slice_rows`, `two_phase_target_slices_per_rg`) so Phase-2
    /// requests stay well-coalesced while eliminating 1-core starvation on giant
    /// row groups.
    pub split_two_phase_filter: bool,
    /// Optional minimum row-group row count specifically for two-phase
    /// `RowFilter` splits (when `None`, falls back to `min_row_group_rows`).
    pub two_phase_min_row_group_rows: Option<usize>,
    /// Optional minimum rows per slice specifically for two-phase `RowFilter`
    /// splits (when `None`, falls back to `target_slice_rows`).
    pub two_phase_min_slice_rows: Option<usize>,
    /// Optional scan-wide target slice budget specifically for two-phase
    /// `RowFilter` splits (when `None`, falls back to `target_slices_per_rg`).
    pub two_phase_target_slices_per_rg: Option<usize>,
    /// Prefer 1-phase `BulkDecode` splitting for large partially-matched row
    /// groups whose Phase-2 payload is narrow and fixed-width (<= 32 bytes/row),
    /// eliminating Phase-2 remote GET amplification while parallelizing decode,
    /// filter, and downstream operators across all workers.
    pub prefer_bulk_decode_narrow_split: bool,
}

impl Default for ParquetSplitConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            min_row_group_rows: DEFAULT_MIN_ROW_GROUP_ROWS,
            target_slice_rows: DEFAULT_TARGET_SLICE_ROWS,
            split_buffer_cap_bytes: DEFAULT_SPLIT_BUFFER_CAP_BYTES,
            max_slice_compressed_bytes: DEFAULT_MAX_SLICE_COMPRESSED_BYTES,
            max_coalesced_request_bytes: DEFAULT_MAX_COALESCED_REQUEST_BYTES,
            max_decoded_bytes: DEFAULT_MAX_DECODED_BYTES,
            max_decode_amplification: DEFAULT_MAX_DECODE_AMPLIFICATION,
            max_surviving_row_groups: None,
            target_slices_per_rg: None,
            allow_unindexed: false,
            prefetch_rg_ranges: false,
            split_two_phase_filter: true,
            two_phase_min_row_group_rows: None,
            two_phase_min_slice_rows: None,
            two_phase_target_slices_per_rg: None,
            prefer_bulk_decode_narrow_split: false,
        }
    }
}

impl ParquetSplitConfig {
    /// Default adaptive intra-row-group splitting policy used when no explicit
    /// [`ParquetSplitConfig`] extension is attached to `SessionConfig`.
    ///
    /// Splits large surviving row groups (`> 256 Ki` rows) only when the scan
    /// has fewer than `(3 * workers / 4).max(2)` projected surviving row groups,
    /// targeting `~4 * workers` total morsels across the scan (`ceil(4 * workers
    /// / projected_surviving_rgs)` slices per RG) with at least `128 Ki` rows
    /// per slice.
    pub fn adaptive(workers: usize) -> Self {
        Self::adaptive_for_store(workers, true)
    }

    /// Store-aware adaptive intra-row-group splitting policy.
    ///
    /// On local `file://` stores (`is_local == true`), splits both plain and
    /// two-phase `RowFilter` row groups with standard `128 Ki`-row slices.
    /// On remote stores (`is_local == false`):
    /// - Plain, predicate-only, `fully_matched`, `ForceBulk`, and narrow
    ///   fixed-width partially-matched row groups (Case A) split in 1-phase
    ///   mode (`BulkDecode` for partially-matched narrow payloads) with
    ///   coalesced RG-level range prefetching and zero Phase-2 GET amplification.
    /// - Giant (`>= 1M` rows) wide/variable-length two-phase `RowFilter` row
    ///   groups (Case B) split with coarse slices (`>= 512 Ki` rows, bounded to
    ///   `~2 * workers` scan-wide slices) so Phase-2 remote GETs stay
    ///   well-coalesced while eliminating 1-core starvation.
    pub fn adaptive_for_store(workers: usize, is_local: bool) -> Self {
        let max_rgs = (workers.saturating_mul(3) / 4).max(2);
        Self {
            enabled: workers > 1,
            min_row_group_rows: DEFAULT_AUTO_MIN_ROW_GROUP_ROWS,
            target_slice_rows: DEFAULT_TARGET_SLICE_ROWS,
            max_surviving_row_groups: Some(max_rgs),
            target_slices_per_rg: Some(workers.saturating_mul(4)),
            allow_unindexed: true,
            prefetch_rg_ranges: true,
            split_two_phase_filter: true,
            two_phase_min_row_group_rows: (!is_local)
                .then_some(DEFAULT_REMOTE_TWO_PHASE_MIN_ROW_GROUP_ROWS),
            two_phase_min_slice_rows: (!is_local)
                .then_some(DEFAULT_REMOTE_TWO_PHASE_MIN_SLICE_ROWS),
            two_phase_target_slices_per_rg: (!is_local)
                .then_some(workers.saturating_mul(2)),
            prefer_bulk_decode_narrow_split: !is_local,
            ..Self::default()
        }
    }

    pub(super) fn for_two_phase_filter(&self) -> Self {
        let mut cfg = self.clone();
        if let Some(min_rg) = self.two_phase_min_row_group_rows {
            cfg.min_row_group_rows = cfg.min_row_group_rows.max(min_rg);
        }
        if let Some(min_slice) = self.two_phase_min_slice_rows {
            cfg.target_slice_rows = cfg.target_slice_rows.max(min_slice);
            let scale = min_slice.div_ceil(DEFAULT_TARGET_SLICE_ROWS).max(1);
            let scaled_cap = cfg
                .max_slice_compressed_bytes
                .saturating_mul(scale)
                .min(cfg.split_buffer_cap_bytes / 4);
            cfg.max_slice_compressed_bytes =
                cfg.max_slice_compressed_bytes.max(scaled_cap);
        }
        if let Some(two_phase_slices) = self.two_phase_target_slices_per_rg {
            cfg.target_slices_per_rg = Some(match cfg.target_slices_per_rg {
                Some(existing) => existing.min(two_phase_slices),
                None => two_phase_slices,
            });
        }
        cfg
    }

    pub(super) fn effective_target_slice_rows_for_rgs(
        &self,
        total_rows: usize,
        projected_surviving_rgs: usize,
    ) -> usize {
        let base = self.target_slice_rows;
        match self.target_slices_per_rg {
            Some(scan_target_slices) if scan_target_slices > 0 && base > 0 => {
                let per_rg_slices = scan_target_slices
                    .div_ceil(projected_surviving_rgs.max(1))
                    .max(1);
                total_rows.div_ceil(per_rg_slices).max(base)
            }
            _ => base,
        }
    }
}

/// Scan-level context passed from `ParquetScan::start` to
/// `ParquetSource::create_adaptive_buffered_morselizer` via `SessionConfig`
/// extensions so adaptive intra-RG splitting works transparently through
/// wrapping [`FileSource`](datafusion_datasource::file::FileSource)
/// implementations (such as `EvolutionSource`).
///
/// # Public Only for Internal Use:
/// This is not a public API and is for internal use only; see [API policy] for details.
///
/// [API policy]: https://datafusion.apache.org/contributor-guide/api-health.html#internal-public-apis
#[doc(hidden)]
#[derive(Debug, Clone)]
pub struct ParquetSplitScanInfo {
    /// Active morsel worker count for this scan.
    pub workers: usize,
    /// Total files in this scan.
    pub total_files: usize,
    /// Number of concurrent file-opening I/O lanes spawned for this scan.
    pub io_lanes: usize,
    /// True when a predicate or per-file `ParquetAccessPlan` may prune row groups.
    pub may_prune_row_groups: bool,
    /// True when TopN / LimitedDistinct seed gating is active on this scan.
    pub seed_gated: bool,
    /// True when the backing `ObjectStoreUrl` is local (`file://`).
    pub is_local: bool,
    active_lanes: Arc<AtomicUsize>,
    waiting_lanes: Arc<AtomicUsize>,
    wave_settled: Arc<AtomicBool>,
    lanes_exhausted: Arc<AtomicBool>,
    aborted: Arc<AtomicBool>,
    wave_tx: Arc<watch::Sender<u64>>,
    wave_rx: watch::Receiver<u64>,
}

impl ParquetSplitScanInfo {
    pub fn new(
        workers: usize,
        total_files: usize,
        io_lanes: usize,
        may_prune_row_groups: bool,
        seed_gated: bool,
        is_local: bool,
    ) -> Self {
        let (wave_tx, wave_rx) = watch::channel(0u64);
        Self {
            workers,
            total_files,
            io_lanes,
            may_prune_row_groups,
            seed_gated,
            is_local,
            active_lanes: Arc::new(AtomicUsize::new(io_lanes)),
            waiting_lanes: Arc::new(AtomicUsize::new(0)),
            wave_settled: Arc::new(AtomicBool::new(false)),
            lanes_exhausted: Arc::new(AtomicBool::new(false)),
            aborted: Arc::new(AtomicBool::new(false)),
            wave_tx: Arc::new(wave_tx),
            wave_rx,
        }
    }

    /// Record that a `FileWork` lane exited (exhausted files, cancelled, or
    /// errored). If every remaining active lane is waiting on the initial
    /// footer wave (e.g. a wrapping `FileSource` skipped files by returning
    /// `Ok(None)` without calling into `ParquetOpenState`), latch the wave as
    /// settled and wake all waiters so `WaitSplitWave` can never hang.
    pub fn notify_lane_exit(&self) {
        let prev = self.active_lanes.fetch_sub(1, Ordering::SeqCst);
        let new_active = prev.saturating_sub(1);
        let waiting = self.waiting_lanes.load(Ordering::SeqCst);
        if waiting >= new_active {
            self.lanes_exhausted.store(true, Ordering::Release);
            self.wave_settled.store(true, Ordering::Release);
        }
        self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    /// Wake any file lanes waiting on the initial footer-pruning wave when a
    /// sibling lane exits with an error or panic.
    pub fn notify_lane_abort(&self) {
        self.aborted.store(true, Ordering::Release);
        self.wave_settled.store(true, Ordering::Release);
        self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum UnsplitReason {
    Disabled,
    PageIndexDisabled,
    BelowThreshold,
    MetadataOnly,
    UnsupportedColumnType,
    MissingOffsetIndex,
    InvalidOffsetIndex,
    SingleSlice,
    DecodeAmplification,
    SliceCompressedCap,
    BufferCap,
    DecodedWorkspaceCap,
    MemoryPoolCap,
}

impl UnsplitReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::Disabled => "disabled",
            Self::PageIndexDisabled => "page_index_disabled",
            Self::BelowThreshold => "below_threshold",
            Self::MetadataOnly => "metadata_only",
            Self::UnsupportedColumnType => "unsupported_column_type",
            Self::MissingOffsetIndex => "missing_offset_index",
            Self::InvalidOffsetIndex => "invalid_offset_index",
            Self::SingleSlice => "single_slice",
            Self::DecodeAmplification => "decode_amplification",
            Self::SliceCompressedCap => "slice_compressed_cap",
            Self::BufferCap => "buffer_cap",
            Self::DecodedWorkspaceCap => "decoded_workspace_cap",
            Self::MemoryPoolCap => "memory_pool_cap",
        }
    }
}

/// Lazily-registered execution metrics for intra-row-group splitting.
struct SplitMetrics {
    metrics: ExecutionPlanMetricsSet,
    inner: Mutex<SplitMetricsInner>,
}

#[derive(Default)]
struct SplitMetricsInner {
    split_row_groups: Option<Count>,
    unsplit_row_groups: HashMap<UnsplitReason, Count>,
    slices: Option<Count>,
    selected_rows: Option<Count>,
    storage_requests: Option<Count>,
    data_bytes_returned: Option<Count>,
    reused_bytes: Option<Count>,
    reservation_wait: Option<Time>,
    peak_unique_compressed_bytes: Option<Gauge>,
}

impl SplitMetrics {
    fn new(metrics: ExecutionPlanMetricsSet) -> Self {
        Self {
            metrics,
            inner: Mutex::new(SplitMetricsInner::default()),
        }
    }

    fn record_split_rg(&self) {
        let mut inner = self.inner.lock();
        let counter = inner.split_row_groups.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics).counter("parquet_split_row_groups", 0)
        });
        counter.add(1);
    }

    fn record_unsplit_rg(&self, reason: UnsplitReason) {
        let mut inner = self.inner.lock();
        let counter = inner.unsplit_row_groups.entry(reason).or_insert_with(|| {
            MetricBuilder::new(&self.metrics)
                .with_label(Label::new("reason", reason.as_str()))
                .counter("parquet_unsplit_row_groups", 0)
        });
        counter.add(1);
    }

    fn record_slice(&self, selected_rows: usize) {
        let mut inner = self.inner.lock();
        let slices = inner.slices.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics).counter("parquet_split_slices", 0)
        });
        slices.add(1);
        let rows = inner.selected_rows.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics).counter("parquet_split_selected_rows", 0)
        });
        rows.add(selected_rows);
    }

    fn record_storage_fetch(&self, requests: usize, bytes: usize) {
        let mut inner = self.inner.lock();
        let req = inner.storage_requests.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics).counter("parquet_split_storage_requests", 0)
        });
        req.add(requests);
        let returned = inner.data_bytes_returned.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics)
                .counter("parquet_split_data_bytes_returned", 0)
        });
        returned.add(bytes);
    }

    fn record_reused_bytes(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let mut inner = self.inner.lock();
        let reused = inner.reused_bytes.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics).counter("parquet_split_reused_bytes", 0)
        });
        reused.add(bytes);
    }

    fn record_reservation_wait(&self, duration: Duration) {
        if duration.is_zero() {
            return;
        }
        let mut inner = self.inner.lock();
        let wait = inner.reservation_wait.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics)
                .subset_time("parquet_split_reservation_wait", 0)
        });
        wait.add_duration(duration);
    }

    fn update_peak_unique_bytes(&self, peak: usize) {
        let mut inner = self.inner.lock();
        let gauge = inner.peak_unique_compressed_bytes.get_or_insert_with(|| {
            MetricBuilder::new(&self.metrics)
                .gauge("parquet_split_peak_unique_compressed_bytes", 0)
        });
        gauge.set(peak);
    }
}

/// Adaptive low-row-group-count gate shared across all file lanes of one scan.
struct SplitGate {
    threshold: usize,
    total_files: usize,
    wave_size: usize,
    may_prune_row_groups: bool,
    files_pruned: AtomicUsize,
    surviving_rgs: AtomicUsize,
    active_lanes: Arc<AtomicUsize>,
    waiting_lanes: Arc<AtomicUsize>,
    wave_settled: Arc<AtomicBool>,
    lanes_exhausted: Arc<AtomicBool>,
    aborted: Arc<AtomicBool>,
    wave_tx: Arc<watch::Sender<u64>>,
    wave_rx: watch::Receiver<u64>,
}

impl SplitGate {
    fn new(threshold: usize, scan_info: Option<&ParquetSplitScanInfo>) -> Self {
        match scan_info {
            Some(info) => {
                let total_files = info.total_files.max(1);
                let wave_size = info.io_lanes.min(total_files).max(1);
                Self {
                    threshold,
                    total_files,
                    wave_size,
                    may_prune_row_groups: info.may_prune_row_groups,
                    files_pruned: AtomicUsize::new(0),
                    surviving_rgs: AtomicUsize::new(0),
                    active_lanes: Arc::clone(&info.active_lanes),
                    waiting_lanes: Arc::clone(&info.waiting_lanes),
                    wave_settled: Arc::clone(&info.wave_settled),
                    lanes_exhausted: Arc::clone(&info.lanes_exhausted),
                    aborted: Arc::clone(&info.aborted),
                    wave_tx: Arc::clone(&info.wave_tx),
                    wave_rx: info.wave_rx.clone(),
                }
            }
            None => {
                let (wave_tx, wave_rx) = watch::channel(0u64);
                Self {
                    threshold,
                    total_files: 1,
                    wave_size: 1,
                    may_prune_row_groups: false,
                    files_pruned: AtomicUsize::new(0),
                    surviving_rgs: AtomicUsize::new(0),
                    active_lanes: Arc::new(AtomicUsize::new(1)),
                    waiting_lanes: Arc::new(AtomicUsize::new(0)),
                    wave_settled: Arc::new(AtomicBool::new(false)),
                    lanes_exhausted: Arc::new(AtomicBool::new(false)),
                    aborted: Arc::new(AtomicBool::new(false)),
                    wave_tx: Arc::new(wave_tx),
                    wave_rx,
                }
            }
        }
    }

    fn record_file_pruned(&self, file_surviving_rgs: usize) {
        if file_surviving_rgs > 0 {
            self.surviving_rgs
                .fetch_add(file_surviving_rgs, Ordering::AcqRel);
        }
        let pruned = self.files_pruned.fetch_add(1, Ordering::AcqRel) + 1;
        if pruned >= self.wave_size
            || self.surviving_rgs.load(Ordering::Acquire) >= self.threshold
        {
            self.wave_settled.store(true, Ordering::Release);
        }
        self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    fn record_rgs_pruned_late(&self, pruned_count: usize) {
        if pruned_count == 0 {
            return;
        }
        let _ =
            self.surviving_rgs
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    Some(cur.saturating_sub(pruned_count))
                });
        self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
    }

    fn is_wave_settled(&self) -> bool {
        if self.wave_settled.load(Ordering::Acquire) {
            return true;
        }
        if self.aborted.load(Ordering::Acquire)
            || (!self.may_prune_row_groups && self.total_files >= self.threshold)
            || self.surviving_rgs.load(Ordering::Acquire) >= self.threshold
            || self.files_pruned.load(Ordering::Acquire) >= self.wave_size
        {
            self.wave_settled.store(true, Ordering::Release);
            self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
            return true;
        }
        let waiting = self.waiting_lanes.load(Ordering::SeqCst);
        let active = self.active_lanes.load(Ordering::SeqCst);
        if waiting >= active {
            self.lanes_exhausted.store(true, Ordering::Release);
            self.wave_settled.store(true, Ordering::Release);
            self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
            return true;
        }
        false
    }

    fn needs_wave_wait(&self, has_large_rg: bool) -> bool {
        has_large_rg && self.wave_size > 1 && !self.is_wave_settled()
    }

    async fn wait_wave_settled(&self) {
        struct WaveWaiterGuard<'a>(&'a AtomicUsize);
        impl Drop for WaveWaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::SeqCst);
            }
        }
        let _guard = WaveWaiterGuard(&self.waiting_lanes);
        let waiting = self.waiting_lanes.fetch_add(1, Ordering::SeqCst) + 1;
        let active = self.active_lanes.load(Ordering::SeqCst);
        if waiting >= active {
            self.lanes_exhausted.store(true, Ordering::Release);
            self.wave_settled.store(true, Ordering::Release);
            self.wave_tx.send_modify(|v| *v = v.wrapping_add(1));
            return;
        }
        let mut rx = self.wave_rx.clone();
        loop {
            let _ = *rx.borrow_and_update();
            if self.is_wave_settled() {
                return;
            }
            if rx.changed().await.is_err() {
                return;
            }
        }
    }

    fn projected_surviving_rgs(&self) -> usize {
        let surviving = self.surviving_rgs.load(Ordering::Acquire);
        if self.lanes_exhausted.load(Ordering::Acquire) {
            return surviving;
        }
        let pruned = self.files_pruned.load(Ordering::Acquire);
        if pruned >= self.total_files {
            return surviving;
        }
        if pruned == 0 {
            return self.total_files;
        }
        let remaining = self.total_files - pruned;
        surviving.saturating_add(remaining.saturating_mul(surviving).div_ceil(pruned))
    }

    fn should_split_scan(&self) -> bool {
        let surviving = self.surviving_rgs.load(Ordering::Acquire);
        if surviving >= self.threshold {
            return false;
        }
        if self.lanes_exhausted.load(Ordering::Acquire) {
            return true;
        }
        let pruned = self.files_pruned.load(Ordering::Acquire);
        if pruned >= self.total_files {
            return true;
        }
        if !self.may_prune_row_groups && self.total_files >= self.threshold {
            return false;
        }
        self.projected_surviving_rgs() < self.threshold
    }
}

/// Query-wide splitting configuration, budget, and metrics shared across all
/// file lanes of one buffered Parquet scan.
pub(crate) struct SplitContext {
    pub(super) config: ParquetSplitConfig,
    budget: Arc<SplitBudget>,
    metrics: Arc<SplitMetrics>,
    gate: Option<SplitGate>,
}

impl SplitContext {
    #[cfg(test)]
    pub(crate) fn new(
        config: ParquetSplitConfig,
        memory_pool: Option<Arc<dyn MemoryPool>>,
        metrics: ExecutionPlanMetricsSet,
    ) -> Self {
        Self::new_with_scan_info(config, None, memory_pool, metrics)
    }

    pub(crate) fn new_with_scan_info(
        config: ParquetSplitConfig,
        scan_info: Option<&ParquetSplitScanInfo>,
        memory_pool: Option<Arc<dyn MemoryPool>>,
        metrics: ExecutionPlanMetricsSet,
    ) -> Self {
        let metrics = Arc::new(SplitMetrics::new(metrics));
        let budget = Arc::new(SplitBudget::new(
            config.split_buffer_cap_bytes,
            memory_pool,
            Arc::clone(&metrics),
        ));
        let gate = config
            .max_surviving_row_groups
            .map(|threshold| SplitGate::new(threshold, scan_info));
        Self {
            config,
            budget,
            metrics,
            gate,
        }
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.config.enabled && self.config.target_slice_rows > 0
    }

    pub(super) fn record_file_pruned(&self, file_surviving_rgs: usize) {
        if let Some(gate) = &self.gate {
            gate.record_file_pruned(file_surviving_rgs);
        }
    }

    pub(super) fn record_rgs_pruned_late(&self, pruned_count: usize) {
        if let Some(gate) = &self.gate {
            gate.record_rgs_pruned_late(pruned_count);
        }
    }

    pub(super) fn needs_wave_wait(&self, has_large_rg: bool) -> bool {
        self.is_enabled()
            && self
                .gate
                .as_ref()
                .is_some_and(|gate| gate.needs_wave_wait(has_large_rg))
    }

    pub(super) async fn wait_wave_settled(&self) {
        if let Some(gate) = &self.gate {
            gate.wait_wave_settled().await;
        }
    }

    pub(super) fn should_split_scan(&self) -> bool {
        if !self.is_enabled() {
            return false;
        }
        self.gate.as_ref().is_none_or(SplitGate::should_split_scan)
    }

    pub(super) fn projected_surviving_rgs(&self) -> usize {
        self.gate
            .as_ref()
            .map_or(1, SplitGate::projected_surviving_rgs)
            .max(1)
    }

    pub(super) fn effective_target_slice_rows(&self, total_rows: usize) -> usize {
        self.config.effective_target_slice_rows_for_rgs(
            total_rows,
            self.projected_surviving_rgs(),
        )
    }

    /// True when `WorkUnitPrefetcher` can safely run alongside split execution
    /// (requires `prefetch_rg_ranges`, a non-tiny split buffer cap, and either
    /// an unbounded or >= 128 MiB memory pool so bounded-pool tests keep exact
    /// reservation enforcement).
    pub(super) fn allow_work_unit_prefetch(&self) -> bool {
        self.config.prefetch_rg_ranges
            && self.config.split_buffer_cap_bytes >= MIN_SPLIT_CAP_FOR_WORK_UNIT_PREFETCH
            && self
                .budget
                .pool_limit()
                .is_none_or(|limit| limit >= MIN_POOL_LIMIT_FOR_WORK_UNIT_PREFETCH)
    }

    /// Cheap metadata-only check used by `should_load_page_index` to decide
    /// whether loading Offset Indexes solely for splitting is worthwhile.
    pub(super) fn has_index_load_candidate(
        &self,
        metadata: &ParquetMetaData,
        rg_indexes: impl Iterator<Item = usize>,
        reads_leaf: impl Fn(usize) -> bool,
    ) -> bool {
        if !self.should_split_scan() {
            return false;
        }
        let schema_descr = metadata.file_metadata().schema_descr();
        let mut any_leaf = false;
        for leaf_idx in 0..schema_descr.num_columns() {
            if !reads_leaf(leaf_idx) {
                continue;
            }
            any_leaf = true;
            if classify_flat_leaf(&schema_descr.column(leaf_idx)).is_none() {
                return false;
            }
        }
        if !any_leaf {
            return false;
        }
        for rg_idx in rg_indexes {
            let rg = metadata.row_group(rg_idx);
            let Ok(num_rows) = usize::try_from(rg.num_rows()) else {
                continue;
            };
            let effective_target = self.effective_target_slice_rows(num_rows);
            if num_rows < self.config.min_row_group_rows || num_rows <= effective_target {
                continue;
            }
            let all_have_offset = (0..schema_descr.num_columns()).all(|leaf_idx| {
                !reads_leaf(leaf_idx)
                    || rg.column(leaf_idx).offset_index_offset().is_some()
            });
            if all_have_offset {
                return true;
            }
        }
        false
    }
}

struct SplitBudgetState {
    cap: usize,
    pool_limit: Option<usize>,
    live_bytes: usize,
    peak_live_bytes: usize,
    admitted_frontier_bytes: usize,
    admitted_pool_frontier_bytes: usize,
    active_split_lanes: usize,
    waiting_for_memory: usize,
    in_flight_decode_readers: usize,
    in_flight_filter_planners: usize,
    generation: u64,
}

struct SplitBudget {
    state: Mutex<SplitBudgetState>,
    memory_pool: Option<Arc<dyn MemoryPool>>,
    metrics: Arc<SplitMetrics>,
    changed_tx: watch::Sender<u64>,
    changed_rx: watch::Receiver<u64>,
}

impl SplitBudget {
    fn new(
        cap: usize,
        memory_pool: Option<Arc<dyn MemoryPool>>,
        metrics: Arc<SplitMetrics>,
    ) -> Self {
        let pool_limit = memory_pool.as_ref().and_then(|p| match p.memory_limit() {
            MemoryLimit::Finite(limit) => Some(limit),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        });
        let (changed_tx, changed_rx) = watch::channel(0u64);
        Self {
            state: Mutex::new(SplitBudgetState {
                cap,
                pool_limit,
                live_bytes: 0,
                peak_live_bytes: 0,
                admitted_frontier_bytes: 0,
                admitted_pool_frontier_bytes: 0,
                active_split_lanes: 0,
                waiting_for_memory: 0,
                in_flight_decode_readers: 0,
                in_flight_filter_planners: 0,
                generation: 0,
            }),
            memory_pool,
            metrics,
            changed_tx,
            changed_rx,
        }
    }

    fn pool_limit(&self) -> Option<usize> {
        self.state.lock().pool_limit
    }

    /// Conservative non-blocking headroom for batching multiple future slices
    /// into one storage `get_byte_ranges` call while strictly preserving every
    /// admitted lane's full `admitted_frontier_bytes` (Phase-1 + Phase-2 +
    /// decoded workspace) so speculative prefetching can never cause a slice-0
    /// fallback or a mid-RG `ResourcesExhausted` error on this or any peer lane.
    fn prefetch_headroom_bytes(&self) -> usize {
        let state = self.state.lock();
        let cap_avail = state
            .cap
            .saturating_sub(state.live_bytes)
            .saturating_sub(state.admitted_frontier_bytes);
        let pool_avail = match (state.pool_limit, &self.memory_pool) {
            (Some(limit), Some(pool)) => {
                let usable = limit.saturating_mul(3) / 4;
                usable
                    .saturating_sub(pool.reserved())
                    .saturating_sub(state.admitted_pool_frontier_bytes)
            }
            _ => usize::MAX,
        };
        cap_avail
            .min(pool_avail)
            .min(DEFAULT_MAX_PREFETCH_BATCH_BYTES)
    }

    fn try_reserve_for_prefetch(
        self: &Arc<Self>,
        member_lengths: &[usize],
        decoded_estimate: usize,
    ) -> Option<(Vec<SplitBufferLease>, SplitDecodedLease)> {
        let compressed_needed: usize = member_lengths.iter().copied().sum();
        let mut state = self.state.lock();
        if state
            .live_bytes
            .saturating_add(compressed_needed)
            .saturating_add(state.admitted_frontier_bytes)
            > state.cap
        {
            return None;
        }
        if let (Some(limit), Some(pool)) = (state.pool_limit, &self.memory_pool) {
            let usable = limit.saturating_mul(3) / 4;
            if pool
                .reserved()
                .saturating_add(compressed_needed)
                .saturating_add(decoded_estimate)
                .saturating_add(state.admitted_pool_frontier_bytes)
                > usable
            {
                return None;
            }
        }
        let Ok((compressed_res, decoded_res)) =
            self.try_reserve_pool_pair(compressed_needed, decoded_estimate)
        else {
            return None;
        };
        state.live_bytes += compressed_needed;
        let new_peak = if state.live_bytes > state.peak_live_bytes {
            state.peak_live_bytes = state.live_bytes;
            Some(state.peak_live_bytes)
        } else {
            None
        };
        drop(state);
        if let Some(peak) = new_peak {
            self.metrics.update_peak_unique_bytes(peak);
        }
        let leases = self.split_buffer_leases(member_lengths, compressed_res);
        let decoded_lease = SplitDecodedLease {
            budget: Arc::clone(self),
            reservation: decoded_res,
        };
        Some((leases, decoded_lease))
    }

    fn try_reserve_compressed_only(
        self: &Arc<Self>,
        member_lengths: &[usize],
    ) -> Option<Vec<SplitBufferLease>> {
        let compressed_needed: usize = member_lengths.iter().copied().sum();
        if compressed_needed == 0 {
            return Some(self.split_buffer_leases(member_lengths, None));
        }
        let mut state = self.state.lock();
        if state
            .live_bytes
            .saturating_add(compressed_needed)
            .saturating_add(state.admitted_frontier_bytes)
            > state.cap
        {
            return None;
        }
        if let (Some(limit), Some(pool)) = (state.pool_limit, &self.memory_pool) {
            let usable = limit.saturating_mul(3) / 4;
            if pool
                .reserved()
                .saturating_add(compressed_needed)
                .saturating_add(state.admitted_pool_frontier_bytes)
                > usable
            {
                return None;
            }
        }
        let Ok((compressed_res, _)) = self.try_reserve_pool_pair(compressed_needed, 0)
        else {
            return None;
        };
        state.live_bytes += compressed_needed;
        let new_peak = if state.live_bytes > state.peak_live_bytes {
            state.peak_live_bytes = state.live_bytes;
            Some(state.peak_live_bytes)
        } else {
            None
        };
        drop(state);
        if let Some(peak) = new_peak {
            self.metrics.update_peak_unique_bytes(peak);
        }
        Some(self.split_buffer_leases(member_lengths, compressed_res))
    }

    fn signal_change(&self, state: &mut SplitBudgetState) {
        state.generation = state.generation.wrapping_add(1);
        let _ = self.changed_tx.send(state.generation);
    }

    fn frontier_fits(
        state: &SplitBudgetState,
        frontier_bytes: usize,
        pool_frontier_bytes: usize,
    ) -> bool {
        let cap_fits = state.admitted_frontier_bytes.saturating_add(frontier_bytes)
            <= state.cap
            || (state.active_split_lanes == 0 && frontier_bytes <= state.cap);
        let pool_fits = match state.pool_limit {
            Some(limit) => {
                state
                    .admitted_pool_frontier_bytes
                    .saturating_add(pool_frontier_bytes)
                    <= limit
                    || (state.active_split_lanes == 0 && pool_frontier_bytes <= limit)
            }
            None => true,
        };
        cap_fits && pool_fits
    }

    fn try_acquire_frontier(
        self: &Arc<Self>,
        frontier_bytes: usize,
        pool_frontier_bytes: usize,
    ) -> Option<FrontierGuard> {
        let mut state = self.state.lock();
        if Self::frontier_fits(&state, frontier_bytes, pool_frontier_bytes) {
            state.admitted_frontier_bytes += frontier_bytes;
            state.admitted_pool_frontier_bytes += pool_frontier_bytes;
            state.active_split_lanes += 1;
            Some(FrontierGuard {
                budget: Arc::clone(self),
                frontier_bytes,
                pool_frontier_bytes,
            })
        } else {
            None
        }
    }

    async fn acquire_frontier(
        self: &Arc<Self>,
        frontier_bytes: usize,
        pool_frontier_bytes: usize,
    ) -> Result<FrontierGuard> {
        let mut rx = self.changed_rx.clone();
        let mut wait_start: Option<Instant> = None;
        loop {
            let seen = {
                let mut state = self.state.lock();
                if frontier_bytes > state.cap {
                    return Err(resources_datafusion_err!(
                        "Parquet split frontier ({frontier_bytes} bytes) exceeds split buffer cap ({} bytes)",
                        state.cap
                    ));
                }
                if let Some(limit) = state.pool_limit
                    && pool_frontier_bytes > limit
                {
                    return Err(resources_datafusion_err!(
                        "Parquet split pool frontier ({pool_frontier_bytes} bytes) exceeds memory pool limit ({limit} bytes)"
                    ));
                }
                if Self::frontier_fits(&state, frontier_bytes, pool_frontier_bytes) {
                    state.admitted_frontier_bytes += frontier_bytes;
                    state.admitted_pool_frontier_bytes += pool_frontier_bytes;
                    state.active_split_lanes += 1;
                    if let Some(start) = wait_start {
                        self.metrics.record_reservation_wait(start.elapsed());
                    }
                    return Ok(FrontierGuard {
                        budget: Arc::clone(self),
                        frontier_bytes,
                        pool_frontier_bytes,
                    });
                }
                state.generation
            };
            wait_start.get_or_insert_with(Instant::now);
            let _ = rx.wait_for(|&g| g != seen).await;
        }
    }

    /// Reserve compressed bytes for Phase-1 (`coalesced_lengths`), pre-reserved
    /// Phase-2 headroom (`phase2_budget_fn`), and decoded workspace bytes
    /// atomically before issuing a file-lane read.
    async fn reserve_for_fetch(
        self: &Arc<Self>,
        coalesced_lengths: &[usize],
        phase2_budget_fn: impl Fn() -> usize,
        decoded_estimate: usize,
    ) -> Result<(Vec<SplitBufferLease>, Phase2BudgetLease, SplitDecodedLease)> {
        let phase1_compressed: usize = coalesced_lengths.iter().copied().sum();
        let mut rx = self.changed_rx.clone();
        let mut wait_start: Option<Instant> = None;
        loop {
            // Compute Phase-2 headroom outside `self.state` lock to prevent
            // lock-order inversion with `AsyncRangeBroker` dropping `TrackedBytes`.
            let phase2_needed = phase2_budget_fn();
            let compressed_needed = phase1_compressed.saturating_add(phase2_needed);
            let wait_guard;
            let seen = {
                let mut state = self.state.lock();
                let cap_ok =
                    state.live_bytes.saturating_add(compressed_needed) <= state.cap;
                if cap_ok {
                    match self.try_reserve_pool_pair(compressed_needed, decoded_estimate)
                    {
                        Ok((mut compressed_res, decoded_res)) => {
                            state.live_bytes += compressed_needed;
                            let new_peak = if state.live_bytes > state.peak_live_bytes {
                                state.peak_live_bytes = state.live_bytes;
                                Some(state.peak_live_bytes)
                            } else {
                                None
                            };
                            drop(state);
                            if let Some(peak) = new_peak {
                                self.metrics.update_peak_unique_bytes(peak);
                            }
                            if let Some(start) = wait_start {
                                self.metrics.record_reservation_wait(start.elapsed());
                            }
                            let phase2_res = if phase2_needed == 0 {
                                None
                            } else if phase1_compressed == 0 {
                                compressed_res.take()
                            } else {
                                compressed_res.as_mut().map(|r| r.split(phase2_needed))
                            };
                            let leases = self
                                .split_buffer_leases(coalesced_lengths, compressed_res);
                            let phase2_lease = Phase2BudgetLease {
                                budget: Arc::clone(self),
                                bytes: phase2_needed,
                                reservation: phase2_res,
                            };
                            let decoded_lease = SplitDecodedLease {
                                budget: Arc::clone(self),
                                reservation: decoded_res,
                            };
                            return Ok((leases, phase2_lease, decoded_lease));
                        }
                        Err(err) => {
                            let can_progress = state.in_flight_decode_readers > 0
                                || state.in_flight_filter_planners > 0
                                || state.active_split_lanes
                                    > state.waiting_for_memory + 1;
                            if !can_progress {
                                self.signal_change(&mut state);
                                return Err(err);
                            }
                        }
                    }
                } else {
                    let can_progress = state.in_flight_decode_readers > 0
                        || state.in_flight_filter_planners > 0
                        || state.active_split_lanes > state.waiting_for_memory + 1;
                    if !can_progress {
                        let cap = state.cap;
                        let live = state.live_bytes;
                        self.signal_change(&mut state);
                        return Err(resources_datafusion_err!(
                            "Parquet split buffer cap exhausted (live={live}, needed={compressed_needed}, cap={cap})"
                        ));
                    }
                }
                state.waiting_for_memory += 1;
                wait_guard = WaitGuard {
                    budget: Arc::clone(self),
                };
                state.generation
            };
            wait_start.get_or_insert_with(Instant::now);
            let _ = rx.wait_for(|&g| g != seen).await;
            drop(wait_guard);
        }
    }

    /// Reserve compressed bytes for a Phase-2 fetch on an already-admitted
    /// filtered slice, carving first from its pre-reserved [`Phase2BudgetLease`]
    /// so Phase-2 normally requires zero new reservations or waiting.
    async fn reserve_phase2_fetch(
        self: &Arc<Self>,
        coalesced_lengths: &[usize],
        phase2_lease: Option<&mut Phase2BudgetLease>,
    ) -> Result<Vec<SplitBufferLease>> {
        let compressed_needed: usize = coalesced_lengths.iter().copied().sum();
        if compressed_needed == 0 {
            return Ok(self.split_buffer_leases(coalesced_lengths, None));
        }
        let (covered_bytes, covered_res) = match phase2_lease {
            Some(lease) => {
                if let Some(leases) = lease.take_leases(coalesced_lengths) {
                    return Ok(leases);
                }
                lease.take_all()
            }
            None => (0, None),
        };
        let overflow = compressed_needed.saturating_sub(covered_bytes);
        if overflow == 0 {
            return Ok(self.split_buffer_leases(coalesced_lengths, covered_res));
        }
        // Keep `covered_bytes` under a drop guard so cancelling or erroring
        // while waiting on overflow releases `live_bytes` and pool reservation.
        let mut covered_guard = Phase2BudgetLease {
            budget: Arc::clone(self),
            bytes: covered_bytes,
            reservation: covered_res,
        };
        // Only reached if Phase-2 needed bytes beyond what admission pre-reserved.
        let mut rx = self.changed_rx.clone();
        let mut wait_start: Option<Instant> = None;
        loop {
            let seen = {
                let mut state = self.state.lock();
                let should_throttle_cap = state.live_bytes.saturating_add(overflow)
                    > state.cap
                    && state.in_flight_decode_readers > 0;
                if !should_throttle_cap {
                    match self.try_reserve_pool_single("ParquetSplitBuffer", overflow) {
                        Ok(overflow_res) => {
                            state.live_bytes += overflow;
                            let new_peak = if state.live_bytes > state.peak_live_bytes {
                                state.peak_live_bytes = state.live_bytes;
                                Some(state.peak_live_bytes)
                            } else {
                                None
                            };
                            drop(state);
                            if let Some(peak) = new_peak {
                                self.metrics.update_peak_unique_bytes(peak);
                            }
                            if let Some(start) = wait_start {
                                self.metrics.record_reservation_wait(start.elapsed());
                            }
                            let (_, covered_res) = covered_guard.take_all();
                            let combined = match (covered_res, overflow_res) {
                                (Some(a), Some(b)) => {
                                    let add = b.size();
                                    drop(b);
                                    a.grow(add);
                                    Some(a)
                                }
                                (Some(a), None) => Some(a),
                                (None, Some(b)) => Some(b),
                                (None, None) => None,
                            };
                            return Ok(
                                self.split_buffer_leases(coalesced_lengths, combined)
                            );
                        }
                        Err(err) => {
                            // Other decode readers or peer filter planners can still
                            // complete and release pool capacity.
                            let can_progress = state.in_flight_decode_readers > 0
                                || state.in_flight_filter_planners > 1;
                            if !can_progress {
                                drop(state);
                                drop(covered_guard);
                                return Err(err);
                            }
                        }
                    }
                }
                state.generation
            };
            wait_start.get_or_insert_with(Instant::now);
            let _ = rx.wait_for(|&g| g != seen).await;
        }
    }

    fn try_reserve_decoded_sync(
        self: &Arc<Self>,
        decoded_estimate: usize,
    ) -> Option<SplitDecodedLease> {
        let res = self
            .try_reserve_pool_single("ParquetSplitDecode", decoded_estimate)
            .ok()?;
        Some(SplitDecodedLease {
            budget: Arc::clone(self),
            reservation: res,
        })
    }

    async fn reserve_decoded(
        self: &Arc<Self>,
        decoded_estimate: usize,
    ) -> Result<SplitDecodedLease> {
        let (_, _, decoded_lease) =
            self.reserve_for_fetch(&[], || 0, decoded_estimate).await?;
        Ok(decoded_lease)
    }

    fn try_reserve_pool_single(
        &self,
        name: &str,
        bytes: usize,
    ) -> Result<Option<MemoryReservation>> {
        let Some(pool) = &self.memory_pool else {
            return Ok(None);
        };
        if bytes == 0 {
            return Ok(None);
        }
        let res = MemoryConsumer::new(name).register(pool);
        res.try_grow(bytes)?;
        Ok(Some(res))
    }

    fn try_reserve_pool_pair(
        &self,
        compressed: usize,
        decoded: usize,
    ) -> Result<(Option<MemoryReservation>, Option<MemoryReservation>)> {
        let compressed_res =
            self.try_reserve_pool_single("ParquetSplitBuffer", compressed)?;
        let decoded_res = self.try_reserve_pool_single("ParquetSplitDecode", decoded)?;
        Ok((compressed_res, decoded_res))
    }

    fn split_buffer_leases(
        self: &Arc<Self>,
        lengths: &[usize],
        mut total_res: Option<MemoryReservation>,
    ) -> Vec<SplitBufferLease> {
        let mut leases = Vec::with_capacity(lengths.len());
        for (idx, &len) in lengths.iter().enumerate() {
            let res = if len == 0 {
                None
            } else if idx + 1 == lengths.len() {
                total_res.take()
            } else {
                total_res.as_mut().map(|r| r.split(len))
            };
            leases.push(SplitBufferLease {
                budget: Arc::clone(self),
                bytes: len,
                reservation: res,
            });
        }
        leases
    }

    fn track_decode_reader(self: &Arc<Self>) -> InFlightReaderGuard {
        self.state.lock().in_flight_decode_readers += 1;
        InFlightReaderGuard {
            budget: Arc::clone(self),
            is_filter: false,
        }
    }

    fn track_filter_planner(self: &Arc<Self>) -> InFlightReaderGuard {
        self.state.lock().in_flight_filter_planners += 1;
        InFlightReaderGuard {
            budget: Arc::clone(self),
            is_filter: true,
        }
    }

    #[cfg(test)]
    fn live_bytes(&self) -> usize {
        self.state.lock().live_bytes
    }

    #[cfg(test)]
    fn admitted_frontier_bytes(&self) -> usize {
        self.state.lock().admitted_frontier_bytes
    }
}

struct WaitGuard {
    budget: Arc<SplitBudget>,
}

impl Drop for WaitGuard {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock();
        state.waiting_for_memory = state.waiting_for_memory.saturating_sub(1);
    }
}

struct FrontierGuard {
    budget: Arc<SplitBudget>,
    frontier_bytes: usize,
    pool_frontier_bytes: usize,
}

impl Drop for FrontierGuard {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock();
        state.admitted_frontier_bytes = state
            .admitted_frontier_bytes
            .saturating_sub(self.frontier_bytes);
        state.admitted_pool_frontier_bytes = state
            .admitted_pool_frontier_bytes
            .saturating_sub(self.pool_frontier_bytes);
        state.active_split_lanes = state.active_split_lanes.saturating_sub(1);
        self.budget.signal_change(&mut state);
    }
}

struct SplitBufferLease {
    budget: Arc<SplitBudget>,
    bytes: usize,
    reservation: Option<MemoryReservation>,
}

impl Drop for SplitBufferLease {
    fn drop(&mut self) {
        // Release pool reservation first so woken waiters immediately see
        // reclaimed pool capacity.
        self.reservation = None;
        let mut state = self.budget.state.lock();
        state.live_bytes = state.live_bytes.saturating_sub(self.bytes);
        self.budget.signal_change(&mut state);
    }
}

/// Pre-reserved compressed headroom for a filtered slice's Phase-2 output/predicate
/// fetches, carved into [`SplitBufferLease`]s when Phase-2 runs and automatically
/// releasing any unused bytes when the slice finishes or drops.
struct Phase2BudgetLease {
    budget: Arc<SplitBudget>,
    bytes: usize,
    reservation: Option<MemoryReservation>,
}

impl Phase2BudgetLease {
    fn take_leases(&mut self, lengths: &[usize]) -> Option<Vec<SplitBufferLease>> {
        let needed: usize = lengths.iter().copied().sum();
        if needed > self.bytes {
            return None;
        }
        self.bytes -= needed;
        let mut leases = Vec::with_capacity(lengths.len());
        for &len in lengths {
            let res = if len == 0 {
                None
            } else if self.bytes == 0
                && self.reservation.as_ref().is_some_and(|r| r.size() == len)
            {
                self.reservation.take()
            } else {
                self.reservation.as_mut().map(|r| r.split(len))
            };
            leases.push(SplitBufferLease {
                budget: Arc::clone(&self.budget),
                bytes: len,
                reservation: res,
            });
        }
        Some(leases)
    }

    fn take_all(&mut self) -> (usize, Option<MemoryReservation>) {
        let bytes = std::mem::take(&mut self.bytes);
        let res = self.reservation.take();
        (bytes, res)
    }
}

impl Drop for Phase2BudgetLease {
    fn drop(&mut self) {
        if self.bytes == 0 && self.reservation.is_none() {
            return;
        }
        self.reservation = None;
        let mut state = self.budget.state.lock();
        state.live_bytes = state.live_bytes.saturating_sub(self.bytes);
        self.budget.signal_change(&mut state);
    }
}

struct SplitDecodedLease {
    budget: Arc<SplitBudget>,
    reservation: Option<MemoryReservation>,
}

impl Drop for SplitDecodedLease {
    fn drop(&mut self) {
        self.reservation = None;
        let mut state = self.budget.state.lock();
        self.budget.signal_change(&mut state);
    }
}

struct InFlightReaderGuard {
    budget: Arc<SplitBudget>,
    is_filter: bool,
}

impl Drop for InFlightReaderGuard {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock();
        if self.is_filter {
            state.in_flight_filter_planners =
                state.in_flight_filter_planners.saturating_sub(1);
        } else {
            state.in_flight_decode_readers =
                state.in_flight_decode_readers.saturating_sub(1);
        }
        self.budget.signal_change(&mut state);
    }
}

/// Backing buffer owner wrapped via `Bytes::from_owner` so every zero-copy
/// `Bytes::slice` view across broker, ready queue, and worker decode shares
/// one reservation and releases it only when the final owner drops.
///
/// Field drop order is load-bearing: `data` drops before `_lease` so the
/// backing allocation is freed before `SplitBudget::live_bytes` decrements.
struct TrackedBytes {
    data: Bytes,
    _lease: SplitBufferLease,
}

impl AsRef<[u8]> for TrackedBytes {
    fn as_ref(&self) -> &[u8] {
        self.data.as_ref()
    }
}

fn wrap_tracked_bytes(data: Bytes, lease: SplitBufferLease) -> Bytes {
    Bytes::from_owner(TrackedBytes {
        data,
        _lease: lease,
    })
}

/// View returned from a multi-range `get_byte_ranges` call sharing a single
/// [`SplitBufferLease`] across every non-detached view from that call, so
/// object-store coalesced backing allocations stay accounted while any view
/// can still reference them.
struct SharedTrackedBytes {
    data: Bytes,
    _lease: Arc<SplitBufferLease>,
}

impl AsRef<[u8]> for SharedTrackedBytes {
    fn as_ref(&self) -> &[u8] {
        self.data.as_ref()
    }
}

fn wrap_shared_tracked_bytes(data: Bytes, lease: Arc<SplitBufferLease>) -> Bytes {
    Bytes::from_owner(SharedTrackedBytes {
        data,
        _lease: lease,
    })
}

#[derive(Debug, Clone, Copy)]
enum LeafByteWidth {
    Fixed(usize),
    Variable,
}

fn classify_flat_leaf(col_desc: &ColumnDescriptor) -> Option<LeafByteWidth> {
    if col_desc.max_rep_level() != 0
        || col_desc.max_def_level() > 1
        || col_desc.path().parts().len() != 1
    {
        return None;
    }
    match col_desc.physical_type() {
        PhysicalType::BOOLEAN => Some(LeafByteWidth::Fixed(1)),
        PhysicalType::INT32 | PhysicalType::FLOAT => Some(LeafByteWidth::Fixed(4)),
        PhysicalType::INT64 | PhysicalType::DOUBLE => Some(LeafByteWidth::Fixed(8)),
        PhysicalType::INT96 => Some(LeafByteWidth::Fixed(12)),
        PhysicalType::FIXED_LEN_BYTE_ARRAY => usize::try_from(col_desc.type_length())
            .ok()
            .filter(|&n| n > 0)
            .map(LeafByteWidth::Fixed),
        PhysicalType::BYTE_ARRAY => Some(LeafByteWidth::Variable),
    }
}

fn validate_offset_index(
    locations: &[PageLocation],
    total_rows: usize,
    chunk_start: u64,
    chunk_len: u64,
) -> bool {
    if locations.is_empty() || total_rows == 0 {
        return false;
    }
    let Some(chunk_end) = chunk_start.checked_add(chunk_len) else {
        return false;
    };
    if locations[0].first_row_index != 0 {
        return false;
    }
    let mut prev_end = chunk_start;
    let mut prev_row: Option<i64> = None;
    for loc in locations {
        if loc.offset < 0 || loc.compressed_page_size <= 0 || loc.first_row_index < 0 {
            return false;
        }
        let Ok(first_row) = usize::try_from(loc.first_row_index) else {
            return false;
        };
        if first_row >= total_rows {
            return false;
        }
        if let Some(prev) = prev_row
            && loc.first_row_index <= prev
        {
            return false;
        }
        let start = loc.offset as u64;
        let Some(end) = start.checked_add(loc.compressed_page_size as u64) else {
            return false;
        };
        if start < prev_end || end > chunk_end {
            return false;
        }
        prev_end = end;
        prev_row = Some(loc.first_row_index);
    }
    true
}

fn dictionary_range(chunk_start: u64, locations: &[PageLocation]) -> Option<Range<u64>> {
    match locations.first() {
        Some(first) if (first.offset as u64) > chunk_start => {
            Some(chunk_start..first.offset as u64)
        }
        _ => None,
    }
}

#[derive(Debug, Clone)]
struct SliceSpec {
    slice_idx: usize,
    row_range: Range<usize>,
    selection: RowSelection,
    selected_rows: usize,
    all_ranges: Vec<(u64, u64)>,
    pred_ranges: Vec<(u64, u64)>,
    decoded_estimate: usize,
}

fn push_selector(selectors: &mut Vec<RowSelector>, selector: RowSelector) {
    if selector.row_count == 0 {
        return;
    }
    if let Some(last) = selectors.last_mut()
        && last.skip == selector.skip
    {
        last.row_count += selector.row_count;
    } else {
        selectors.push(selector);
    }
}

fn make_range_selection(lo: usize, hi: usize, total_rows: usize) -> RowSelection {
    let mut selectors = Vec::with_capacity(3);
    push_selector(&mut selectors, RowSelector::skip(lo));
    push_selector(&mut selectors, RowSelector::select(hi - lo));
    push_selector(&mut selectors, RowSelector::skip(total_rows - hi));
    RowSelection::from(selectors)
}

/// Choose disjoint row ranges covering `0..total_rows`, snapping each cut to a
/// page boundary that minimizes compressed bytes of straddled pages across
/// `leaf_locations` (breaking ties by proximity to `lo + target_slice_rows`).
///
/// Searches a tight window `[lo + target/2, lo + 3*target/2]` first so slices
/// stay near `target_slice_rows`; widens to `[lo + target/2, lo + 3*target]`
/// only when no page boundary falls in the tight window (e.g., narrow fixed-width
/// columns with 1 MiB pages holding ~256 Ki rows). Falls back to fixed
/// `target_slice_rows` steps when no page boundary exists in either window.
fn choose_aligned_boundaries(
    total_rows: usize,
    target_slice_rows: usize,
    leaf_locations: &[&[PageLocation]],
) -> Vec<Range<usize>> {
    if total_rows == 0 || target_slice_rows == 0 {
        return Vec::new();
    }
    let min_step = (target_slice_rows / 2).max(1);
    let tight_max_step = target_slice_rows.saturating_add(min_step);
    let wide_max_step = target_slice_rows.saturating_mul(3).max(tight_max_step);

    let mut candidates: Vec<usize> = Vec::new();
    for locs in leaf_locations {
        for loc in *locs {
            if let Ok(row) = usize::try_from(loc.first_row_index)
                && row > 0
                && row < total_rows
            {
                candidates.push(row);
            }
        }
    }
    candidates.sort_unstable();
    candidates.dedup();

    let cut_cost = |cut: usize| -> u64 {
        let mut cost = 0u64;
        for locs in leaf_locations {
            let idx = locs.partition_point(|loc| (loc.first_row_index as usize) < cut);
            if idx < locs.len() && (locs[idx].first_row_index as usize) == cut {
                continue;
            }
            if idx > 0 {
                cost =
                    cost.saturating_add(locs[idx - 1].compressed_page_size.max(0) as u64);
            }
        }
        cost
    };

    let best_in_window = |win_lo: usize, win_hi: usize, ideal: usize| -> Option<usize> {
        if win_lo > win_hi {
            return None;
        }
        let start_idx = candidates.partition_point(|&c| c < win_lo);
        let end_idx = candidates.partition_point(|&c| c <= win_hi);
        candidates[start_idx..end_idx]
            .iter()
            .copied()
            .min_by_key(|&c| (cut_cost(c), c.abs_diff(ideal)))
    };

    let mut ranges = Vec::new();
    let mut lo = 0usize;
    while lo < total_rows {
        let remaining = total_rows - lo;
        if remaining <= target_slice_rows
            || (lo > 0 && remaining < target_slice_rows + min_step)
        {
            ranges.push(lo..total_rows);
            break;
        }
        let ideal = lo.saturating_add(target_slice_rows).min(total_rows);
        let win_lo = lo.saturating_add(min_step);
        let max_cut = total_rows.saturating_sub(min_step);
        let tight_hi = lo.saturating_add(tight_max_step).min(max_cut);
        let wide_hi = lo.saturating_add(wide_max_step).min(max_cut);
        let hi = best_in_window(win_lo, tight_hi, ideal)
            .or_else(|| best_in_window(win_lo, wide_hi, ideal))
            .unwrap_or(ideal);
        let hi = hi.max(lo + 1).min(total_rows);
        ranges.push(lo..hi);
        lo = hi;
    }
    ranges
}

fn split_selection_into_slices_with_ranges(
    existing: Option<&RowSelection>,
    total_rows: usize,
    ranges: &[Range<usize>],
) -> Vec<SliceSpec> {
    if total_rows == 0 || ranges.is_empty() {
        return Vec::new();
    }
    let mut slices = Vec::new();
    match existing {
        None => {
            for r in ranges {
                let selection = make_range_selection(r.start, r.end, total_rows);
                slices.push(SliceSpec {
                    slice_idx: slices.len(),
                    row_range: r.clone(),
                    selection,
                    selected_rows: r.end - r.start,
                    all_ranges: Vec::new(),
                    pred_ranges: Vec::new(),
                    decoded_estimate: 0,
                });
            }
        }
        Some(existing) => {
            let mut remaining = existing.clone();
            for r in ranges {
                let chunk = remaining.split_off(r.end - r.start);
                if chunk.selects_any() {
                    let selected_rows = chunk.row_count();
                    let mut selectors = Vec::new();
                    push_selector(&mut selectors, RowSelector::skip(r.start));
                    let mut covered = r.start;
                    for sel in chunk.iter() {
                        covered += sel.row_count;
                        push_selector(&mut selectors, *sel);
                    }
                    if covered < total_rows {
                        push_selector(
                            &mut selectors,
                            RowSelector::skip(total_rows - covered),
                        );
                    }
                    slices.push(SliceSpec {
                        slice_idx: slices.len(),
                        row_range: r.clone(),
                        selection: RowSelection::from(selectors),
                        selected_rows,
                        all_ranges: Vec::new(),
                        pred_ranges: Vec::new(),
                        decoded_estimate: 0,
                    });
                }
            }
        }
    }
    slices
}

#[cfg(test)]
fn split_selection_into_slices(
    existing: Option<&RowSelection>,
    total_rows: usize,
    target_slice_rows: usize,
) -> Vec<SliceSpec> {
    if total_rows == 0 || target_slice_rows == 0 {
        return Vec::new();
    }
    let mut ranges = Vec::new();
    let mut lo = 0;
    while lo < total_rows {
        let hi = (lo + target_slice_rows).min(total_rows);
        ranges.push(lo..hi);
        lo = hi;
    }
    split_selection_into_slices_with_ranges(existing, total_rows, &ranges)
}

struct RowGroupSplitPlan {
    slices: VecDeque<SliceSpec>,
    last_consumer: HashMap<(u64, u64), usize>,
    shared_ranges_per_slice: Vec<Vec<(u64, u64)>>,
    shared_consumer_counts: HashMap<(u64, u64), usize>,
    /// Sorted column-chunk end offsets in this row group; coalescers never
    /// merge across these boundaries so requests stay inside a single
    /// column chunk (and therefore inside a single `WorkUnitPrefetcher` span).
    chunk_boundaries: Vec<u64>,
    frontier_bytes: usize,
    pool_frontier_bytes: usize,
}

#[cfg(test)]
#[expect(clippy::too_many_arguments)]
fn plan_row_group_splits(
    metadata: &ParquetMetaData,
    rg_index: usize,
    existing_selection: Option<&RowSelection>,
    reads_leaf: impl Fn(usize) -> bool,
    is_cached_leaf: impl Fn(usize) -> bool,
    config: &ParquetSplitConfig,
    enable_page_index: bool,
    batch_size: usize,
    pool_limit: Option<usize>,
) -> std::result::Result<RowGroupSplitPlan, UnsplitReason> {
    plan_row_group_splits_with_pred(
        metadata,
        rg_index,
        existing_selection,
        reads_leaf,
        is_cached_leaf,
        |_| false,
        config,
        1,
        enable_page_index,
        batch_size,
        pool_limit,
    )
}

#[expect(clippy::too_many_arguments)]
fn plan_row_group_splits_with_pred(
    metadata: &ParquetMetaData,
    rg_index: usize,
    existing_selection: Option<&RowSelection>,
    reads_leaf: impl Fn(usize) -> bool,
    is_cached_leaf: impl Fn(usize) -> bool,
    is_pred_leaf: impl Fn(usize) -> bool,
    config: &ParquetSplitConfig,
    projected_surviving_rgs: usize,
    enable_page_index: bool,
    batch_size: usize,
    pool_limit: Option<usize>,
) -> std::result::Result<RowGroupSplitPlan, UnsplitReason> {
    if !config.enabled || config.target_slice_rows == 0 {
        return Err(UnsplitReason::Disabled);
    }
    if !enable_page_index && !config.allow_unindexed {
        return Err(UnsplitReason::PageIndexDisabled);
    }
    let rg_meta = metadata.row_group(rg_index);
    let Ok(total_rows) = usize::try_from(rg_meta.num_rows()) else {
        return Err(UnsplitReason::BelowThreshold);
    };
    let effective_target =
        config.effective_target_slice_rows_for_rgs(total_rows, projected_surviving_rgs);
    if total_rows < config.min_row_group_rows || total_rows <= effective_target {
        return Err(UnsplitReason::BelowThreshold);
    }

    let schema_descr = metadata.file_metadata().schema_descr();
    let mut read_leaves: Vec<(usize, LeafByteWidth)> = Vec::new();
    for leaf_idx in 0..schema_descr.num_columns() {
        if !reads_leaf(leaf_idx) {
            continue;
        }
        let Some(byte_width) = classify_flat_leaf(&schema_descr.column(leaf_idx)) else {
            return Err(UnsplitReason::UnsupportedColumnType);
        };
        read_leaves.push((leaf_idx, byte_width));
    }
    if read_leaves.is_empty() {
        return Err(UnsplitReason::MetadataOnly);
    }

    enum LeafRangeKind<'a> {
        Indexed {
            locations: &'a [PageLocation],
            dict_range: Option<Range<u64>>,
        },
        WholeChunk {
            chunk_range: Range<u64>,
        },
    }
    struct LeafOffsetInfo<'a> {
        range_kind: LeafRangeKind<'a>,
        cached: bool,
        is_pred: bool,
        decoded_bytes_per_row: usize,
    }

    // Match `parquet`'s `InMemoryRowGroup` lookup: when an `OffsetIndex` is
    // loaded on `metadata` for this row group, `ParquetPushDecoder` requests
    // page ranges; otherwise it requests whole column chunks.
    let rg_offset_index = metadata
        .offset_index()
        .filter(|idx| !idx.is_empty())
        .and_then(|idx| idx.get(rg_index));
    let use_indexed = match rg_offset_index {
        Some(_) => true,
        None => {
            if !config.allow_unindexed {
                return Err(if !enable_page_index {
                    UnsplitReason::PageIndexDisabled
                } else {
                    UnsplitReason::MissingOffsetIndex
                });
            }
            false
        }
    };

    let mut leaf_offsets: Vec<LeafOffsetInfo<'_>> = Vec::with_capacity(read_leaves.len());
    let mut any_cached_leaf = false;
    let mut total_one_page_scratch: usize = 0;
    for &(leaf_idx, byte_width) in &read_leaves {
        let (chunk_start, chunk_len) = rg_meta.column(leaf_idx).byte_range();
        let chunk_uncompressed =
            rg_meta.column(leaf_idx).uncompressed_size().max(0) as u64;
        let decoded_bytes_per_row = match byte_width {
            LeafByteWidth::Fixed(w) => w.saturating_add(3),
            LeafByteWidth::Variable => {
                let avg = chunk_uncompressed
                    .div_ceil(total_rows.max(1) as u64)
                    .min(usize::MAX as u64) as usize;
                avg.saturating_add(16)
            }
        };
        let cached = is_cached_leaf(leaf_idx);
        let is_pred = is_pred_leaf(leaf_idx);
        any_cached_leaf |= cached;

        if use_indexed {
            let Some(offset_index) = rg_offset_index.and_then(|cols| cols.get(leaf_idx))
            else {
                return Err(UnsplitReason::MissingOffsetIndex);
            };
            let locations = offset_index.page_locations().as_slice();
            if !validate_offset_index(locations, total_rows, chunk_start, chunk_len) {
                return Err(UnsplitReason::InvalidOffsetIndex);
            }
            // ParquetRecordBatchReader decodes one decompressed page per leaf at a
            // time, so size per-slice scratch to one average page per leaf rather
            // than the whole row group's uncompressed size.
            let num_pages = locations.len().max(1) as u64;
            let one_page_uncompressed = chunk_uncompressed
                .div_ceil(num_pages)
                .min(usize::MAX as u64) as usize;
            total_one_page_scratch =
                total_one_page_scratch.saturating_add(one_page_uncompressed);
            leaf_offsets.push(LeafOffsetInfo {
                range_kind: LeafRangeKind::Indexed {
                    locations,
                    dict_range: dictionary_range(chunk_start, locations),
                },
                cached,
                is_pred,
                decoded_bytes_per_row,
            });
        } else {
            let Some(chunk_end) = chunk_start.checked_add(chunk_len) else {
                return Err(UnsplitReason::InvalidOffsetIndex);
            };
            let one_page_uncompressed =
                chunk_uncompressed.min(1 << 20).min(usize::MAX as u64) as usize;
            total_one_page_scratch =
                total_one_page_scratch.saturating_add(one_page_uncompressed);
            leaf_offsets.push(LeafOffsetInfo {
                range_kind: LeafRangeKind::WholeChunk {
                    chunk_range: chunk_start..chunk_end,
                },
                cached,
                is_pred,
                decoded_bytes_per_row,
            });
        }
    }

    let leaf_locations: Vec<&[PageLocation]> = leaf_offsets
        .iter()
        .filter_map(|info| match &info.range_kind {
            LeafRangeKind::Indexed { locations, .. } => Some(*locations),
            LeafRangeKind::WholeChunk { .. } => None,
        })
        .collect();
    let row_ranges =
        choose_aligned_boundaries(total_rows, effective_target, &leaf_locations);
    let mut slices = split_selection_into_slices_with_ranges(
        existing_selection,
        total_rows,
        &row_ranges,
    );
    if slices.len() < 2 {
        return Err(UnsplitReason::SingleSlice);
    }

    // Collect exact per-slice byte ranges (plus batch-boundary expansion only
    // for leaves that RowGroupCache may widen during predicate evaluation) and
    // per-slice decoded workspace estimates.
    let mut per_slice_ranges: Vec<Vec<(u64, u64)>> = Vec::with_capacity(slices.len());
    let mut last_consumer: HashMap<(u64, u64), usize> = HashMap::new();
    let mut consumer_counts: HashMap<(u64, u64), usize> = HashMap::new();
    let mut sum_slice_bytes: usize = 0;

    for slice in &mut slices {
        let slice_batch_rows = batch_size.min(slice.selected_rows.max(1));
        let batch_workspace: usize = leaf_offsets
            .iter()
            .map(|info| slice_batch_rows.saturating_mul(info.decoded_bytes_per_row))
            .fold(0usize, usize::saturating_add);
        let decoded_estimate = batch_workspace.saturating_add(total_one_page_scratch);
        if decoded_estimate > config.max_decoded_bytes {
            return Err(UnsplitReason::DecodedWorkspaceCap);
        }
        slice.decoded_estimate = decoded_estimate;

        let expanded_sel = if use_indexed && any_cached_leaf && batch_size > 0 {
            let exp_lo = (slice.row_range.start / batch_size) * batch_size;
            let exp_hi = slice
                .row_range
                .end
                .div_ceil(batch_size)
                .saturating_mul(batch_size)
                .min(total_rows);
            Some(make_range_selection(exp_lo, exp_hi, total_rows))
        } else {
            None
        };
        let mut ranges = Vec::new();
        let mut pred_ranges = Vec::new();
        let mut seen_in_slice = HashSet::new();
        let mut seen_pred_in_slice = HashSet::new();
        let mut slice_bytes: usize = 0;
        for info in &leaf_offsets {
            match &info.range_kind {
                LeafRangeKind::Indexed {
                    locations,
                    dict_range,
                } => {
                    let sel = if info.cached {
                        expanded_sel.as_ref().unwrap_or(&slice.selection)
                    } else {
                        &slice.selection
                    };
                    let page_ranges = sel.scan_ranges(locations);
                    if page_ranges.is_empty() {
                        continue;
                    }
                    if let Some(dict) = dict_range {
                        let key = (dict.start, dict.end);
                        if seen_in_slice.insert(key) {
                            slice_bytes = slice_bytes
                                .saturating_add((dict.end - dict.start) as usize);
                            ranges.push(key);
                        }
                        if info.is_pred && seen_pred_in_slice.insert(key) {
                            pred_ranges.push(key);
                        }
                    }
                    for r in page_ranges {
                        let key = (r.start, r.end);
                        if seen_in_slice.insert(key) {
                            slice_bytes =
                                slice_bytes.saturating_add((r.end - r.start) as usize);
                            ranges.push(key);
                        }
                        if info.is_pred && seen_pred_in_slice.insert(key) {
                            pred_ranges.push(key);
                        }
                    }
                }
                LeafRangeKind::WholeChunk { chunk_range } => {
                    if chunk_range.start < chunk_range.end {
                        let key = (chunk_range.start, chunk_range.end);
                        if seen_in_slice.insert(key) {
                            slice_bytes = slice_bytes.saturating_add(
                                (chunk_range.end - chunk_range.start) as usize,
                            );
                            ranges.push(key);
                        }
                        if info.is_pred && seen_pred_in_slice.insert(key) {
                            pred_ranges.push(key);
                        }
                    }
                }
            }
        }
        if use_indexed && slice_bytes > config.max_slice_compressed_bytes {
            return Err(UnsplitReason::SliceCompressedCap);
        }
        sum_slice_bytes = sum_slice_bytes.saturating_add(slice_bytes);
        for &key in &ranges {
            last_consumer.insert(key, slice.slice_idx);
            *consumer_counts.entry(key).or_insert(0) += 1;
        }
        slice.all_ranges.clone_from(&ranges);
        slice.pred_ranges = pred_ranges;
        per_slice_ranges.push(ranges);
    }

    let unique_bytes: usize = last_consumer
        .keys()
        .map(|&(start, end)| (end - start) as usize)
        .sum();
    if use_indexed
        && unique_bytes > 0
        && (sum_slice_bytes as f64)
            > config.max_decode_amplification * (unique_bytes as f64)
    {
        return Err(UnsplitReason::DecodeAmplification);
    }

    // Simulate sequential slice progression to compute the exact peak broker
    // frontier (retained shared pages/dicts + incremental miss bytes for one
    // slice + temporary detached copies of newly retained ranges when the same
    // fetch also contains ephemeral ranges) and peak memory-pool footprint.
    let mut cached: HashMap<(u64, u64), usize> = HashMap::new();
    let mut cached_bytes: usize = 0;
    let mut frontier_bytes: usize = 0;
    let mut pool_frontier_bytes: usize = 0;
    for (slice_idx, ranges) in per_slice_ranges.iter().enumerate() {
        let mut new_bytes: usize = 0;
        let mut newly_retained_bytes: usize = 0;
        let mut has_ephemeral_miss = false;
        for &key in ranges {
            if !cached.contains_key(&key) {
                let len = (key.1 - key.0) as usize;
                new_bytes = new_bytes.saturating_add(len);
                if last_consumer[&key] > slice_idx {
                    newly_retained_bytes = newly_retained_bytes.saturating_add(len);
                } else {
                    has_ephemeral_miss = true;
                }
            }
        }
        let extra_detach_bytes = if has_ephemeral_miss {
            newly_retained_bytes
        } else {
            0
        };
        let compressed_at_slice = cached_bytes
            .saturating_add(new_bytes)
            .saturating_add(extra_detach_bytes);
        frontier_bytes = frontier_bytes.max(compressed_at_slice);
        pool_frontier_bytes = pool_frontier_bytes
            .max(compressed_at_slice.saturating_add(slices[slice_idx].decoded_estimate));
        for &key in ranges {
            let last = last_consumer[&key];
            if last > slice_idx && !cached.contains_key(&key) {
                let len = (key.1 - key.0) as usize;
                cached.insert(key, last);
                cached_bytes += len;
            }
        }
        cached.retain(|&key, &mut last| {
            if last <= slice_idx {
                cached_bytes -= (key.1 - key.0) as usize;
                false
            } else {
                true
            }
        });
    }
    if frontier_bytes > config.split_buffer_cap_bytes {
        return Err(UnsplitReason::BufferCap);
    }
    if pool_limit.is_some_and(|limit| pool_frontier_bytes > limit) {
        return Err(UnsplitReason::MemoryPoolCap);
    }

    let shared_consumer_counts: HashMap<(u64, u64), usize> = consumer_counts
        .into_iter()
        .filter(|&(_, count)| count > 1)
        .collect();
    let shared_ranges_per_slice: Vec<Vec<(u64, u64)>> = per_slice_ranges
        .into_iter()
        .map(|ranges| {
            ranges
                .into_iter()
                .filter(|key| shared_consumer_counts.contains_key(key))
                .collect()
        })
        .collect();

    let mut chunk_boundaries: Vec<u64> = rg_meta
        .columns()
        .iter()
        .filter_map(|col| {
            let (start, len) = col.byte_range();
            (len > 0).then(|| start.saturating_add(len))
        })
        .collect();
    chunk_boundaries.sort_unstable();
    chunk_boundaries.dedup();

    Ok(RowGroupSplitPlan {
        slices: slices.into(),
        last_consumer,
        shared_ranges_per_slice,
        shared_consumer_counts,
        chunk_boundaries,
        frontier_bytes,
        pool_frontier_bytes,
    })
}

struct CoalescedRequest {
    range: Range<u64>,
    members: Vec<Range<u64>>,
}

/// Merge strictly adjacent missed ranges into bounded requests without fetching
/// unused gaps or crossing `chunk_boundaries`. Ranges retained for later slices
/// (`last_consumer > slice_idx`) are only merged with ranges that share the same
/// `last_consumer`, so a short-lived interior page is never pinned by a
/// dictionary or boundary page.
fn coalesce_misses_bounded(
    mut misses: Vec<Range<u64>>,
    last_consumer: &HashMap<(u64, u64), usize>,
    slice_idx: usize,
    max_coalesced_bytes: usize,
    chunk_boundaries: &[u64],
) -> Vec<CoalescedRequest> {
    if misses.is_empty() {
        return Vec::new();
    }
    misses.sort_unstable_by_key(|r| (r.start, r.end));
    misses.dedup();

    let mut groups: Vec<CoalescedRequest> = Vec::new();
    let mut group_last: usize = 0;

    for r in misses {
        let r_last = last_consumer
            .get(&(r.start, r.end))
            .copied()
            .unwrap_or(slice_idx);
        let r_retained = r_last > slice_idx;
        let can_merge = if let Some(last_group) = groups.last() {
            let group_retained = group_last > slice_idx;
            let lifetime_compatible = if group_retained || r_retained {
                group_last == r_last
            } else {
                true
            };
            last_group.range.end == r.start
                && chunk_boundaries.binary_search(&r.start).is_err()
                && lifetime_compatible
                && ((r.end - last_group.range.start) as usize) <= max_coalesced_bytes
        } else {
            false
        };
        if can_merge {
            let last_group = groups.last_mut().unwrap();
            last_group.range.end = r.end;
            last_group.members.push(r);
        } else {
            group_last = r_last;
            groups.push(CoalescedRequest {
                range: r.clone(),
                members: vec![r],
            });
        }
    }
    groups
}

#[cfg(test)]
fn coalesce_misses(
    misses: Vec<Range<u64>>,
    last_consumer: &HashMap<(u64, u64), usize>,
    slice_idx: usize,
    max_coalesced_bytes: usize,
) -> Vec<CoalescedRequest> {
    coalesce_misses_bounded(misses, last_consumer, slice_idx, max_coalesced_bytes, &[])
}

/// Coalesce strictly adjacent non-shared ranges without crossing
/// `chunk_boundaries` (so every coalesced request stays inside a single
/// column chunk and therefore inside a single `WorkUnitPrefetcher` span).
fn coalesce_adjacent_ranges_bounded(
    mut misses: Vec<Range<u64>>,
    max_coalesced_bytes: usize,
    chunk_boundaries: &[u64],
) -> Vec<CoalescedRequest> {
    if misses.is_empty() {
        return Vec::new();
    }
    misses.sort_unstable_by_key(|r| (r.start, r.end));
    misses.dedup();
    let mut groups: Vec<CoalescedRequest> = Vec::new();
    for r in misses {
        let can_merge = groups.last().is_some_and(|g| {
            g.range.end == r.start
                && chunk_boundaries.binary_search(&r.start).is_err()
                && ((r.end - g.range.start) as usize) <= max_coalesced_bytes
        });
        if can_merge {
            let g = groups.last_mut().unwrap();
            g.range.end = r.end;
            g.members.push(r);
        } else {
            groups.push(CoalescedRequest {
                range: r.clone(),
                members: vec![r],
            });
        }
    }
    groups
}

/// Build reservation lengths for one `RangeBroker` `get_byte_ranges` call:
/// - If any member is ephemeral (`last_consumer <= slice_idx`), lease 0 covers
///   the entire call's bytes and is shared across all ephemeral views from that
///   call (object stores may merge separately requested ranges into one buffer).
/// - Each retained member (`last_consumer > slice_idx`) gets its own lease so
///   it is copied into a standalone buffer before caching and never pins the
///   object store's coalesced backing allocation past the current slice.
fn plan_range_broker_leases(
    coalesced: &[CoalescedRequest],
    last_consumer: &HashMap<(u64, u64), usize>,
    slice_idx: usize,
) -> (Vec<usize>, bool) {
    let call_total: usize = coalesced
        .iter()
        .map(|c| (c.range.end - c.range.start) as usize)
        .sum();
    let mut retained_lengths = Vec::new();
    let mut has_ephemeral = false;
    for req in coalesced {
        for member in &req.members {
            let last = last_consumer
                .get(&(member.start, member.end))
                .copied()
                .unwrap_or(slice_idx);
            if last > slice_idx {
                retained_lengths.push((member.end - member.start) as usize);
            } else {
                has_ephemeral = true;
            }
        }
    }
    let mut lease_lengths =
        Vec::with_capacity(usize::from(has_ephemeral) + retained_lengths.len());
    if has_ephemeral {
        lease_lengths.push(call_total);
    }
    lease_lengths.extend(retained_lengths);
    (lease_lengths, has_ephemeral)
}

/// Row-group-local range broker owned solely by the file I/O lane (no lock).
struct RangeBroker {
    entries: HashMap<(u64, u64), (Bytes, usize)>,
}

impl RangeBroker {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Split `requested` into already-cached views and sorted missed ranges.
    fn partition_misses(&self, requested: &[Range<u64>]) -> Vec<Range<u64>> {
        requested
            .iter()
            .filter(|r| !self.entries.contains_key(&(r.start, r.end)))
            .cloned()
            .collect()
    }

    /// Ingest newly fetched coalesced buffers, detach and cache entries still
    /// needed after `slice_idx` under individual leases, attach one shared call
    /// lease to all ephemeral views from this `get_byte_ranges` call, assemble
    /// the exact `Vec<Bytes>` matching `requested`, and evict entries whose
    /// `last_consumer <= slice_idx`.
    #[expect(clippy::too_many_arguments)]
    fn complete_fetch(
        &mut self,
        requested: &[Range<u64>],
        coalesced: &[CoalescedRequest],
        raw_bytes: Vec<Bytes>,
        leases: Vec<SplitBufferLease>,
        has_ephemeral: bool,
        last_consumer: &HashMap<(u64, u64), usize>,
        slice_idx: usize,
        metrics: &SplitMetrics,
        err_ctx: &str,
    ) -> Result<Vec<Bytes>> {
        if raw_bytes.len() != coalesced.len() {
            return Err(internal_datafusion_err!(
                "Storage returned {} ranges for {} coalesced requests ({err_ctx})",
                raw_bytes.len(),
                coalesced.len()
            ));
        }
        let mut lease_iter = leases.into_iter();
        let call_lease = has_ephemeral.then(|| {
            Arc::new(
                lease_iter
                    .next()
                    .expect("missing call lease for ephemeral views"),
            )
        });
        let mut fetched_map: HashMap<(u64, u64), Bytes> = HashMap::new();
        let mut total_returned = 0usize;
        for (req, buf) in coalesced.iter().zip(raw_bytes) {
            let expected_len = (req.range.end - req.range.start) as usize;
            if buf.len() != expected_len {
                return Err(internal_datafusion_err!(
                    "Storage returned {} bytes for range {}..{} (expected {expected_len}) ({err_ctx})",
                    buf.len(),
                    req.range.start,
                    req.range.end
                ));
            }
            total_returned += buf.len();
            let req_has_ephemeral = req.members.iter().any(|m| {
                last_consumer
                    .get(&(m.start, m.end))
                    .copied()
                    .unwrap_or(slice_idx)
                    <= slice_idx
            });
            let shared_buf = req_has_ephemeral.then(|| {
                wrap_shared_tracked_bytes(
                    buf.clone(),
                    Arc::clone(call_lease.as_ref().expect("call lease present")),
                )
            });
            for member in &req.members {
                let rel_start = (member.start - req.range.start) as usize;
                let rel_end = (member.end - req.range.start) as usize;
                let key = (member.start, member.end);
                let last = last_consumer.get(&key).copied().unwrap_or(slice_idx);
                if last > slice_idx {
                    // Detach cached bytes into an independent buffer so this
                    // cache entry never pins the store's coalesced allocation.
                    let detached = Bytes::copy_from_slice(&buf[rel_start..rel_end]);
                    let member_lease = lease_iter
                        .next()
                        .expect("missing individual lease for retained range");
                    let tracked = wrap_tracked_bytes(detached, member_lease);
                    self.entries.insert(key, (tracked.clone(), last));
                    fetched_map.insert(key, tracked);
                } else {
                    let view = shared_buf
                        .as_ref()
                        .expect("shared_buf created for ephemeral member")
                        .slice(rel_start..rel_end);
                    fetched_map.insert(key, view);
                }
            }
        }
        drop(call_lease);
        if !coalesced.is_empty() {
            metrics.record_storage_fetch(coalesced.len(), total_returned);
        }

        let mut output = Vec::with_capacity(requested.len());
        let mut reused = 0usize;
        for r in requested {
            let key = (r.start, r.end);
            if let Some(view) = fetched_map.get(&key) {
                output.push(view.clone());
            } else if let Some((view, _)) = self.entries.get(&key) {
                reused += view.len();
                output.push(view.clone());
            } else {
                return Err(internal_datafusion_err!(
                    "Missing resolved byte range {}..{} ({err_ctx})",
                    r.start,
                    r.end
                ));
            }
        }
        metrics.record_reused_bytes(reused);
        self.evict_through(slice_idx);
        Ok(output)
    }

    fn serve_hits_only(
        &mut self,
        requested: &[Range<u64>],
        slice_idx: usize,
        metrics: &SplitMetrics,
        err_ctx: &str,
    ) -> Result<Vec<Bytes>> {
        let mut output = Vec::with_capacity(requested.len());
        let mut reused = 0usize;
        for r in requested {
            let key = (r.start, r.end);
            let Some((view, _)) = self.entries.get(&key) else {
                return Err(internal_datafusion_err!(
                    "Expected cached byte range {}..{} ({err_ctx})",
                    r.start,
                    r.end
                ));
            };
            reused += view.len();
            output.push(view.clone());
        }
        metrics.record_reused_bytes(reused);
        self.evict_through(slice_idx);
        Ok(output)
    }

    /// Ingest a multi-slice coalesced prefetch response where each individual
    /// member receives its own [`SplitBufferLease`], detaching cached ranges so
    /// the coalesced storage buffer is never pinned past this call.
    #[expect(clippy::too_many_arguments)]
    fn complete_prefetch_fetch(
        &mut self,
        requested: &[Range<u64>],
        coalesced: &[CoalescedRequest],
        raw_bytes: Vec<Bytes>,
        leases: Vec<SplitBufferLease>,
        last_consumer: &HashMap<(u64, u64), usize>,
        slice_idx: usize,
        metrics: &SplitMetrics,
        err_ctx: &str,
    ) -> Result<Vec<Bytes>> {
        if raw_bytes.len() != coalesced.len() {
            return Err(internal_datafusion_err!(
                "Storage returned {} ranges for {} coalesced requests ({err_ctx})",
                raw_bytes.len(),
                coalesced.len()
            ));
        }
        let mut lease_iter = leases.into_iter();
        let mut fetched_map: HashMap<(u64, u64), Bytes> = HashMap::new();
        let mut total_returned = 0usize;
        for (req, buf) in coalesced.iter().zip(raw_bytes) {
            let expected_len = (req.range.end - req.range.start) as usize;
            if buf.len() != expected_len {
                return Err(internal_datafusion_err!(
                    "Storage returned {} bytes for range {}..{} (expected {expected_len}) ({err_ctx})",
                    buf.len(),
                    req.range.start,
                    req.range.end
                ));
            }
            total_returned += buf.len();
            // Always detach every prefetched range into an independent buffer
            // so a store's merged `get_ranges` backing allocation is never
            // pinned past this call (keeping live allocations <= budget).
            for member in &req.members {
                let rel_start = (member.start - req.range.start) as usize;
                let rel_end = (member.end - req.range.start) as usize;
                let key = (member.start, member.end);
                let last = last_consumer.get(&key).copied().unwrap_or(slice_idx);
                let detached = Bytes::copy_from_slice(&buf[rel_start..rel_end]);
                let member_lease = lease_iter
                    .next()
                    .expect("missing individual lease for prefetched range");
                let tracked = wrap_tracked_bytes(detached, member_lease);
                if last > slice_idx {
                    self.entries.insert(key, (tracked.clone(), last));
                }
                fetched_map.insert(key, tracked);
            }
        }
        if !coalesced.is_empty() {
            metrics.record_storage_fetch(coalesced.len(), total_returned);
        }

        let mut output = Vec::with_capacity(requested.len());
        let mut reused = 0usize;
        for r in requested {
            let key = (r.start, r.end);
            if let Some(view) = fetched_map.get(&key) {
                output.push(view.clone());
            } else if let Some((view, _)) = self.entries.get(&key) {
                reused += view.len();
                output.push(view.clone());
            } else {
                return Err(internal_datafusion_err!(
                    "Missing resolved byte range {}..{} ({err_ctx})",
                    r.start,
                    r.end
                ));
            }
        }
        metrics.record_reused_bytes(reused);
        self.evict_through(slice_idx);
        Ok(output)
    }

    fn evict_through(&mut self, slice_idx: usize) {
        self.entries.retain(|_, (_, last)| *last > slice_idx);
    }
}

/// Shared RG-local async range broker for `FilteredBufferedReaders` so Phase-1
/// and concurrent Phase-2 lanes deduplicate shared boundary/dictionary pages
/// without holding a lock across storage I/O.
struct AsyncRangeBroker {
    state: Mutex<HashMap<(u64, u64), AsyncSharedEntry>>,
    /// Slice-private ranges prefetched up front in a batched storage read;
    /// popped on first consumption and released automatically on drop/cancel.
    prefetched: Mutex<HashMap<(u64, u64), Bytes>>,
    chunk_boundaries: Vec<u64>,
    split_context: Arc<SplitContext>,
}

struct AsyncSharedEntry {
    remaining_consumers: usize,
    status: AsyncRangeStatus,
}

enum AsyncRangeStatus {
    Unfetched,
    InFlight(watch::Receiver<bool>),
    Ready(Bytes),
    Failed(String),
}

enum RangeAdmission<'a> {
    /// Phase-1 admission on the file lane: reserve Phase-1 misses, uncached
    /// Phase-2 candidate headroom, and decoded workspace atomically.
    Phase1 {
        phase2_candidates: &'a [(u64, u64)],
        decoded_estimate: usize,
        out_leases: &'a mut Option<(Phase2BudgetLease, SplitDecodedLease)>,
    },
    /// Phase-2 fetch on an already-admitted filtered slice: carve from its
    /// pre-reserved [`Phase2BudgetLease`].
    Phase2 {
        phase2_lease: Option<&'a mut Phase2BudgetLease>,
    },
    /// Follow-up file-lane fetch where the decoded lease is already held.
    Phase1FollowUp,
}

impl AsyncRangeBroker {
    #[cfg(test)]
    fn new(
        shared_consumer_counts: HashMap<(u64, u64), usize>,
        split_context: Arc<SplitContext>,
    ) -> Self {
        Self::new_with_boundaries(shared_consumer_counts, Vec::new(), split_context)
    }

    fn new_with_boundaries(
        shared_consumer_counts: HashMap<(u64, u64), usize>,
        chunk_boundaries: Vec<u64>,
        split_context: Arc<SplitContext>,
    ) -> Self {
        let map = shared_consumer_counts
            .into_iter()
            .map(|(key, count)| {
                (
                    key,
                    AsyncSharedEntry {
                        remaining_consumers: count,
                        status: AsyncRangeStatus::Unfetched,
                    },
                )
            })
            .collect();
        Self {
            state: Mutex::new(map),
            prefetched: Mutex::new(HashMap::new()),
            chunk_boundaries,
            split_context,
        }
    }

    fn has_uncached(&self, ranges: &[Range<u64>]) -> bool {
        let map = self.state.lock();
        let prefetched = self.prefetched.lock();
        ranges.iter().any(|r| {
            let key = (r.start, r.end);
            match map.get(&key) {
                Some(entry) => !matches!(
                    entry.status,
                    AsyncRangeStatus::Ready(_) | AsyncRangeStatus::InFlight(_)
                ),
                None => !prefetched.contains_key(&key),
            }
        })
    }

    /// Best-effort non-blocking batched prefetch of `keys` (across multiple
    /// slices of an admitted split row group) into this broker using a single
    /// `get_byte_ranges` call with up to 8 MiB coalesced ranges.
    async fn prefetch_ranges(
        self: &Arc<Self>,
        keys: &[(u64, u64)],
        err_ctx: &str,
        reader: &mut Box<dyn AsyncFileReader>,
    ) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        let mut shared_claimed: Vec<((u64, u64), watch::Sender<bool>)> = Vec::new();
        let mut to_fetch: Vec<Range<u64>> = Vec::new();
        let mut seen = HashSet::new();
        {
            let mut map = self.state.lock();
            let prefetched = self.prefetched.lock();
            for &(start, end) in keys {
                let key = (start, end);
                if start >= end || !seen.insert(key) {
                    continue;
                }
                if let Some(entry) = map.get_mut(&key) {
                    if matches!(entry.status, AsyncRangeStatus::Unfetched) {
                        let (tx, rx) = watch::channel(false);
                        entry.status = AsyncRangeStatus::InFlight(rx);
                        shared_claimed.push((key, tx));
                        to_fetch.push(start..end);
                    }
                } else if !prefetched.contains_key(&key) {
                    to_fetch.push(start..end);
                }
            }
        }
        if to_fetch.is_empty() {
            return Ok(());
        }

        struct PrefetchSharedGuard {
            broker: Arc<AsyncRangeBroker>,
            pending: Vec<((u64, u64), watch::Sender<bool>)>,
        }
        impl Drop for PrefetchSharedGuard {
            fn drop(&mut self) {
                if self.pending.is_empty() {
                    return;
                }
                let mut map = self.broker.state.lock();
                for (key, tx) in self.pending.drain(..) {
                    if let Some(entry) = map.get_mut(&key)
                        && matches!(entry.status, AsyncRangeStatus::InFlight(_))
                    {
                        entry.status = AsyncRangeStatus::Unfetched;
                    }
                    let _ = tx.send(true);
                }
            }
        }
        let mut guard = PrefetchSharedGuard {
            broker: Arc::clone(self),
            pending: shared_claimed,
        };

        let coalesced = coalesce_adjacent_ranges_bounded(
            to_fetch,
            DEFAULT_PREFETCH_COALESCED_MAX_BYTES,
            &self.chunk_boundaries,
        );
        let member_lengths: Vec<usize> = coalesced
            .iter()
            .flat_map(|c| c.members.iter().map(|m| (m.end - m.start) as usize))
            .collect();
        let Some(leases) = self
            .split_context
            .budget
            .try_reserve_compressed_only(&member_lengths)
        else {
            // Budget/pool temporarily tight: let `resolve_ranges` handle
            // single-slice blocking admission (and slice-0 fallback).
            return Ok(());
        };

        let fetch_ranges: Vec<Range<u64>> =
            coalesced.iter().map(|c| c.range.clone()).collect();
        let raw_bytes = reader
            .get_byte_ranges(fetch_ranges)
            .await
            .map_err(|e| DataFusionError::from(e).context(err_ctx.to_string()))?;
        if raw_bytes.len() != coalesced.len() {
            return Err(internal_datafusion_err!(
                "Storage returned {} ranges for {} coalesced prefetch requests ({err_ctx})",
                raw_bytes.len(),
                coalesced.len()
            ));
        }

        let shared_set: HashSet<(u64, u64)> =
            guard.pending.iter().map(|&(k, _)| k).collect();
        let mut lease_iter = leases.into_iter();
        let mut completed_shared: HashMap<(u64, u64), Bytes> =
            HashMap::with_capacity(shared_set.len());
        let mut completed_private: Vec<((u64, u64), Bytes)> = Vec::new();
        let mut total_returned = 0usize;
        for (req, buf) in coalesced.iter().zip(raw_bytes) {
            let expected_len = (req.range.end - req.range.start) as usize;
            if buf.len() != expected_len {
                return Err(internal_datafusion_err!(
                    "Storage returned {} bytes for range {}..{} (expected {expected_len}) ({err_ctx})",
                    buf.len(),
                    req.range.start,
                    req.range.end
                ));
            }
            total_returned += buf.len();
            // Always detach every prefetched range into an independent buffer
            // so a store's merged `get_ranges` backing allocation is never
            // pinned by shared or prefetched entries in this broker.
            for member in &req.members {
                let rel_start = (member.start - req.range.start) as usize;
                let rel_end = (member.end - req.range.start) as usize;
                let key = (member.start, member.end);
                let detached = Bytes::copy_from_slice(&buf[rel_start..rel_end]);
                let lease = lease_iter
                    .next()
                    .expect("missing lease for prefetched member");
                let tracked = wrap_tracked_bytes(detached, lease);
                if shared_set.contains(&key) {
                    completed_shared.insert(key, tracked);
                } else {
                    completed_private.push((key, tracked));
                }
            }
        }
        self.split_context
            .metrics
            .record_storage_fetch(coalesced.len(), total_returned);

        if !completed_private.is_empty() {
            let mut prefetched = self.prefetched.lock();
            for (key, bytes) in completed_private {
                prefetched.insert(key, bytes);
            }
        }
        if !guard.pending.is_empty() {
            let mut map = self.state.lock();
            for (key, tx) in guard.pending.drain(..) {
                if let Some(bytes) = completed_shared.remove(&key)
                    && let Some(entry) = map.get_mut(&key)
                {
                    entry.status = AsyncRangeStatus::Ready(bytes);
                }
                let _ = tx.send(true);
            }
        }
        Ok(())
    }

    /// Total bytes among `candidates` that are not yet `Ready` in this broker,
    /// including temporary detached-copy headroom when a Phase-2 call contains
    /// both private and uncached shared ranges.
    fn uncached_bytes(&self, candidates: &[(u64, u64)]) -> usize {
        if candidates.is_empty() {
            return 0;
        }
        let map = self.state.lock();
        let prefetched = self.prefetched.lock();
        let mut private_bytes = 0usize;
        let mut shared_bytes = 0usize;
        for key in candidates {
            let len = (key.1 - key.0) as usize;
            match map.get(key) {
                Some(entry) if matches!(entry.status, AsyncRangeStatus::Ready(_)) => {}
                Some(_) => {
                    shared_bytes = shared_bytes.saturating_add(len);
                }
                None => {
                    if !prefetched.contains_key(key) {
                        private_bytes = private_bytes.saturating_add(len);
                    }
                }
            }
        }
        let extra_detach = if private_bytes > 0 { shared_bytes } else { 0 };
        private_bytes
            .saturating_add(shared_bytes)
            .saturating_add(extra_detach)
    }

    /// Release unconsumed shared range claims when a slice finishes (e.g.,
    /// filtered to 0 rows) or is dropped on cancellation/error.
    fn release_unconsumed(&self, keys: &mut HashSet<(u64, u64)>) {
        if keys.is_empty() {
            return;
        }
        // Drop removed entries (which may hold TrackedBytes leases) outside
        // `self.state` lock so SplitBufferLease::drop never nests locks.
        let mut evicted = Vec::new();
        {
            let mut map = self.state.lock();
            for key in keys.drain() {
                if let Some(entry) = map.get_mut(&key) {
                    entry.remaining_consumers =
                        entry.remaining_consumers.saturating_sub(1);
                    if entry.remaining_consumers == 0
                        && let Some(removed) = map.remove(&key)
                    {
                        evicted.push(removed);
                    }
                }
            }
        }
        drop(evicted);
    }

    /// Resolve `requested` ranges for one slice using `fetch_fn` for misses.
    /// Shared ranges are fetched at most once and deduplicated across in-flight
    /// callers; non-shared ranges are coalesced directly without map overhead.
    async fn resolve_ranges<F, Fut>(
        self: &Arc<Self>,
        requested: &[Range<u64>],
        tracker: &mut Phase2SliceTracker,
        mut admission: RangeAdmission<'_>,
        err_ctx: &str,
        fetch_fn: F,
    ) -> Result<Vec<Bytes>>
    where
        F: Fn(Vec<Range<u64>>) -> Fut,
        Fut: Future<Output = Result<Vec<Bytes>>>,
    {
        let mut resolved: HashMap<(u64, u64), Bytes> = HashMap::new();
        let mut to_wait: Vec<(u64, u64)> = Vec::new();
        let mut shared_to_fetch: Vec<((u64, u64), watch::Sender<bool>)> = Vec::new();
        let mut private_to_fetch: Vec<Range<u64>> = Vec::new();
        let mut reused_bytes = 0usize;

        let mut evicted_entries = Vec::new();
        {
            let mut map = self.state.lock();
            let mut prefetched = self.prefetched.lock();
            for r in requested {
                let key = (r.start, r.end);
                if resolved.contains_key(&key) {
                    continue;
                }
                if let Some(entry) = map.get_mut(&key) {
                    match &entry.status {
                        AsyncRangeStatus::Ready(bytes) => {
                            let view = bytes.clone();
                            reused_bytes += view.len();
                            if tracker.consume_key(key) {
                                entry.remaining_consumers =
                                    entry.remaining_consumers.saturating_sub(1);
                                if entry.remaining_consumers == 0
                                    && let Some(removed) = map.remove(&key)
                                {
                                    evicted_entries.push(removed);
                                }
                            }
                            resolved.insert(key, view);
                        }
                        AsyncRangeStatus::InFlight(_) => {
                            to_wait.push(key);
                        }
                        AsyncRangeStatus::Unfetched => {
                            let (tx, rx) = watch::channel(false);
                            entry.status = AsyncRangeStatus::InFlight(rx);
                            shared_to_fetch.push((key, tx));
                        }
                        AsyncRangeStatus::Failed(msg) => {
                            return Err(DataFusionError::Execution(format!(
                                "{msg} ({err_ctx})"
                            )));
                        }
                    }
                } else if let Some(bytes) = prefetched.remove(&key) {
                    reused_bytes += bytes.len();
                    resolved.insert(key, bytes);
                } else {
                    private_to_fetch.push(r.clone());
                }
            }
        }
        drop(evicted_entries);
        self.split_context.metrics.record_reused_bytes(reused_bytes);

        // Guard ensures any shared ranges we claimed as InFlight revert to
        // Unfetched and wake waiters if this future is dropped/cancelled mid-I/O.
        struct SharedFetchGuard {
            broker: Arc<AsyncRangeBroker>,
            pending: Vec<((u64, u64), watch::Sender<bool>)>,
        }
        impl Drop for SharedFetchGuard {
            fn drop(&mut self) {
                if self.pending.is_empty() {
                    return;
                }
                let mut map = self.broker.state.lock();
                for (key, tx) in self.pending.drain(..) {
                    if let Some(entry) = map.get_mut(&key)
                        && matches!(entry.status, AsyncRangeStatus::InFlight(_))
                    {
                        entry.status = AsyncRangeStatus::Unfetched;
                    }
                    let _ = tx.send(true);
                }
            }
        }
        let shared_keys_only: Vec<(u64, u64)> =
            shared_to_fetch.iter().map(|&(k, _)| k).collect();
        let mut guard = SharedFetchGuard {
            broker: Arc::clone(self),
            pending: shared_to_fetch,
        };

        // Coalesce private misses (bounded by max_coalesced_request_bytes); keep
        // shared ranges as individual requests so their TrackedBytes lifetimes
        // stay independent of short-lived interior pages.
        let mut coalesced = coalesce_adjacent_ranges_bounded(
            private_to_fetch,
            self.split_context.config.max_coalesced_request_bytes,
            &self.chunk_boundaries,
        );
        let private_count = coalesced.len();
        for &(start, end) in &shared_keys_only {
            let range = start..end;
            coalesced.push(CoalescedRequest {
                range: range.clone(),
                members: vec![range],
            });
        }

        let call_total_bytes: usize = coalesced
            .iter()
            .map(|c| (c.range.end - c.range.start) as usize)
            .sum();
        let has_private = private_count > 0;
        let shared_lengths: Vec<usize> = coalesced[private_count..]
            .iter()
            .map(|c| (c.range.end - c.range.start) as usize)
            .collect();
        let mut lease_lengths =
            Vec::with_capacity(usize::from(has_private) + shared_lengths.len());
        if has_private {
            lease_lengths.push(call_total_bytes);
        }
        lease_lengths.extend(shared_lengths);

        let leases = match &mut admission {
            RangeAdmission::Phase1 {
                phase2_candidates,
                decoded_estimate,
                out_leases,
            } => {
                let (leases, phase2_lease, decoded_lease) = self
                    .split_context
                    .budget
                    .reserve_for_fetch(
                        &lease_lengths,
                        || self.uncached_bytes(phase2_candidates),
                        *decoded_estimate,
                    )
                    .await?;
                **out_leases = Some((phase2_lease, decoded_lease));
                leases
            }
            RangeAdmission::Phase2 { phase2_lease } => {
                if coalesced.is_empty() {
                    Vec::new()
                } else {
                    self.split_context
                        .budget
                        .reserve_phase2_fetch(&lease_lengths, phase2_lease.as_deref_mut())
                        .await?
                }
            }
            RangeAdmission::Phase1FollowUp => {
                if coalesced.is_empty() {
                    Vec::new()
                } else {
                    let (leases, _, _) = self
                        .split_context
                        .budget
                        .reserve_for_fetch(&lease_lengths, || 0, 0)
                        .await?;
                    leases
                }
            }
        };

        if !coalesced.is_empty() {
            let fetch_ranges: Vec<Range<u64>> =
                coalesced.iter().map(|c| c.range.clone()).collect();
            let raw_bytes = match fetch_fn(fetch_ranges).await {
                Ok(bytes) => bytes,
                Err(err) => {
                    let msg = err.to_string();
                    let mut map = self.state.lock();
                    for (key, tx) in guard.pending.drain(..) {
                        if let Some(entry) = map.get_mut(&key) {
                            entry.status = AsyncRangeStatus::Failed(msg.clone());
                        }
                        let _ = tx.send(true);
                    }
                    return Err(err.context(err_ctx.to_string()));
                }
            };
            if raw_bytes.len() != coalesced.len() {
                return Err(internal_datafusion_err!(
                    "Storage returned {} ranges for {} coalesced requests ({err_ctx})",
                    raw_bytes.len(),
                    coalesced.len()
                ));
            }
            let mut lease_iter = leases.into_iter();
            let call_lease = has_private.then(|| {
                Arc::new(
                    lease_iter
                        .next()
                        .expect("missing call lease for private views"),
                )
            });
            let mut total_returned = 0usize;
            let mut completed_shared: HashMap<(u64, u64), Bytes> =
                HashMap::with_capacity(shared_keys_only.len());
            for (idx, (req, buf)) in coalesced.iter().zip(raw_bytes).enumerate() {
                let expected_len = (req.range.end - req.range.start) as usize;
                if buf.len() != expected_len {
                    return Err(internal_datafusion_err!(
                        "Storage returned {} bytes for range {}..{} (expected {expected_len}) ({err_ctx})",
                        buf.len(),
                        req.range.start,
                        req.range.end
                    ));
                }
                total_returned += buf.len();
                if idx < private_count {
                    let tracked = wrap_shared_tracked_bytes(
                        buf,
                        Arc::clone(call_lease.as_ref().expect("call lease present")),
                    );
                    for member in &req.members {
                        let rel_start = (member.start - req.range.start) as usize;
                        let rel_end = (member.end - req.range.start) as usize;
                        resolved.insert(
                            (member.start, member.end),
                            tracked.slice(rel_start..rel_end),
                        );
                    }
                } else {
                    // Detach shared bytes into an independent buffer so `Ready`
                    // cache entries never pin the store's coalesced allocation.
                    let detached = Bytes::copy_from_slice(&buf);
                    let shared_lease = lease_iter
                        .next()
                        .expect("missing individual lease for shared range");
                    let tracked = wrap_tracked_bytes(detached, shared_lease);
                    let key = (req.range.start, req.range.end);
                    resolved.insert(key, tracked.clone());
                    completed_shared.insert(key, tracked);
                }
            }
            drop(call_lease);
            self.split_context
                .metrics
                .record_storage_fetch(coalesced.len(), total_returned);

            let mut evicted = Vec::new();
            {
                let mut map = self.state.lock();
                for (key, tx) in guard.pending.drain(..) {
                    if let Some(tracked) = completed_shared.remove(&key)
                        && let Some(entry) = map.get_mut(&key)
                    {
                        entry.status = AsyncRangeStatus::Ready(tracked);
                        if tracker.consume_key(key) {
                            entry.remaining_consumers =
                                entry.remaining_consumers.saturating_sub(1);
                            if entry.remaining_consumers == 0
                                && let Some(removed) = map.remove(&key)
                            {
                                evicted.push(removed);
                            }
                        }
                    }
                    let _ = tx.send(true);
                }
            }
            drop(evicted);
        }

        // Wait for any shared ranges that were already in flight on another lane.
        enum WaitAction {
            Ready(Bytes),
            Wait(watch::Receiver<bool>),
            Takeover(watch::Sender<bool>),
        }
        let mut waited_reused = 0usize;
        for key in to_wait {
            loop {
                let mut evicted = None;
                let action = {
                    let mut map = self.state.lock();
                    match map.get_mut(&key) {
                        Some(entry) => match &entry.status {
                            AsyncRangeStatus::Ready(bytes) => {
                                let view = bytes.clone();
                                if tracker.consume_key(key) {
                                    entry.remaining_consumers =
                                        entry.remaining_consumers.saturating_sub(1);
                                    if entry.remaining_consumers == 0 {
                                        evicted = map.remove(&key);
                                    }
                                }
                                WaitAction::Ready(view)
                            }
                            AsyncRangeStatus::InFlight(rx) => {
                                WaitAction::Wait(rx.clone())
                            }
                            AsyncRangeStatus::Failed(msg) => {
                                return Err(DataFusionError::Execution(format!(
                                    "{msg} ({err_ctx})"
                                )));
                            }
                            AsyncRangeStatus::Unfetched => {
                                // Previous fetcher was cancelled before completing;
                                // take over fetching this range.
                                let (tx, rx) = watch::channel(false);
                                entry.status = AsyncRangeStatus::InFlight(rx);
                                WaitAction::Takeover(tx)
                            }
                        },
                        None => {
                            return Err(internal_datafusion_err!(
                                "Shared range {}..{} evicted while in flight ({err_ctx})",
                                key.0,
                                key.1
                            ));
                        }
                    }
                };
                drop(evicted);
                match action {
                    WaitAction::Ready(view) => {
                        waited_reused += view.len();
                        resolved.insert(key, view);
                        break;
                    }
                    WaitAction::Wait(mut rx) => {
                        let _ = rx.wait_for(|&done| done).await;
                    }
                    WaitAction::Takeover(tx) => {
                        let mut takeover_guard = SharedFetchGuard {
                            broker: Arc::clone(self),
                            pending: vec![(key, tx)],
                        };
                        let len = (key.1 - key.0) as usize;
                        let mut leases = match &mut admission {
                            RangeAdmission::Phase2 { phase2_lease } => {
                                self.split_context
                                    .budget
                                    .reserve_phase2_fetch(
                                        &[len],
                                        phase2_lease.as_deref_mut(),
                                    )
                                    .await?
                            }
                            RangeAdmission::Phase1 { .. }
                            | RangeAdmission::Phase1FollowUp => {
                                let (l, _, _) = self
                                    .split_context
                                    .budget
                                    .reserve_for_fetch(&[len], || 0, 0)
                                    .await?;
                                l
                            }
                        };
                        let lease = leases.pop().unwrap();
                        let range = key.0..key.1;
                        let mut raw = fetch_fn(vec![range]).await?;
                        let buf = raw.pop().ok_or_else(|| {
                            internal_datafusion_err!(
                                "Empty storage response for range {}..{} ({err_ctx})",
                                key.0,
                                key.1
                            )
                        })?;
                        if buf.len() != len {
                            return Err(internal_datafusion_err!(
                                "Storage returned {} bytes for range {}..{} (expected {len}) ({err_ctx})",
                                buf.len(),
                                key.0,
                                key.1
                            ));
                        }
                        self.split_context.metrics.record_storage_fetch(1, len);
                        let detached = Bytes::copy_from_slice(&buf);
                        drop(buf);
                        let tracked = wrap_tracked_bytes(detached, lease);
                        resolved.insert(key, tracked.clone());
                        let mut evicted = Vec::new();
                        {
                            let mut map = self.state.lock();
                            for (k, tx) in takeover_guard.pending.drain(..) {
                                if let Some(entry) = map.get_mut(&k) {
                                    entry.status =
                                        AsyncRangeStatus::Ready(tracked.clone());
                                    if tracker.consume_key(k) {
                                        entry.remaining_consumers =
                                            entry.remaining_consumers.saturating_sub(1);
                                        if entry.remaining_consumers == 0
                                            && let Some(removed) = map.remove(&k)
                                        {
                                            evicted.push(removed);
                                        }
                                    }
                                }
                                let _ = tx.send(true);
                            }
                        }
                        drop(evicted);
                        break;
                    }
                }
            }
        }
        self.split_context
            .metrics
            .record_reused_bytes(waited_reused);

        let mut output = Vec::with_capacity(requested.len());
        for r in requested {
            let key = (r.start, r.end);
            let view = resolved.get(&key).ok_or_else(|| {
                internal_datafusion_err!(
                    "Missing resolved byte range {}..{} ({err_ctx})",
                    r.start,
                    r.end
                )
            })?;
            output.push(view.clone());
        }
        Ok(output)
    }
}

struct Phase2SliceTracker {
    broker: Arc<AsyncRangeBroker>,
    remaining_keys: HashSet<(u64, u64)>,
}

impl Phase2SliceTracker {
    fn new(broker: Arc<AsyncRangeBroker>, keys: Vec<(u64, u64)>) -> Self {
        Self {
            broker,
            remaining_keys: keys.into_iter().collect(),
        }
    }

    fn consume_key(&mut self, key: (u64, u64)) -> bool {
        self.remaining_keys.remove(&key)
    }
}

impl Drop for Phase2SliceTracker {
    fn drop(&mut self) {
        self.broker.release_unconsumed(&mut self.remaining_keys);
    }
}

pub(super) enum BufferedReaders {
    Plain(Box<PlainBufferedReaders>),
    SplitPlain(Box<SplitPlainBufferedReaders>),
    Filtered(Box<FilteredBufferedReaders>),
}

pub(super) struct PlainBufferedReaders {
    pub(super) decoder: ParquetPushDecoder,
    pub(super) reader: Box<dyn AsyncFileReader>,
    pub(super) projection: Arc<DecoderProjection>,
    pub(super) file_name: Arc<str>,
    pub(super) baseline: BaselineMetrics,
    pub(super) rg_plan: VecDeque<RgPlanEntry>,
    pub(super) rg_selections: VecDeque<RowGroupSelection>,
    pub(super) byte_progress: ByteProgress,
    pub(super) ranges: Option<(Vec<Range<u64>>, Vec<Bytes>)>,
    pub(super) row_group_pruner: Option<RowGroupPruner>,
    pub(super) row_groups_pruned_dynamic: Count,
}

pub(super) struct SplitPlainBufferedReadersConfig {
    pub(super) pending: Vec<(RowGroupSelection, RgPlanEntry)>,
    pub(super) reader_metadata: ArrowReaderMetadata,
    pub(super) projection: Arc<DecoderProjection>,
    pub(super) batch_size: usize,
    pub(super) force_filter_selections: bool,
    pub(super) enable_page_index: bool,
    pub(super) arrow_reader_metrics: ArrowReaderMetrics,
    pub(super) file_name: Arc<str>,
    pub(super) baseline: BaselineMetrics,
    pub(super) byte_progress: ByteProgress,
    pub(super) reader: Box<dyn AsyncFileReader>,
    pub(super) split_context: Arc<SplitContext>,
    pub(super) row_group_pruner: Option<RowGroupPruner>,
    pub(super) row_groups_pruned_dynamic: Count,
}

enum PlainRgWork {
    Unsplit {
        selection: RowGroupSelection,
        entry: RgPlanEntry,
    },
    Split {
        rg_index: usize,
        original_selection: RowGroupSelection,
        entry: RgPlanEntry,
        plan: RowGroupSplitPlan,
    },
}

struct InFlightPlainSlice {
    slice_idx: usize,
    row_range: Range<usize>,
    selected_rows: usize,
    decoder: ParquetPushDecoder,
    requested_ranges: Vec<Range<u64>>,
    resolved_bytes: Vec<Bytes>,
    decoded_lease: SplitDecodedLease,
    compressed_bytes: usize,
}

struct ActiveSplitPlainRg {
    rg_index: usize,
    original_selection: RowGroupSelection,
    entry: RgPlanEntry,
    plan: RowGroupSplitPlan,
    slices_published: usize,
    frontier_guard: Option<FrontierGuard>,
    broker: RangeBroker,
    in_flight_slice: Option<InFlightPlainSlice>,
}

enum ActivePlainRg {
    Unsplit {
        decoder: ParquetPushDecoder,
        entry: RgPlanEntry,
        fetched: Option<(Vec<Range<u64>>, Vec<Bytes>)>,
        fetched_bytes: usize,
    },
    Split(Box<ActiveSplitPlainRg>),
}

pub(super) struct SplitPlainBufferedReaders {
    pending: VecDeque<PlainRgWork>,
    active: Option<ActivePlainRg>,
    reader_metadata: ArrowReaderMetadata,
    projection: Arc<DecoderProjection>,
    batch_size: usize,
    force_filter_selections: bool,
    arrow_reader_metrics: ArrowReaderMetrics,
    file_name: Arc<str>,
    baseline: BaselineMetrics,
    byte_progress: ByteProgress,
    reader: Box<dyn AsyncFileReader>,
    has_prefetcher: bool,
    split_context: Arc<SplitContext>,
    row_group_pruner: Option<RowGroupPruner>,
    row_groups_pruned_dynamic: Count,
}

pub(super) struct FilteredBufferedReadersConfig {
    pub(super) pending: VecDeque<(RowGroupSelection, RgPlanEntry)>,
    pub(super) reader_metadata: ArrowReaderMetadata,
    pub(super) projection: Arc<DecoderProjection>,
    pub(super) bulk_projection: Option<Arc<DecoderProjection>>,
    pub(super) row_filter_context: RowFilterContext,
    pub(super) row_filter_skipped_fully_matched: RowFilterSkippedFullyMatchedMetric,
    pub(super) batch_size: usize,
    pub(super) force_filter_selections: bool,
    pub(super) enable_page_index: bool,
    pub(super) max_predicate_cache_size: Option<usize>,
    pub(super) arrow_reader_metrics: ArrowReaderMetrics,
    pub(super) file_metrics: ParquetFileMetrics,
    pub(super) file_name: Arc<str>,
    pub(super) file_location: Path,
    pub(super) file_size: u64,
    pub(super) baseline: BaselineMetrics,
    pub(super) byte_progress: ByteProgress,
    pub(super) async_file_reader: Box<dyn AsyncFileReader>,
    pub(super) direct_store: Option<Arc<dyn ObjectStore>>,
    pub(super) split_context: Option<Arc<SplitContext>>,
    pub(super) adaptive_context: Option<Arc<AdaptiveRowFilterContext>>,
    pub(super) prefetch_controller: Option<Arc<PrefetchModeController>>,
    pub(super) row_group_pruner: Option<RowGroupPruner>,
    pub(super) row_groups_pruned_dynamic: Count,
}

type HandbackRequest = (Vec<Range<u64>>, oneshot::Sender<Result<Vec<Bytes>>>);

enum FilteredRgWork {
    Unsplit {
        selection: RowGroupSelection,
        entry: RgPlanEntry,
        /// Pre-assigned `(install_filter, use_bulk_projection, rg_handle)`
        /// carried over when a split RG falls back to unsplit on slice 0 so
        /// `AdaptiveRowFilterContext::assign_rg` is never called twice.
        preassigned: Option<(bool, bool, Option<RgProbeHandle>)>,
    },
    Split {
        rg_index: usize,
        original_selection: RowGroupSelection,
        entry: RgPlanEntry,
        plan: RowGroupSplitPlan,
        /// True when Case A selected 1-phase `BulkDecode` splitting for a large
        /// partially-matched RG with narrow fixed-width Phase-2 payload.
        force_bulk_decode: bool,
        /// True when `WorkUnitPrefetcher` prefetched all projected/bulk columns
        /// (not only Phase-1 predicate columns) for this row group.
        prefetched_combined: bool,
    },
}

struct ActiveSplitFilteredRg {
    rg_index: usize,
    rg_rows: u64,
    original_selection: RowGroupSelection,
    entry: RgPlanEntry,
    plan: RowGroupSplitPlan,
    slices_published: usize,
    install_filter: bool,
    use_bulk_projection: bool,
    prefetched_combined: bool,
    first_slice_handle: Option<RgProbeHandle>,
    frontier_guard: Option<FrontierGuard>,
    broker: Arc<AsyncRangeBroker>,
    split_context: Arc<SplitContext>,
}

pub(super) struct FilteredBufferedReaders {
    pending: VecDeque<FilteredRgWork>,
    file_surviving_rgs: usize,
    active_split: Option<Box<ActiveSplitFilteredRg>>,
    reader_metadata: ArrowReaderMetadata,
    projection: Arc<DecoderProjection>,
    bulk_projection: Option<Arc<DecoderProjection>>,
    row_filter_context: RowFilterContext,
    row_filter_skipped_fully_matched: RowFilterSkippedFullyMatchedMetric,
    batch_size: usize,
    force_filter_selections: bool,
    max_predicate_cache_size: Option<usize>,
    arrow_reader_metrics: ArrowReaderMetrics,
    predicate_cache_inner_records: Gauge,
    predicate_cache_records: Gauge,
    file_name: Arc<str>,
    baseline: BaselineMetrics,
    byte_progress: ByteProgress,
    /// Exclusively owned by this file's I/O lane (never shared behind a lock).
    reader: Box<dyn AsyncFileReader>,
    /// Lock-free object-store fetcher for Phase-2 I/O lanes when using a
    /// built-in reader factory; `None` for custom factories (which serve
    /// Phase-2 requests via `handback_rx` on this file's I/O lane).
    direct_fetcher: Option<Arc<DirectRangeFetcher>>,
    has_prefetcher: bool,
    in_flight: Option<InFlight>,
    handback_rx: Option<mpsc::UnboundedReceiver<HandbackRequest>>,
    split_context: Option<Arc<SplitContext>>,
    adaptive_context: Option<Arc<AdaptiveRowFilterContext>>,
    prefetch_controller: Option<Arc<PrefetchModeController>>,
    file_rf_plan: Option<FileRowFilterPlan>,
    row_group_pruner: Option<Arc<Mutex<RowGroupPruner>>>,
    row_groups_pruned_dynamic: Count,
}

impl BufferedReaders {
    /// Plan splits for a plain (non-RowFilter) buffered scan. Returns
    /// `Ok(SplitPlain)` when at least one row group splits, or `Err(config)`
    /// (returning the original `pending` items untouched) so the caller can use
    /// the zero-overhead single-decoder [`PlainBufferedReaders`] fast path.
    pub(super) fn try_split_plain(
        config: SplitPlainBufferedReadersConfig,
    ) -> std::result::Result<Self, Box<SplitPlainBufferedReadersConfig>> {
        if !config.split_context.is_enabled() {
            if !config.pending.is_empty() {
                for _ in 0..config.pending.len() {
                    config
                        .split_context
                        .metrics
                        .record_unsplit_rg(UnsplitReason::Disabled);
                }
            }
            return Err(Box::new(config));
        }
        if !config.split_context.should_split_scan() {
            return Err(Box::new(config));
        }
        let metadata = config.reader_metadata.metadata();
        let proj_mask = config.projection.projection_mask();
        let mut work = VecDeque::with_capacity(config.pending.len());
        let mut any_split = false;

        let projected_surviving_rgs = config.split_context.projected_surviving_rgs();
        for (selection, entry) in &config.pending {
            match plan_row_group_splits_with_pred(
                metadata,
                entry.rg_index,
                selection.selection(),
                |leaf_idx| proj_mask.leaf_included(leaf_idx),
                |_| false,
                |_| false,
                &config.split_context.config,
                projected_surviving_rgs,
                config.enable_page_index,
                config.batch_size,
                config.split_context.budget.pool_limit(),
            ) {
                Ok(plan) => {
                    any_split = true;
                    work.push_back(PlainRgWork::Split {
                        rg_index: entry.rg_index,
                        original_selection: selection.clone(),
                        entry: entry.clone(),
                        plan,
                    });
                }
                Err(reason) => {
                    config.split_context.metrics.record_unsplit_rg(reason);
                    work.push_back(PlainRgWork::Unsplit {
                        selection: selection.clone(),
                        entry: entry.clone(),
                    });
                }
            }
        }

        if !any_split {
            return Err(Box::new(config));
        }

        Ok(Self::SplitPlain(Box::new(SplitPlainBufferedReaders {
            pending: work,
            active: None,
            reader_metadata: config.reader_metadata,
            projection: config.projection,
            batch_size: config.batch_size,
            force_filter_selections: config.force_filter_selections,
            arrow_reader_metrics: config.arrow_reader_metrics,
            file_name: config.file_name,
            baseline: config.baseline,
            byte_progress: config.byte_progress,
            reader: config.reader,
            has_prefetcher: false,
            split_context: config.split_context,
            row_group_pruner: config.row_group_pruner,
            row_groups_pruned_dynamic: config.row_groups_pruned_dynamic,
        })))
    }

    pub(super) fn filtered(config: FilteredBufferedReadersConfig) -> Self {
        let predicate_cache_inner_records =
            config.file_metrics.predicate_cache_inner_records.clone();
        let predicate_cache_records = config.file_metrics.predicate_cache_records.clone();
        let direct_fetcher = config.direct_store.as_ref().map(|store| {
            Arc::new(DirectRangeFetcher {
                store: Arc::clone(store),
                location: config.file_location.clone(),
                file_size: config.file_size,
                file_metrics: config.file_metrics.clone(),
                prefetcher: None,
            })
        });

        let metadata = config.reader_metadata.metadata();
        let proj_mask = config.projection.projection_mask();
        let bulk_proj_mask = config.bulk_projection.as_ref().map(|p| p.projection_mask());
        let force_bulk = config
            .adaptive_context
            .as_deref()
            .is_some_and(AdaptiveRowFilterContext::is_force_bulk);
        let allows_narrow_bulk = config.row_group_pruner.is_none()
            && config
                .adaptive_context
                .as_deref()
                .is_some_and(AdaptiveRowFilterContext::allows_narrow_bulk_split);
        let should_split_scan = config
            .split_context
            .as_ref()
            .is_some_and(|ctx| ctx.should_split_scan());
        let has_phase2_payload =
            (0..metadata.file_metadata().schema_descr().num_columns()).any(|leaf_idx| {
                proj_mask.leaf_included(leaf_idx)
                    && !config.row_filter_context.reads_leaf(leaf_idx)
            });
        let mut pending: VecDeque<FilteredRgWork> = config
            .pending
            .into_iter()
            .map(|(selection, entry)| {
                let Some(split_ctx) = should_split_scan
                    .then_some(config.split_context.as_ref())
                    .flatten()
                else {
                    return FilteredRgWork::Unsplit {
                        selection,
                        entry,
                        preassigned: None,
                    };
                };
                let install_filter =
                    !entry.fully_matched || config.row_group_pruner.is_some();
                let narrow_bulk_split = install_filter
                    && !force_bulk
                    && has_phase2_payload
                    && split_ctx.config.prefer_bulk_decode_narrow_split
                    && allows_narrow_bulk
                    && is_narrow_fixed_width_phase2_payload(
                        metadata,
                        entry.rg_index,
                        proj_mask,
                        &config.row_filter_context,
                    );
                let is_two_phase_candidate = install_filter
                    && !force_bulk
                    && !narrow_bulk_split
                    && has_phase2_payload;
                if is_two_phase_candidate && !split_ctx.config.split_two_phase_filter {
                    return FilteredRgWork::Unsplit {
                        selection,
                        entry,
                        preassigned: None,
                    };
                }
                let effective_cfg = if is_two_phase_candidate {
                    Cow::Owned(split_ctx.config.for_two_phase_filter())
                } else {
                    Cow::Borrowed(&split_ctx.config)
                };
                let multi_pred = config.row_filter_context.num_predicates() > 1;
                let projected_surviving_rgs = split_ctx.projected_surviving_rgs();
                match plan_row_group_splits_with_pred(
                    metadata,
                    entry.rg_index,
                    selection.selection(),
                    |leaf_idx| {
                        proj_mask.leaf_included(leaf_idx)
                            || bulk_proj_mask.is_some_and(|m| m.leaf_included(leaf_idx))
                            || config.row_filter_context.reads_leaf(leaf_idx)
                    },
                    |leaf_idx| {
                        !force_bulk
                            && !narrow_bulk_split
                            && !entry.fully_matched
                            && config.row_filter_context.reads_leaf(leaf_idx)
                            && (multi_pred || proj_mask.leaf_included(leaf_idx))
                    },
                    |leaf_idx| config.row_filter_context.reads_leaf(leaf_idx),
                    &effective_cfg,
                    projected_surviving_rgs,
                    config.enable_page_index,
                    config.batch_size,
                    split_ctx.budget.pool_limit(),
                ) {
                    Ok(plan) => FilteredRgWork::Split {
                        rg_index: entry.rg_index,
                        original_selection: selection,
                        entry,
                        plan,
                        force_bulk_decode: narrow_bulk_split,
                        prefetched_combined: false,
                    },
                    Err(reason) => {
                        split_ctx.metrics.record_unsplit_rg(reason);
                        FilteredRgWork::Unsplit {
                            selection,
                            entry,
                            preassigned: None,
                        }
                    }
                }
            })
            .collect();

        let any_split = pending
            .iter()
            .any(|work| matches!(work, FilteredRgWork::Split { .. }));
        let rg_is_combined = |work: &FilteredRgWork| -> bool {
            force_bulk
                || match work {
                    FilteredRgWork::Unsplit { entry, .. } => {
                        entry.fully_matched && config.row_group_pruner.is_none()
                    }
                    FilteredRgWork::Split {
                        entry,
                        force_bulk_decode,
                        ..
                    } => {
                        *force_bulk_decode
                            || (entry.fully_matched && config.row_group_pruner.is_none())
                    }
                }
        };
        let all_combined = pending.iter().all(rg_is_combined);
        let allow_prefetch = !any_split
            || config
                .split_context
                .as_ref()
                .is_some_and(|ctx| ctx.allow_work_unit_prefetch());
        let mut reader = config.async_file_reader;
        let mut direct_fetcher = direct_fetcher;
        let mut has_prefetcher = false;
        if allow_prefetch && let Some(store) = config.direct_store {
            let surviving_rgs: Vec<(usize, Option<&RowSelection>, bool)> = pending
                .iter()
                .map(|work| {
                    let combined = rg_is_combined(work);
                    match work {
                        FilteredRgWork::Unsplit {
                            selection, entry, ..
                        } => (entry.rg_index, selection.selection(), combined),
                        FilteredRgWork::Split {
                            rg_index,
                            original_selection,
                            ..
                        } => (*rg_index, original_selection.selection(), combined),
                    }
                })
                .collect();
            let prefetcher_controller = if all_combined {
                None
            } else {
                config.prefetch_controller.clone()
            };
            let multi_pred = config.row_filter_context.num_predicates() > 1;
            if let Some(prefetcher) = WorkUnitPrefetcher::try_new_with_selections(
                store,
                config.file_location,
                metadata,
                &surviving_rgs,
                |leaf_idx| {
                    if all_combined {
                        proj_mask.leaf_included(leaf_idx)
                            || bulk_proj_mask.is_some_and(|m| m.leaf_included(leaf_idx))
                    } else {
                        config.row_filter_context.reads_leaf(leaf_idx)
                    }
                },
                |leaf_idx| {
                    proj_mask.leaf_included(leaf_idx)
                        || bulk_proj_mask.is_some_and(|m| m.leaf_included(leaf_idx))
                        || config.row_filter_context.reads_leaf(leaf_idx)
                },
                |leaf_idx| {
                    !force_bulk
                        && config.row_filter_context.reads_leaf(leaf_idx)
                        && (multi_pred || proj_mask.leaf_included(leaf_idx))
                },
                config.batch_size,
                any_split,
                prefetcher_controller,
            ) {
                has_prefetcher = true;
                for work in &mut pending {
                    let combined = rg_is_combined(work);
                    if let FilteredRgWork::Split {
                        prefetched_combined,
                        ..
                    } = work
                    {
                        *prefetched_combined = combined;
                    }
                }
                reader = Box::new(PrefetchingAsyncFileReader {
                    inner: reader,
                    prefetcher: Arc::clone(&prefetcher),
                    file_metrics: config.file_metrics.clone(),
                });
                if let Some(fetcher) = direct_fetcher.take() {
                    direct_fetcher = Some(Arc::new(DirectRangeFetcher {
                        store: Arc::clone(&fetcher.store),
                        location: fetcher.location.clone(),
                        file_size: fetcher.file_size,
                        file_metrics: fetcher.file_metrics.clone(),
                        prefetcher: Some(prefetcher),
                    }));
                }
            }
        }

        let file_surviving_rgs = pending.len();
        let file_rf_plan = config.adaptive_context.as_ref().map(|adaptive| {
            adaptive.build_file_row_filter_plan(config.row_filter_context.candidates())
        });
        Self::Filtered(Box::new(FilteredBufferedReaders {
            pending,
            file_surviving_rgs,
            active_split: None,
            reader_metadata: config.reader_metadata,
            projection: config.projection,
            bulk_projection: config.bulk_projection,
            row_filter_context: config.row_filter_context,
            row_filter_skipped_fully_matched: config.row_filter_skipped_fully_matched,
            batch_size: config.batch_size,
            force_filter_selections: config.force_filter_selections,
            max_predicate_cache_size: config.max_predicate_cache_size,
            arrow_reader_metrics: config.arrow_reader_metrics,
            predicate_cache_inner_records,
            predicate_cache_records,
            file_name: config.file_name,
            baseline: config.baseline,
            byte_progress: config.byte_progress,
            reader,
            direct_fetcher,
            has_prefetcher,
            in_flight: None,
            handback_rx: None,
            split_context: config.split_context,
            adaptive_context: config.adaptive_context,
            prefetch_controller: config.prefetch_controller,
            file_rf_plan,
            row_group_pruner: config.row_group_pruner.map(|p| Arc::new(Mutex::new(p))),
            row_groups_pruned_dynamic: config.row_groups_pruned_dynamic,
        }))
    }
}

impl fmt::Debug for BufferedReaders {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferedReaders").finish_non_exhaustive()
    }
}

impl MorselPlanner for BufferedReaders {
    fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
        match *self {
            Self::Plain(plain) => plain.plan(),
            Self::SplitPlain(split) => split.plan(),
            Self::Filtered(filtered) => filtered.plan(),
        }
    }
}

impl PlainBufferedReaders {
    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let elapsed_compute = self.baseline.elapsed_compute().clone();
        let _timer = elapsed_compute.timer();
        if let Some((ranges, bytes)) = self.ranges.take() {
            self.decoder.push_ranges(ranges, bytes)?;
        }
        if self.row_group_pruner.is_some()
            && self.decoder.is_at_row_group_boundary()
            && !self.rg_plan.is_empty()
        {
            let remaining = self.decoder.row_groups_remaining();
            while self.rg_plan.len() > remaining {
                let entry = self.rg_plan.pop_front().unwrap();
                let _ = self.rg_selections.pop_front();
                self.byte_progress.credit(entry.bytes);
            }
            if let Some(pruner) = self.row_group_pruner.as_mut() {
                let mut pruned_count = 0usize;
                let mut kept_plan = VecDeque::with_capacity(self.rg_plan.len());
                let mut kept_selections =
                    VecDeque::with_capacity(self.rg_selections.len());
                while let (Some(entry), Some(sel)) =
                    (self.rg_plan.pop_front(), self.rg_selections.pop_front())
                {
                    if pruner.should_prune(&[entry.rg_index]) {
                        pruned_count += 1;
                        self.row_groups_pruned_dynamic.add(1);
                        self.byte_progress.credit(entry.bytes);
                    } else {
                        kept_plan.push_back(entry);
                        kept_selections.push_back(sel);
                    }
                }
                self.rg_plan = kept_plan;
                self.rg_selections = kept_selections;
                if pruned_count > 0 {
                    if self.rg_plan.is_empty() {
                        return Ok(None);
                    }
                    let builder =
                        self.decoder.into_builder().map_err(DataFusionError::from)?;
                    let sels: Vec<RowGroupSelection> =
                        self.rg_selections.iter().cloned().collect();
                    let metadata = builder.metadata().clone();
                    self.decoder =
                        apply_row_group_selections(builder, &sels, metadata.as_ref())
                            .build()
                            .map_err(DataFusionError::from)?;
                }
            }
        }
        let plan = match self.decoder.try_next_reader()? {
            DecodeResult::NeedsData(ranges) => {
                MorselPlan::new().with_pending_planner(async move {
                    let bytes = self.reader.get_byte_ranges(ranges.clone()).await?;
                    self.ranges = Some((ranges, bytes));
                    Ok(Box::new(BufferedReaders::Plain(self)) as Box<dyn MorselPlanner>)
                })
            }
            DecodeResult::Data(reader) => {
                // After extraction the decoder is at a boundary. It may have
                // skipped empty selections before arriving at this reader.
                let remaining = self.decoder.row_groups_remaining();
                let mut compressed_bytes = 0;
                while self.rg_plan.len() > remaining {
                    compressed_bytes = self.rg_plan.pop_front().unwrap().bytes;
                    let _ = self.rg_selections.pop_front();
                    self.byte_progress.credit(compressed_bytes);
                }
                let reader = BufferedReader {
                    reader,
                    compressed_bytes,
                    projection: Arc::clone(&self.projection),
                    file_name: Arc::clone(&self.file_name),
                    row_context: None,
                    elapsed_compute: elapsed_compute.clone(),
                    cache_metrics: None,
                    decoded_lease: None,
                    in_flight_guard: None,
                    rg_handle: None,
                };
                MorselPlan::new()
                    .with_morsels(vec![Box::new(reader)])
                    .with_planners(vec![Box::new(BufferedReaders::Plain(self))])
            }
            DecodeResult::Finished => return Ok(None),
        };
        Ok(Some(plan))
    }
}

impl SplitPlainBufferedReaders {
    pub(super) fn attach_prefetcher(
        mut self: Box<Self>,
        store: Arc<dyn ObjectStore>,
        location: Path,
        file_metrics: ParquetFileMetrics,
    ) -> Box<Self> {
        if !self.split_context.allow_work_unit_prefetch() {
            return self;
        }
        let surviving_rgs: Vec<(usize, Option<&RowSelection>, bool)> = self
            .pending
            .iter()
            .map(|work| match work {
                PlainRgWork::Unsplit { selection, entry } => {
                    (entry.rg_index, selection.selection(), true)
                }
                PlainRgWork::Split {
                    rg_index,
                    original_selection,
                    ..
                } => (*rg_index, original_selection.selection(), true),
            })
            .collect();
        let proj_mask = self.projection.projection_mask();
        if let Some(prefetcher) = WorkUnitPrefetcher::try_new_with_selections(
            store,
            location,
            self.reader_metadata.metadata(),
            &surviving_rgs,
            |leaf_idx| proj_mask.leaf_included(leaf_idx),
            |leaf_idx| proj_mask.leaf_included(leaf_idx),
            |_| false,
            self.batch_size,
            true,
            None,
        ) {
            let inner = self.reader;
            self.reader = Box::new(PrefetchingAsyncFileReader {
                inner,
                prefetcher,
                file_metrics,
            });
            self.has_prefetcher = true;
        }
        self
    }

    fn build_decoder(&self, selection: RowGroupSelection) -> Result<ParquetPushDecoder> {
        let mut builder = apply_row_group_selections(
            ParquetPushDecoderBuilder::new_with_metadata(self.reader_metadata.clone())
                .with_projection(self.projection.projection_mask().clone())
                .with_batch_size(self.batch_size)
                .with_metrics(self.arrow_reader_metrics.clone()),
            &[selection],
            self.reader_metadata.metadata(),
        );
        if self.force_filter_selections {
            builder = builder.with_row_selection_policy(RowSelectionPolicy::Selectors);
        }
        Ok(builder.build()?)
    }

    fn slice_context(&self, rg_index: usize, row_range: &Range<usize>) -> String {
        format!(
            "file={}, row_group={rg_index}, rows={}..{}",
            self.file_name, row_range.start, row_range.end
        )
    }

    fn publish_morsel(self: Box<Self>, morsel: Box<dyn Morsel>) -> MorselPlan {
        let mut plan = MorselPlan::new().with_morsels(vec![morsel]);
        if self.active.is_some() || !self.pending.is_empty() {
            plan = plan.with_planners(vec![Box::new(BufferedReaders::SplitPlain(self))]);
        }
        plan
    }

    /// Before any slice of the active split row group has been published, fall
    /// back cleanly to the unsplit reader instead of failing on memory pressure.
    fn fallback_active_split_to_unsplit(&mut self) -> Result<()> {
        let Some(ActivePlainRg::Split(rg)) = self.active.take() else {
            return Ok(());
        };
        debug_assert_eq!(rg.slices_published, 0);
        let original_selection = rg.original_selection;
        let entry = rg.entry;
        // Drop frontier_guard & broker before switching to unsplit.
        drop(rg.frontier_guard);
        drop(rg.broker);
        self.split_context
            .metrics
            .record_unsplit_rg(UnsplitReason::MemoryPoolCap);
        let decoder = self.build_decoder(original_selection)?;
        self.active = Some(ActivePlainRg::Unsplit {
            decoder,
            entry,
            fetched: None,
            fetched_bytes: 0,
        });
        Ok(())
    }

    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let elapsed_compute = self.baseline.elapsed_compute().clone();
        let _timer = elapsed_compute.timer();

        loop {
            if self.active.is_none() {
                let Some(next) = self.pending.pop_front() else {
                    return Ok(None);
                };
                let (rg_index, entry_bytes) = match &next {
                    PlainRgWork::Unsplit { entry, .. } => (entry.rg_index, entry.bytes),
                    PlainRgWork::Split {
                        rg_index, entry, ..
                    } => (*rg_index, entry.bytes),
                };
                if let Some(pruner) = self.row_group_pruner.as_mut()
                    && pruner.should_prune(&[rg_index])
                {
                    self.row_groups_pruned_dynamic.add(1);
                    self.byte_progress.credit(entry_bytes);
                    continue;
                }
                match next {
                    PlainRgWork::Unsplit { selection, entry } => {
                        let decoder = self.build_decoder(selection)?;
                        self.active = Some(ActivePlainRg::Unsplit {
                            decoder,
                            entry,
                            fetched: None,
                            fetched_bytes: 0,
                        });
                    }
                    PlainRgWork::Split {
                        rg_index,
                        original_selection,
                        entry,
                        plan,
                    } => {
                        let frontier_guard =
                            self.split_context.budget.try_acquire_frontier(
                                plan.frontier_bytes,
                                plan.pool_frontier_bytes,
                            );
                        self.active =
                            Some(ActivePlainRg::Split(Box::new(ActiveSplitPlainRg {
                                rg_index,
                                original_selection,
                                entry,
                                plan,
                                slices_published: 0,
                                frontier_guard,
                                broker: RangeBroker::new(),
                                in_flight_slice: None,
                            })));
                    }
                }
            }

            match self.active.take().unwrap() {
                ActivePlainRg::Unsplit {
                    mut decoder,
                    entry,
                    mut fetched,
                    mut fetched_bytes,
                } => {
                    if let Some((ranges, bytes)) = fetched.take() {
                        fetched_bytes += bytes.iter().map(Bytes::len).sum::<usize>();
                        decoder.push_ranges(ranges, bytes)?;
                    }
                    match decoder.try_next_reader()? {
                        DecodeResult::NeedsData(ranges) => {
                            self.active = Some(ActivePlainRg::Unsplit {
                                decoder,
                                entry,
                                fetched: None,
                                fetched_bytes,
                            });
                            return Ok(Some(MorselPlan::new().with_pending_planner(
                                async move {
                                    let bytes = self
                                        .reader
                                        .get_byte_ranges(ranges.clone())
                                        .await?;
                                    if let Some(ActivePlainRg::Unsplit {
                                        fetched, ..
                                    }) = self.active.as_mut()
                                    {
                                        *fetched = Some((ranges, bytes));
                                    }
                                    Ok(Box::new(BufferedReaders::SplitPlain(self))
                                        as Box<dyn MorselPlanner>)
                                },
                            )));
                        }
                        DecodeResult::Data(reader) => {
                            self.byte_progress.credit(entry.bytes);
                            let morsel = Box::new(BufferedReader {
                                reader,
                                compressed_bytes: fetched_bytes as u64,
                                projection: Arc::clone(&self.projection),
                                file_name: Arc::clone(&self.file_name),
                                row_context: None,
                                elapsed_compute: elapsed_compute.clone(),
                                cache_metrics: None,
                                decoded_lease: None,
                                in_flight_guard: None,
                                rg_handle: None,
                            });
                            return Ok(Some(self.publish_morsel(morsel)));
                        }
                        DecodeResult::Finished => {
                            self.byte_progress.credit(entry.bytes);
                        }
                    }
                }
                ActivePlainRg::Split(mut rg) => {
                    if rg.frontier_guard.is_none() {
                        let frontier_bytes = rg.plan.frontier_bytes;
                        let pool_frontier_bytes = rg.plan.pool_frontier_bytes;
                        let is_first_slice = rg.slices_published == 0;
                        let budget = Arc::clone(&self.split_context.budget);
                        self.active = Some(ActivePlainRg::Split(rg));
                        return Ok(Some(MorselPlan::new().with_pending_planner(
                            async move {
                                match budget
                                    .acquire_frontier(frontier_bytes, pool_frontier_bytes)
                                    .await
                                {
                                    Ok(guard) => {
                                        if let Some(ActivePlainRg::Split(rg)) =
                                            self.active.as_mut()
                                        {
                                            rg.frontier_guard = Some(guard);
                                        }
                                    }
                                    Err(DataFusionError::ResourcesExhausted(_))
                                        if is_first_slice =>
                                    {
                                        self.fallback_active_split_to_unsplit()?;
                                    }
                                    Err(err) => return Err(err),
                                }
                                Ok(Box::new(BufferedReaders::SplitPlain(self))
                                    as Box<dyn MorselPlanner>)
                            },
                        )));
                    }

                    if let Some(in_flight) = rg.in_flight_slice.take() {
                        let InFlightPlainSlice {
                            slice_idx,
                            row_range,
                            selected_rows,
                            mut decoder,
                            requested_ranges,
                            resolved_bytes,
                            decoded_lease,
                            compressed_bytes,
                        } = in_flight;
                        let ctx = self.slice_context(rg.rg_index, &row_range);
                        if !requested_ranges.is_empty() {
                            decoder
                                .push_ranges(requested_ranges, resolved_bytes)
                                .map_err(|e| {
                                    DataFusionError::from(e).context(format!(
                                        "Pushing Parquet split ranges ({ctx})"
                                    ))
                                })?;
                        }
                        match decoder.try_next_reader().map_err(|e| {
                            DataFusionError::from(e).context(format!(
                                "Preparing Parquet split reader ({ctx})"
                            ))
                        })? {
                            DecodeResult::NeedsData(more_ranges) => {
                                // Rare multi-step plain decode: fetch additional ranges
                                // while retaining the already-acquired decoded lease.
                                let rg_index = rg.rg_index;
                                let misses = rg.broker.partition_misses(&more_ranges);
                                let coalesced = coalesce_misses_bounded(
                                    misses,
                                    &rg.plan.last_consumer,
                                    slice_idx,
                                    self.split_context.config.max_coalesced_request_bytes,
                                    &rg.plan.chunk_boundaries,
                                );
                                let (lease_lengths, has_ephemeral) =
                                    plan_range_broker_leases(
                                        &coalesced,
                                        &rg.plan.last_consumer,
                                        slice_idx,
                                    );
                                self.active = Some(ActivePlainRg::Split(rg));
                                return Ok(Some(MorselPlan::new().with_pending_planner(
                                    async move {
                                        let (leases, _, _) = self
                                            .split_context
                                            .budget
                                            .reserve_for_fetch(&lease_lengths, || 0, 0)
                                            .await?;
                                        let fetch_ranges: Vec<Range<u64>> = coalesced
                                            .iter()
                                            .map(|c| c.range.clone())
                                            .collect();
                                        let raw = if fetch_ranges.is_empty() {
                                            Vec::new()
                                        } else {
                                            self.reader
                                                .get_byte_ranges(fetch_ranges)
                                                .await
                                                .map_err(|e| {
                                                    DataFusionError::from(e).context(
                                                        format!(
                                                            "Reading Parquet split morsel ({ctx})"
                                                        ),
                                                    )
                                                })?
                                        };
                                        let resolved = if let Some(
                                            ActivePlainRg::Split(rg),
                                        ) = self.active.as_mut()
                                        {
                                            rg.broker.complete_fetch(
                                                &more_ranges,
                                                &coalesced,
                                                raw,
                                                leases,
                                                has_ephemeral,
                                                &rg.plan.last_consumer,
                                                slice_idx,
                                                &self.split_context.metrics,
                                                &ctx,
                                            )?
                                        } else {
                                            unreachable!()
                                        };
                                        let added: usize =
                                            resolved.iter().map(Bytes::len).sum();
                                        if let Some(ActivePlainRg::Split(rg)) =
                                            self.active.as_mut()
                                        {
                                            debug_assert_eq!(rg.rg_index, rg_index);
                                            rg.in_flight_slice =
                                                Some(InFlightPlainSlice {
                                                    slice_idx,
                                                    row_range,
                                                    selected_rows,
                                                    decoder,
                                                    requested_ranges: more_ranges,
                                                    resolved_bytes: resolved,
                                                    decoded_lease,
                                                    compressed_bytes: compressed_bytes
                                                        + added,
                                                });
                                        }
                                        Ok(Box::new(BufferedReaders::SplitPlain(self))
                                            as Box<dyn MorselPlanner>)
                                    },
                                )));
                            }
                            DecodeResult::Data(reader) => {
                                if rg.slices_published == 0 {
                                    self.split_context.metrics.record_split_rg();
                                }
                                rg.slices_published += 1;
                                self.split_context.metrics.record_slice(selected_rows);
                                let rg_index = rg.rg_index;
                                // Register the decode reader BEFORE dropping `rg`
                                // (and `rg.frontier_guard`) so waiting lanes never
                                // observe zero active lanes + zero in-flight readers
                                // while this reader's compressed bytes are still live.
                                let in_flight_guard =
                                    self.split_context.budget.track_decode_reader();
                                if rg.plan.slices.is_empty() {
                                    self.byte_progress.credit(rg.entry.bytes);
                                    drop(rg);
                                } else {
                                    self.active = Some(ActivePlainRg::Split(rg));
                                }
                                let morsel = Box::new(BufferedReader {
                                    reader,
                                    compressed_bytes: compressed_bytes as u64,
                                    projection: Arc::clone(&self.projection),
                                    file_name: Arc::clone(&self.file_name),
                                    row_context: Some((rg_index, row_range)),
                                    elapsed_compute: elapsed_compute.clone(),
                                    cache_metrics: None,
                                    decoded_lease: Some(decoded_lease),
                                    in_flight_guard: Some(in_flight_guard),
                                    rg_handle: None,
                                });
                                return Ok(Some(self.publish_morsel(morsel)));
                            }
                            DecodeResult::Finished => {
                                if rg.plan.slices.is_empty() {
                                    self.byte_progress.credit(rg.entry.bytes);
                                } else {
                                    self.active = Some(ActivePlainRg::Split(rg));
                                }
                                continue;
                            }
                        }
                    }

                    let Some(slice) = rg.plan.slices.pop_front() else {
                        self.byte_progress.credit(rg.entry.bytes);
                        continue;
                    };
                    let ctx = self.slice_context(rg.rg_index, &slice.row_range);
                    let mut decoder = self
                        .build_decoder(RowGroupSelection::new(
                            rg.rg_index,
                            Some(slice.selection),
                        ))
                        .map_err(|e| {
                            e.context(format!("Building Parquet split decoder ({ctx})"))
                        })?;

                    match decoder.try_next_reader().map_err(|e| {
                        DataFusionError::from(e)
                            .context(format!("Preparing Parquet split reader ({ctx})"))
                    })? {
                        DecodeResult::NeedsData(requested_ranges) => {
                            let misses = rg.broker.partition_misses(&requested_ranges);
                            let decoded_estimate = slice.decoded_estimate;
                            let is_first_slice = rg.slices_published == 0;
                            if misses.is_empty() {
                                if let Some(decoded_lease) = self
                                    .split_context
                                    .budget
                                    .try_reserve_decoded_sync(decoded_estimate)
                                {
                                    let resolved_bytes = rg.broker.serve_hits_only(
                                        &requested_ranges,
                                        slice.slice_idx,
                                        &self.split_context.metrics,
                                        &ctx,
                                    )?;
                                    let compressed_bytes: usize =
                                        resolved_bytes.iter().map(Bytes::len).sum();
                                    rg.in_flight_slice = Some(InFlightPlainSlice {
                                        slice_idx: slice.slice_idx,
                                        row_range: slice.row_range,
                                        selected_rows: slice.selected_rows,
                                        decoder,
                                        requested_ranges,
                                        resolved_bytes,
                                        decoded_lease,
                                        compressed_bytes,
                                    });
                                    self.active = Some(ActivePlainRg::Split(rg));
                                    continue;
                                }
                                self.active = Some(ActivePlainRg::Split(rg));
                                return Ok(Some(MorselPlan::new().with_pending_planner(
                                    async move {
                                        let decoded_lease = match self
                                            .split_context
                                            .budget
                                            .reserve_decoded(decoded_estimate)
                                            .await
                                        {
                                            Ok(lease) => lease,
                                            Err(DataFusionError::ResourcesExhausted(
                                                _,
                                            )) if is_first_slice => {
                                                self.fallback_active_split_to_unsplit()?;
                                                return Ok(Box::new(
                                                    BufferedReaders::SplitPlain(self),
                                                )
                                                    as Box<dyn MorselPlanner>);
                                            }
                                            Err(err) => return Err(err),
                                        };
                                        if let Some(ActivePlainRg::Split(rg)) =
                                            self.active.as_mut()
                                        {
                                            let resolved_bytes =
                                                rg.broker.serve_hits_only(
                                                    &requested_ranges,
                                                    slice.slice_idx,
                                                    &self.split_context.metrics,
                                                    &ctx,
                                                )?;
                                            let compressed_bytes: usize = resolved_bytes
                                                .iter()
                                                .map(Bytes::len)
                                                .sum();
                                            rg.in_flight_slice =
                                                Some(InFlightPlainSlice {
                                                    slice_idx: slice.slice_idx,
                                                    row_range: slice.row_range,
                                                    selected_rows: slice.selected_rows,
                                                    decoder,
                                                    requested_ranges,
                                                    resolved_bytes,
                                                    decoded_lease,
                                                    compressed_bytes,
                                                });
                                        }
                                        Ok(Box::new(BufferedReaders::SplitPlain(self))
                                            as Box<dyn MorselPlanner>)
                                    },
                                )));
                            }

                            // When `prefetch_rg_ranges` is enabled and no
                            // `WorkUnitPrefetcher` is attached, batch uncached
                            // ranges from future slices of this RG into the same
                            // `get_byte_ranges` call (bounded by frontier-safe
                            // headroom and never crossing column-chunk
                            // boundaries) so remote stores do not pay one
                            // sequential round-trip per slice.
                            let prefetch_coalesced = if self
                                .split_context
                                .config
                                .prefetch_rg_ranges
                                && !self.has_prefetcher
                                && !rg.plan.slices.is_empty()
                            {
                                let headroom =
                                    self.split_context.budget.prefetch_headroom_bytes();
                                let cur_bytes: usize = misses
                                    .iter()
                                    .map(|r| (r.end - r.start) as usize)
                                    .sum();
                                if headroom > cur_bytes {
                                    let mut batch = misses.clone();
                                    let mut seen: HashSet<(u64, u64)> =
                                        misses.iter().map(|r| (r.start, r.end)).collect();
                                    let mut total_batch_bytes = cur_bytes;
                                    let mut included_future = false;
                                    for future_slice in &rg.plan.slices {
                                        let mut slice_new: Vec<(u64, u64)> = Vec::new();
                                        let mut slice_new_bytes = 0usize;
                                        for &(s, e) in &future_slice.all_ranges {
                                            let key = (s, e);
                                            if seen.contains(&key)
                                                || rg.broker.entries.contains_key(&key)
                                            {
                                                continue;
                                            }
                                            slice_new_bytes = slice_new_bytes
                                                .saturating_add((e - s) as usize);
                                            slice_new.push(key);
                                        }
                                        if total_batch_bytes
                                            .saturating_add(slice_new_bytes)
                                            > headroom
                                        {
                                            break;
                                        }
                                        if !slice_new.is_empty() {
                                            included_future = true;
                                            total_batch_bytes += slice_new_bytes;
                                            for (s, e) in slice_new {
                                                seen.insert((s, e));
                                                batch.push(s..e);
                                            }
                                        }
                                    }
                                    included_future.then(|| {
                                        coalesce_adjacent_ranges_bounded(
                                            batch,
                                            DEFAULT_PREFETCH_COALESCED_MAX_BYTES,
                                            &rg.plan.chunk_boundaries,
                                        )
                                    })
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                            let coalesced = coalesce_misses_bounded(
                                misses,
                                &rg.plan.last_consumer,
                                slice.slice_idx,
                                self.split_context.config.max_coalesced_request_bytes,
                                &rg.plan.chunk_boundaries,
                            );
                            let (lease_lengths, has_ephemeral) = plan_range_broker_leases(
                                &coalesced,
                                &rg.plan.last_consumer,
                                slice.slice_idx,
                            );
                            let fetch_ranges: Vec<Range<u64>> =
                                coalesced.iter().map(|c| c.range.clone()).collect();
                            self.active = Some(ActivePlainRg::Split(rg));
                            return Ok(Some(MorselPlan::new().with_pending_planner(
                                async move {
                                    if let Some(pf_coalesced) = prefetch_coalesced {
                                        let member_lengths: Vec<usize> = pf_coalesced
                                            .iter()
                                            .flat_map(|c| {
                                                c.members
                                                    .iter()
                                                    .map(|m| (m.end - m.start) as usize)
                                            })
                                            .collect();
                                        if let Some((leases, decoded_lease)) = self
                                            .split_context
                                            .budget
                                            .try_reserve_for_prefetch(
                                                &member_lengths,
                                                decoded_estimate,
                                            )
                                        {
                                            let pf_ranges: Vec<Range<u64>> = pf_coalesced
                                                .iter()
                                                .map(|c| c.range.clone())
                                                .collect();
                                            let raw = self
                                                .reader
                                                .get_byte_ranges(pf_ranges)
                                                .await
                                                .map_err(|e| {
                                                    DataFusionError::from(e).context(
                                                        format!(
                                                            "Reading Parquet split morsel ({ctx})"
                                                        ),
                                                    )
                                                })?;
                                            if let Some(ActivePlainRg::Split(rg)) =
                                                self.active.as_mut()
                                            {
                                                let resolved_bytes = rg
                                                    .broker
                                                    .complete_prefetch_fetch(
                                                        &requested_ranges,
                                                        &pf_coalesced,
                                                        raw,
                                                        leases,
                                                        &rg.plan.last_consumer,
                                                        slice.slice_idx,
                                                        &self.split_context.metrics,
                                                        &ctx,
                                                    )?;
                                                let compressed_bytes: usize =
                                                    resolved_bytes
                                                        .iter()
                                                        .map(Bytes::len)
                                                        .sum();
                                                rg.in_flight_slice =
                                                    Some(InFlightPlainSlice {
                                                        slice_idx: slice.slice_idx,
                                                        row_range: slice.row_range,
                                                        selected_rows: slice
                                                            .selected_rows,
                                                        decoder,
                                                        requested_ranges,
                                                        resolved_bytes,
                                                        decoded_lease,
                                                        compressed_bytes,
                                                    });
                                            }
                                            return Ok(Box::new(
                                                BufferedReaders::SplitPlain(self),
                                            )
                                                as Box<dyn MorselPlanner>);
                                        }
                                    }
                                    let (leases, _phase2, decoded_lease) = match self
                                        .split_context
                                        .budget
                                        .reserve_for_fetch(
                                            &lease_lengths,
                                            || 0,
                                            decoded_estimate,
                                        )
                                        .await
                                    {
                                        Ok(res) => res,
                                        Err(DataFusionError::ResourcesExhausted(_))
                                            if is_first_slice =>
                                        {
                                            self.fallback_active_split_to_unsplit()?;
                                            return Ok(Box::new(
                                                BufferedReaders::SplitPlain(self),
                                            )
                                                as Box<dyn MorselPlanner>);
                                        }
                                        Err(err) => return Err(err),
                                    };
                                    let raw = self
                                        .reader
                                        .get_byte_ranges(fetch_ranges)
                                        .await
                                        .map_err(|e| {
                                            DataFusionError::from(e).context(format!(
                                                "Reading Parquet split morsel ({ctx})"
                                            ))
                                        })?;
                                    if let Some(ActivePlainRg::Split(rg)) =
                                        self.active.as_mut()
                                    {
                                        let resolved_bytes = rg.broker.complete_fetch(
                                            &requested_ranges,
                                            &coalesced,
                                            raw,
                                            leases,
                                            has_ephemeral,
                                            &rg.plan.last_consumer,
                                            slice.slice_idx,
                                            &self.split_context.metrics,
                                            &ctx,
                                        )?;
                                        let compressed_bytes: usize =
                                            resolved_bytes.iter().map(Bytes::len).sum();
                                        rg.in_flight_slice = Some(InFlightPlainSlice {
                                            slice_idx: slice.slice_idx,
                                            row_range: slice.row_range,
                                            selected_rows: slice.selected_rows,
                                            decoder,
                                            requested_ranges,
                                            resolved_bytes,
                                            decoded_lease,
                                            compressed_bytes,
                                        });
                                    }
                                    Ok(Box::new(BufferedReaders::SplitPlain(self))
                                        as Box<dyn MorselPlanner>)
                                },
                            )));
                        }
                        DecodeResult::Data(reader) => {
                            let decoded_estimate = slice.decoded_estimate;
                            let is_first_slice = rg.slices_published == 0;
                            let decoded_lease = self
                                .split_context
                                .budget
                                .try_reserve_decoded_sync(decoded_estimate);
                            let Some(decoded_lease) = decoded_lease else {
                                let rg_index = rg.rg_index;
                                let row_range = slice.row_range;
                                let selected_rows = slice.selected_rows;
                                let last_slice = rg.plan.slices.is_empty();
                                let entry_bytes = rg.entry.bytes;
                                // Keep `rg` (and `frontier_guard`) alive across the
                                // reservation wait so slice 0 can fall back cleanly.
                                self.active = Some(ActivePlainRg::Split(rg));
                                let projection = Arc::clone(&self.projection);
                                let file_name = Arc::clone(&self.file_name);
                                let split_context = Arc::clone(&self.split_context);
                                let elapsed_compute_owned = elapsed_compute.clone();
                                return Ok(Some(MorselPlan::new().with_pending_planner(
                                    async move {
                                        let decoded_lease = match split_context
                                            .budget
                                            .reserve_decoded(decoded_estimate)
                                            .await
                                        {
                                            Ok(lease) => lease,
                                            Err(DataFusionError::ResourcesExhausted(
                                                _,
                                            )) if is_first_slice => {
                                                self.fallback_active_split_to_unsplit()?;
                                                return Ok(Box::new(
                                                    BufferedReaders::SplitPlain(self),
                                                )
                                                    as Box<dyn MorselPlanner>);
                                            }
                                            Err(err) => return Err(err),
                                        };
                                        if is_first_slice {
                                            split_context.metrics.record_split_rg();
                                        }
                                        split_context.metrics.record_slice(selected_rows);
                                        let in_flight_guard =
                                            split_context.budget.track_decode_reader();
                                        if last_slice {
                                            self.byte_progress.credit(entry_bytes);
                                            self.active = None;
                                        } else if let Some(ActivePlainRg::Split(rg)) =
                                            self.active.as_mut()
                                        {
                                            rg.slices_published += 1;
                                        }
                                        let morsel = Box::new(BufferedReader {
                                            reader,
                                            compressed_bytes: 0,
                                            projection,
                                            file_name,
                                            row_context: Some((rg_index, row_range)),
                                            elapsed_compute: elapsed_compute_owned,
                                            cache_metrics: None,
                                            decoded_lease: Some(decoded_lease),
                                            in_flight_guard: Some(in_flight_guard),
                                            rg_handle: None,
                                        });
                                        Ok(Box::new(PublishReadyMorsel {
                                            morsel: Some(morsel),
                                            continuation: if self.active.is_some()
                                                || !self.pending.is_empty()
                                            {
                                                Some(Box::new(
                                                    BufferedReaders::SplitPlain(self),
                                                ))
                                            } else {
                                                None
                                            },
                                        })
                                            as Box<dyn MorselPlanner>)
                                    },
                                )));
                            };
                            if rg.slices_published == 0 {
                                self.split_context.metrics.record_split_rg();
                            }
                            rg.slices_published += 1;
                            self.split_context.metrics.record_slice(slice.selected_rows);
                            let rg_index = rg.rg_index;
                            let in_flight_guard =
                                self.split_context.budget.track_decode_reader();
                            if rg.plan.slices.is_empty() {
                                self.byte_progress.credit(rg.entry.bytes);
                                drop(rg);
                            } else {
                                self.active = Some(ActivePlainRg::Split(rg));
                            }
                            let morsel = Box::new(BufferedReader {
                                reader,
                                compressed_bytes: 0,
                                projection: Arc::clone(&self.projection),
                                file_name: Arc::clone(&self.file_name),
                                row_context: Some((rg_index, slice.row_range)),
                                elapsed_compute: elapsed_compute.clone(),
                                cache_metrics: None,
                                decoded_lease: Some(decoded_lease),
                                in_flight_guard: Some(in_flight_guard),
                                rg_handle: None,
                            });
                            return Ok(Some(self.publish_morsel(morsel)));
                        }
                        DecodeResult::Finished => {
                            rg.broker.evict_through(slice.slice_idx);
                            if rg.plan.slices.is_empty() {
                                self.byte_progress.credit(rg.entry.bytes);
                            } else {
                                self.active = Some(ActivePlainRg::Split(rg));
                            }
                        }
                    }
                }
            }
        }
    }
}

struct PublishReadyMorsel {
    morsel: Option<Box<dyn Morsel>>,
    continuation: Option<Box<dyn MorselPlanner>>,
}

impl fmt::Debug for PublishReadyMorsel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PublishReadyMorsel").finish_non_exhaustive()
    }
}

impl MorselPlanner for PublishReadyMorsel {
    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let mut plan = MorselPlan::new();
        if let Some(morsel) = self.morsel.take() {
            plan = plan.with_morsels(vec![morsel]);
        }
        if let Some(cont) = self.continuation.take() {
            plan = plan.with_planners(vec![cont]);
        }
        Ok(Some(plan))
    }
}

struct DirectRangeFetcher {
    store: Arc<dyn ObjectStore>,
    location: Path,
    file_size: u64,
    file_metrics: ParquetFileMetrics,
    prefetcher: Option<Arc<WorkUnitPrefetcher>>,
}

impl DirectRangeFetcher {
    async fn get_byte_ranges(&self, ranges: Vec<Range<u64>>) -> Result<Vec<Bytes>> {
        let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
        self.file_metrics.bytes_scanned.add(total as usize);
        if let Some(prefetcher) = &self.prefetcher {
            return prefetcher.get_byte_ranges(ranges).await;
        }
        self.store
            .get_ranges(&self.location, &ranges)
            .await
            .map_err(|err| DataFusionError::from(ParquetError::External(Box::new(err))))
    }
}

#[derive(Clone, Copy, Debug)]
struct PrefetchSettings {
    depth: usize,
    chunk_bytes: u64,
    gap_bytes: u64,
}

fn prefetch_settings() -> PrefetchSettings {
    static SETTINGS: std::sync::OnceLock<PrefetchSettings> = std::sync::OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let depth = std::env::var("DATAFUSION_MORSEL_PREFETCH_DEPTH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4);
        let chunk_bytes = std::env::var("DATAFUSION_MORSEL_PREFETCH_CHUNK_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(16 * 1024 * 1024);
        let gap_bytes = std::env::var("DATAFUSION_MORSEL_PREFETCH_GAP_BYTES")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .unwrap_or(256 * 1024);
        PrefetchSettings {
            depth,
            chunk_bytes: chunk_bytes.max(1024 * 1024),
            gap_bytes,
        }
    })
}

type PrefetchChunkResult = std::result::Result<Arc<Vec<(Range<u64>, Bytes)>>, String>;
type PrefetchChunkFuture = Shared<BoxFuture<'static, PrefetchChunkResult>>;

/// Scan-wide prefetch mode for filtered Parquet scans.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefetchMode {
    /// Prefetch only Phase-1 predicate columns; Phase-2 payload pages are
    /// fetched lazily after `RowFilter` + page-index pruning.
    Phase1Only = 0,
    /// Prefetch all projected + predicate columns together in one coalesced read.
    Combined = 1,
}

const PREFETCH_WARMUP_SAMPLES: usize = 4;
const PREFETCH_EWMA_ALPHA: f64 = 0.25;
const PREFETCH_ENTER_COMBINED_RATIO: f64 = 0.75;
const PREFETCH_EXIT_COMBINED_RATIO: f64 = 0.50;
const MAX_PHASE1_CHUNK_RGS: usize = 4;

#[derive(Debug, Default)]
struct PrefetchModeStats {
    samples: usize,
    ewma_read: f64,
    ewma_total: f64,
}

/// Bidirectional scan-wide controller choosing between `Phase1Only` and
/// `Combined` prefetch based solely on the observed Phase-2 payload read
/// fraction `p_read / p_total` (with hysteresis to prevent flapping).
#[derive(Debug)]
pub(crate) struct PrefetchModeController {
    mode: AtomicU8,
    stats: Mutex<PrefetchModeStats>,
}

impl PrefetchModeController {
    pub(crate) fn new() -> Self {
        Self {
            mode: AtomicU8::new(PrefetchMode::Phase1Only as u8),
            stats: Mutex::new(PrefetchModeStats::default()),
        }
    }

    pub(crate) fn mode(&self) -> PrefetchMode {
        if self.mode.load(Ordering::Relaxed) == PrefetchMode::Combined as u8 {
            PrefetchMode::Combined
        } else {
            PrefetchMode::Phase1Only
        }
    }

    /// Record one completed row group's post-RowFilter payload bytes requested
    /// (`payload_read`) versus total compressed payload bytes (`payload_total`).
    pub(crate) fn observe(&self, payload_read: u64, payload_total: u64) {
        if payload_total == 0 {
            return;
        }
        let read = payload_read.min(payload_total) as f64;
        let total = payload_total as f64;
        let mut s = self.stats.lock();
        if s.samples == 0 {
            s.ewma_read = read;
            s.ewma_total = total;
        } else {
            s.ewma_read =
                (1.0 - PREFETCH_EWMA_ALPHA) * s.ewma_read + PREFETCH_EWMA_ALPHA * read;
            s.ewma_total =
                (1.0 - PREFETCH_EWMA_ALPHA) * s.ewma_total + PREFETCH_EWMA_ALPHA * total;
        }
        s.samples += 1;
        if s.samples < PREFETCH_WARMUP_SAMPLES || s.ewma_total <= 0.0 {
            return;
        }
        let ratio = s.ewma_read / s.ewma_total;
        let cur = self.mode();
        match cur {
            PrefetchMode::Phase1Only if ratio >= PREFETCH_ENTER_COMBINED_RATIO => {
                self.mode
                    .store(PrefetchMode::Combined as u8, Ordering::Relaxed);
            }
            PrefetchMode::Combined if ratio <= PREFETCH_EXIT_COMBINED_RATIO => {
                self.mode
                    .store(PrefetchMode::Phase1Only as u8, Ordering::Relaxed);
            }
            _ => {}
        }
    }
}

struct SpawnedChunk {
    spans: Vec<Range<u64>>,
    min_offset: u64,
    max_offset: u64,
    fut: PrefetchChunkFuture,
}

struct PrefetchDynamicState {
    next_rg: usize,
    chunks: Vec<SpawnedChunk>,
    abort_handles: Vec<tokio::task::AbortHandle>,
}

fn coalesce_spans(
    mut raw: Vec<Range<u64>>,
    gap_bytes: u64,
    max_span_bytes: u64,
) -> Vec<Range<u64>> {
    raw.sort_unstable_by_key(|r| (r.start, r.end));
    raw.dedup();
    let mut coalesced: Vec<Range<u64>> = Vec::new();
    for r in raw {
        if let Some(last) = coalesced.last_mut() {
            let merged_end = last.end.max(r.end);
            if r.start <= last.end.saturating_add(gap_bytes)
                && merged_end.saturating_sub(last.start) <= max_span_bytes
            {
                last.end = merged_end;
                continue;
            }
        }
        coalesced.push(r);
    }
    coalesced
}

/// Deep multi-row-group async prefetcher for a single Parquet work unit.
///
/// Dynamically consults the scan-wide [`PrefetchModeController`] whenever
/// spawning a new prefetch chunk so scans start in `Phase1Only` (protecting
/// wide/selective queries and caches), shift to `Combined` on dense/scattered
/// scans, and shift back to `Phase1Only` if selectivity tightens mid-scan.
pub(super) struct WorkUnitPrefetcher {
    store: Arc<dyn ObjectStore>,
    location: Path,
    cfg: PrefetchSettings,
    /// When `true` (split scans), Phase-2 miss fallback merges only strictly
    /// adjacent ranges (`gap = 0`) so one slice's miss cannot bridge a gap
    /// across another slice's pages and cause duplicate downloads.
    strict_miss_coalesce: bool,
    controller: Option<Arc<PrefetchModeController>>,
    rg_phase1: Vec<Vec<Range<u64>>>,
    rg_all: Vec<Vec<Range<u64>>>,
    state: Mutex<PrefetchDynamicState>,
}

fn expand_selection_to_batch_boundaries(
    selection: &RowSelection,
    batch_size: usize,
    total_rows: usize,
) -> RowSelection {
    if batch_size == 0 || total_rows == 0 {
        return selection.clone();
    }
    let mut ranges: Vec<Range<usize>> = Vec::new();
    let mut row = 0usize;
    for sel in selection.iter() {
        let next = row.saturating_add(sel.row_count).min(total_rows);
        if !sel.skip && next > row {
            let exp_lo = (row / batch_size) * batch_size;
            let exp_hi = next
                .div_ceil(batch_size)
                .saturating_mul(batch_size)
                .min(total_rows);
            if let Some(last) = ranges.last_mut()
                && exp_lo <= last.end
            {
                last.end = last.end.max(exp_hi);
            } else {
                ranges.push(exp_lo..exp_hi);
            }
        }
        row = next;
    }
    RowSelection::from_consecutive_ranges(ranges.into_iter(), total_rows)
}

impl WorkUnitPrefetcher {
    pub(super) fn try_new(
        store: Arc<dyn ObjectStore>,
        location: Path,
        metadata: &ParquetMetaData,
        surviving_rgs: &[usize],
        phase1_leaves: impl Fn(usize) -> bool,
        all_leaves: impl Fn(usize) -> bool,
        controller: Option<Arc<PrefetchModeController>>,
    ) -> Option<Arc<Self>> {
        let rgs: Vec<(usize, Option<&RowSelection>, bool)> = surviving_rgs
            .iter()
            .map(|&idx| (idx, None, false))
            .collect();
        Self::try_new_with_selections(
            store,
            location,
            metadata,
            &rgs,
            phase1_leaves,
            all_leaves,
            |_| false,
            0,
            false,
            controller,
        )
    }

    /// Selection-aware constructor: treats `None` and selections with
    /// `skipped_row_count() == 0` as full column chunks, while for partial
    /// page-index selections with an `OffsetIndex` prefetches only the
    /// surviving data pages (+ dictionary page) so pruned pages are never
    /// downloaded on remote stores.
    ///
    /// Each entry in `surviving_rgs` is `(rg_index, selection, rg_combined)`.
    /// When `rg_combined` is `true` (e.g. `fully_matched`, `ForceBulk`, or
    /// Case-A 1-phase `BulkDecode` split RGs), Phase-1 prefetching includes
    /// all projected/bulk leaves for that row group even when sibling RGs in
    /// the same file remain in two-phase `Phase1Only` mode.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn try_new_with_selections(
        store: Arc<dyn ObjectStore>,
        location: Path,
        metadata: &ParquetMetaData,
        surviving_rgs: &[(usize, Option<&RowSelection>, bool)],
        phase1_leaves: impl Fn(usize) -> bool,
        all_leaves: impl Fn(usize) -> bool,
        cached_leaves: impl Fn(usize) -> bool,
        batch_size: usize,
        strict_miss_coalesce: bool,
        controller: Option<Arc<PrefetchModeController>>,
    ) -> Option<Arc<Self>> {
        let cfg = prefetch_settings();
        if cfg.depth == 0 || surviving_rgs.is_empty() {
            return None;
        }
        if tokio::runtime::Handle::try_current().is_err() {
            return None;
        }

        let offset_indexes = metadata.offset_index().filter(|idx| !idx.is_empty());
        let mut rg_phase1 = Vec::with_capacity(surviving_rgs.len());
        let mut rg_all = Vec::with_capacity(surviving_rgs.len());
        let mut any_ranges = false;
        for &(rg_idx, selection, rg_combined) in surviving_rgs {
            let rg = metadata.row_group(rg_idx);
            let rg_rows = usize::try_from(rg.num_rows()).unwrap_or(0);
            let effective_sel = selection.filter(|s| s.skipped_row_count() > 0);
            let expanded_sel = effective_sel.and_then(|s| {
                (!rg_combined && batch_size > 0 && rg_rows > 0)
                    .then(|| expand_selection_to_batch_boundaries(s, batch_size, rg_rows))
            });
            let rg_oi = offset_indexes.and_then(|idx| idx.get(rg_idx));
            let mut p1 = Vec::new();
            let mut all = Vec::new();
            for (leaf_idx, col) in rg.columns().iter().enumerate() {
                let in_all = all_leaves(leaf_idx);
                let in_p1 = if rg_combined {
                    in_all
                } else {
                    phase1_leaves(leaf_idx)
                };
                if !in_p1 && !in_all {
                    continue;
                }
                let (start, len) = col.byte_range();
                if len == 0 {
                    continue;
                }
                let leaf_ranges: Vec<Range<u64>> = if let Some(sel) = effective_sel
                    && let Some(oi) = rg_oi.and_then(|cols| cols.get(leaf_idx))
                    && validate_offset_index(oi.page_locations(), rg_rows, start, len)
                {
                    let locs = oi.page_locations().as_slice();
                    let use_sel = if !rg_combined && cached_leaves(leaf_idx) {
                        expanded_sel.as_ref().unwrap_or(sel)
                    } else {
                        sel
                    };
                    let mut ranges = use_sel.scan_ranges(locs);
                    if !ranges.is_empty()
                        && let Some(dict) = dictionary_range(start, locs)
                    {
                        if ranges[0].start == dict.end {
                            ranges[0].start = dict.start;
                        } else {
                            ranges.insert(0, dict);
                        }
                    }
                    ranges
                } else {
                    std::iter::once(start..(start + len)).collect()
                };
                if leaf_ranges.is_empty() {
                    continue;
                }
                any_ranges = true;
                if in_p1 {
                    p1.extend(leaf_ranges.iter().cloned());
                }
                if in_all {
                    all.extend(leaf_ranges);
                }
            }
            rg_phase1.push(p1);
            rg_all.push(all);
        }
        if !any_ranges {
            return None;
        }

        let prefetcher = Arc::new(Self {
            store,
            location,
            cfg,
            strict_miss_coalesce,
            controller,
            rg_phase1,
            rg_all,
            state: Mutex::new(PrefetchDynamicState {
                next_rg: 0,
                chunks: Vec::new(),
                abort_handles: Vec::new(),
            }),
        });
        prefetcher.ensure_window(0);
        Some(prefetcher)
    }

    /// Spawn prefetch chunks until at least `cfg.depth` chunks exist ahead of
    /// `consumed_chunk_idx` (or all surviving RGs have been scheduled).
    fn ensure_window(&self, consumed_chunk_idx: usize) {
        let mut st = self.state.lock();
        while st.next_rg < self.rg_all.len() {
            let mode = self
                .controller
                .as_ref()
                .map_or(PrefetchMode::Combined, |c| c.mode());
            let use_phase1 =
                mode == PrefetchMode::Phase1Only && self.controller.is_some();
            let eff_depth = if use_phase1 {
                self.cfg.depth.min(2)
            } else {
                self.cfg.depth
            };
            if st.chunks.len() >= consumed_chunk_idx.saturating_add(eff_depth) {
                break;
            }
            let source = if use_phase1 {
                &self.rg_phase1
            } else {
                &self.rg_all
            };
            let max_rgs = if use_phase1 {
                MAX_PHASE1_CHUNK_RGS
            } else {
                usize::MAX
            };

            let mut raw = Vec::new();
            let mut est_bytes: u64 = 0;
            let mut rgs_packed = 0usize;
            while st.next_rg < source.len() && rgs_packed < max_rgs {
                let rg_ranges = &source[st.next_rg];
                let rg_bytes: u64 = rg_ranges.iter().map(|r| r.end - r.start).sum();
                if rgs_packed > 0
                    && est_bytes.saturating_add(rg_bytes) > self.cfg.chunk_bytes
                {
                    break;
                }
                raw.extend(rg_ranges.iter().cloned());
                est_bytes = est_bytes.saturating_add(rg_bytes);
                st.next_rg += 1;
                rgs_packed += 1;
            }
            if raw.is_empty() {
                continue;
            }
            let spans = coalesce_spans(raw, self.cfg.gap_bytes, self.cfg.chunk_bytes);
            if spans.is_empty() {
                continue;
            }
            let min_offset = spans.first().unwrap().start;
            let max_offset = spans.last().unwrap().end;
            let store = Arc::clone(&self.store);
            let location = self.location.clone();
            let fetch_spans = spans.clone();
            let handle = tokio::spawn(async move {
                let results: Vec<(Range<u64>, Bytes)> = stream::iter(fetch_spans)
                    .map(|span| {
                        let store = Arc::clone(&store);
                        let location = location.clone();
                        async move {
                            let bytes = store
                                .get_range(&location, span.clone())
                                .await
                                .map_err(|e| e.to_string())?;
                            Ok::<_, String>((span, bytes))
                        }
                    })
                    .buffered(10)
                    .try_collect()
                    .await?;
                Ok(Arc::new(results))
            });
            st.abort_handles.push(handle.abort_handle());
            let fut: PrefetchChunkFuture = async move {
                match handle.await {
                    Ok(res) => res,
                    Err(join_err) => Err(format!("prefetch task failed: {join_err}")),
                }
            }
            .boxed()
            .shared();
            st.chunks.push(SpawnedChunk {
                spans,
                min_offset,
                max_offset,
                fut,
            });
        }
    }

    async fn get_byte_ranges(&self, ranges: Vec<Range<u64>>) -> Result<Vec<Bytes>> {
        if ranges.is_empty() {
            return Ok(Vec::new());
        }

        enum RangeHit {
            Single(usize, usize),
            Multi(Vec<(usize, usize)>),
            Miss,
        }

        let (assignments, needed_futs, misses, max_chunk_hit) = {
            let st = self.state.lock();
            let mut assignments: Vec<RangeHit> = Vec::with_capacity(ranges.len());
            let mut needed_ids: Vec<usize> = Vec::new();
            let mut needed_futs: Vec<(usize, PrefetchChunkFuture)> = Vec::new();
            let mut misses: Vec<(usize, Range<u64>)> = Vec::new();
            let mut max_hit: Option<usize> = None;

            for (i, req) in ranges.iter().enumerate() {
                let pos = st.chunks.partition_point(|c| c.max_offset <= req.start);
                // Walk contiguous prefetched spans (within one chunk or across
                // adjacent chunks) covering `req.start..req.end` so requests
                // straddling a 16 MiB `chunk_bytes` span boundary are served
                // by joining adjacent spans instead of re-fetching from storage.
                let mut cursor = req.start;
                let mut pieces: Vec<(usize, usize)> = Vec::new();
                let mut c_idx = pos;
                while cursor < req.end {
                    let Some(chunk) = st.chunks.get(c_idx) else {
                        break;
                    };
                    if cursor < chunk.min_offset {
                        break;
                    }
                    let mut s_idx = chunk.spans.partition_point(|s| s.end <= cursor);
                    let mut progressed = false;
                    while let Some(span) = chunk.spans.get(s_idx) {
                        if span.start > cursor {
                            break;
                        }
                        pieces.push((c_idx, s_idx));
                        cursor = span.end.min(req.end);
                        progressed = true;
                        if cursor >= req.end {
                            break;
                        }
                        s_idx += 1;
                    }
                    if cursor >= req.end || !progressed {
                        break;
                    }
                    c_idx += 1;
                }
                if cursor >= req.end && !pieces.is_empty() {
                    for &(chunk_idx, _) in &pieces {
                        if !needed_ids.contains(&chunk_idx) {
                            needed_ids.push(chunk_idx);
                            needed_futs
                                .push((chunk_idx, st.chunks[chunk_idx].fut.clone()));
                        }
                        max_hit = Some(max_hit.map_or(chunk_idx, |m| m.max(chunk_idx)));
                    }
                    if pieces.len() == 1 {
                        let (chunk_idx, span_idx) = pieces[0];
                        assignments.push(RangeHit::Single(chunk_idx, span_idx));
                    } else {
                        assignments.push(RangeHit::Multi(pieces));
                    }
                } else {
                    assignments.push(RangeHit::Miss);
                    misses.push((i, req.clone()));
                }
            }
            (assignments, needed_futs, misses, max_hit)
        };

        if let Some(max_hit) = max_chunk_hit {
            self.ensure_window(max_hit.saturating_add(1));
        }

        let mut loaded: HashMap<usize, Arc<Vec<(Range<u64>, Bytes)>>> =
            HashMap::with_capacity(needed_futs.len());
        if !needed_futs.is_empty() {
            let futs: Vec<_> = needed_futs
                .into_iter()
                .map(|(idx, fut)| async move {
                    let data = fut
                        .await
                        .map_err(|e| DataFusionError::from(ParquetError::General(e)))?;
                    Ok::<_, DataFusionError>((idx, data))
                })
                .collect();
            for (idx, data) in futures::future::try_join_all(futs).await? {
                loaded.insert(idx, data);
            }
        }

        let mut miss_results: HashMap<usize, Bytes> =
            HashMap::with_capacity(misses.len());
        if !misses.is_empty() {
            // Coalesce lazy Phase-2 misses. For split scans (`strict_miss_coalesce`),
            // merge only strictly adjacent ranges (`gap = 0`) so one slice's miss
            // cannot bridge across a sibling slice's pages and cause duplicate reads.
            let cfg = prefetch_settings();
            let miss_gap = if self.strict_miss_coalesce {
                0
            } else {
                cfg.gap_bytes
            };
            let mut sorted_misses: Vec<Range<u64>> =
                misses.iter().map(|(_, r)| r.clone()).collect();
            sorted_misses.sort_unstable_by_key(|r| (r.start, r.end));
            sorted_misses.dedup();
            let mut spans: Vec<Range<u64>> = Vec::new();
            for r in sorted_misses {
                if let Some(last) = spans.last_mut() {
                    let merged_end = last.end.max(r.end);
                    if r.start <= last.end.saturating_add(miss_gap)
                        && merged_end.saturating_sub(last.start) <= cfg.chunk_bytes
                    {
                        last.end = merged_end;
                        continue;
                    }
                }
                spans.push(r);
            }
            let store = Arc::clone(&self.store);
            let location = self.location.clone();
            let fetched_spans: Vec<(Range<u64>, Bytes)> = stream::iter(spans)
                .map(|span| {
                    let store = Arc::clone(&store);
                    let location = location.clone();
                    async move {
                        let bytes = store
                            .get_range(&location, span.clone())
                            .await
                            .map_err(|err| {
                                DataFusionError::from(ParquetError::External(Box::new(
                                    err,
                                )))
                            })?;
                        Ok::<_, DataFusionError>((span, bytes))
                    }
                })
                .buffered(10)
                .try_collect()
                .await?;
            for (idx, req) in misses {
                let seg_pos = fetched_spans.partition_point(|(s, _)| s.end <= req.start);
                let (seg, buf) = &fetched_spans[seg_pos];
                let rel_start = (req.start - seg.start) as usize;
                let rel_end = (req.end - seg.start) as usize;
                miss_results.insert(idx, buf.slice(rel_start..rel_end));
            }
        }

        let mut out = Vec::with_capacity(ranges.len());
        for (i, (req, assignment)) in ranges.iter().zip(assignments).enumerate() {
            match assignment {
                RangeHit::Single(chunk_idx, span_idx) => {
                    let (seg, buf) = &loaded[&chunk_idx][span_idx];
                    let rel_start = (req.start - seg.start) as usize;
                    let rel_end = (req.end - seg.start) as usize;
                    out.push(buf.slice(rel_start..rel_end));
                }
                RangeHit::Multi(pieces) => {
                    let mut joined =
                        BytesMut::with_capacity((req.end - req.start) as usize);
                    let mut cursor = req.start;
                    for (chunk_idx, span_idx) in pieces {
                        let (seg, buf) = &loaded[&chunk_idx][span_idx];
                        let piece_end = seg.end.min(req.end);
                        let rel_start = (cursor - seg.start) as usize;
                        let rel_end = (piece_end - seg.start) as usize;
                        joined.extend_from_slice(&buf[rel_start..rel_end]);
                        cursor = piece_end;
                    }
                    debug_assert_eq!(cursor, req.end);
                    out.push(joined.freeze());
                }
                RangeHit::Miss => {
                    out.push(miss_results.remove(&i).unwrap());
                }
            }
        }
        Ok(out)
    }
}

impl Drop for WorkUnitPrefetcher {
    fn drop(&mut self) {
        for handle in self.state.get_mut().abort_handles.drain(..) {
            handle.abort();
        }
    }
}

pub(super) struct PrefetchingAsyncFileReader {
    pub(super) inner: Box<dyn AsyncFileReader>,
    pub(super) prefetcher: Arc<WorkUnitPrefetcher>,
    pub(super) file_metrics: ParquetFileMetrics,
}

impl AsyncFileReader for PrefetchingAsyncFileReader {
    fn get_bytes(
        &mut self,
        range: Range<u64>,
    ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
        async move {
            let mut res = self.get_byte_ranges(vec![range]).await?;
            Ok(res.pop().unwrap_or_default())
        }
        .boxed()
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
        async move {
            let total: u64 = ranges.iter().map(|r| r.end - r.start).sum();
            self.file_metrics.bytes_scanned.add(total as usize);
            self.prefetcher
                .get_byte_ranges(ranges)
                .await
                .map_err(|e| ParquetError::External(Box::new(e)))
        }
        .boxed()
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a parquet::arrow::arrow_reader::ArrowReaderOptions>,
    ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
        self.inner.get_metadata(options)
    }
}

impl Drop for DirectRangeFetcher {
    fn drop(&mut self) {
        self.file_metrics
            .scan_efficiency_ratio
            .add_part(self.file_metrics.bytes_scanned.value());
        self.file_metrics
            .scan_efficiency_ratio
            .set_total(self.file_size as usize);
    }
}

#[derive(Clone)]
struct PredicateCacheMetrics {
    arrow_reader_metrics: ArrowReaderMetrics,
    predicate_cache_inner_records: Gauge,
    predicate_cache_records: Gauge,
}

impl PredicateCacheMetrics {
    fn copy_to_gauges(&self) {
        if let Some(v) = self.arrow_reader_metrics.records_read_from_inner() {
            self.predicate_cache_inner_records.set(v);
        }
        if let Some(v) = self.arrow_reader_metrics.records_read_from_cache() {
            self.predicate_cache_records.set(v);
        }
    }
}

#[derive(Clone)]
enum Phase2Transport {
    Direct(Arc<DirectRangeFetcher>),
    Handback(mpsc::UnboundedSender<HandbackRequest>),
}

impl Phase2Transport {
    async fn get_byte_ranges(&self, ranges: Vec<Range<u64>>) -> Result<Vec<Bytes>> {
        match self {
            Self::Direct(fetcher) => fetcher.get_byte_ranges(ranges).await,
            Self::Handback(tx) => {
                let (reply_tx, reply_rx) = oneshot::channel();
                tx.send((ranges, reply_tx)).map_err(|_| {
                    internal_datafusion_err!(
                        "Parquet file I/O lane closed before serving Phase-2 range read"
                    )
                })?;
                reply_rx.await.map_err(|_| {
                    internal_datafusion_err!(
                        "Parquet file I/O lane dropped Phase-2 range response"
                    )
                })?
            }
        }
    }
}

struct SplitSliceMeta {
    rg_index: usize,
    row_range: Range<usize>,
    selected_rows: usize,
    is_last_slice: bool,
    credit_entry_bytes: Option<u64>,
    phase2_lease: Phase2BudgetLease,
    decoded_lease: SplitDecodedLease,
    tracker: Phase2SliceTracker,
    broker: Arc<AsyncRangeBroker>,
    split_context: Arc<SplitContext>,
}

enum InFlight {
    Filtered {
        decoder: ParquetPushDecoder,
        entry: RgPlanEntry,
        ranges: Vec<Range<u64>>,
        bytes: Vec<Bytes>,
        split_meta: Option<Box<SplitSliceMeta>>,
        rg_handle: Option<RgProbeHandle>,
    },
    FullyMatched {
        decoder: ParquetPushDecoder,
        entry: RgPlanEntry,
        ranges: Vec<Range<u64>>,
        bytes: Vec<Bytes>,
        fetched_bytes: usize,
        split_meta: Option<Box<SplitSliceMeta>>,
        use_bulk_projection: bool,
        rg_handle: Option<RgProbeHandle>,
    },
}

/// Sentinel file continuation emitted alongside a worker-bound
/// [`FilteredRowGroupPlanner`] when the file has no more row groups to open.
#[derive(Debug)]
struct EmptyDonePlanner;

impl MorselPlanner for EmptyDonePlanner {
    fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
        Ok(None)
    }
}

/// Returns `true` when every non-predicate projected leaf in `rg_index` is a
/// flat fixed-width column whose combined row width is narrow (`<= 32` bytes),
/// there is no variable-length predicate leaf in a multi-predicate chain, and
/// the payload is not dominated by wide non-predicate column bytes.
///
/// Used by Case-A remote splitting to execute large partially-matched row
/// groups in 1-phase `BulkDecode` mode with coalesced RG-level GETs instead of
/// two-phase `RowFilter` fetches.
fn is_narrow_fixed_width_phase2_payload(
    metadata: &ParquetMetaData,
    rg_index: usize,
    proj_mask: &parquet::arrow::ProjectionMask,
    row_filter_context: &RowFilterContext,
) -> bool {
    let schema_descr = metadata.file_metadata().schema_descr();
    let rg_meta = metadata.row_group(rg_index);
    let num_preds = row_filter_context.num_predicates();
    let mut pred_leaves = 0usize;
    let mut non_pred_leaves = 0usize;
    let mut non_pred_fixed_bytes = 0usize;
    let mut pred_compressed_bytes = 0u64;
    let mut non_pred_compressed_bytes = 0u64;
    let mut pred_uncompressed_bytes = 0u64;
    let mut non_pred_uncompressed_bytes = 0u64;

    for leaf_idx in 0..schema_descr.num_columns() {
        let is_pred = row_filter_context.reads_leaf(leaf_idx);
        let is_proj = proj_mask.leaf_included(leaf_idx);
        if !is_pred && !is_proj {
            continue;
        }
        let col_desc = schema_descr.column(leaf_idx);
        let col_meta = rg_meta.column(leaf_idx);
        let comp = col_meta.compressed_size().max(0) as u64;
        let uncomp = col_meta.uncompressed_size().max(0) as u64;
        if is_pred {
            if num_preds >= 2 && col_desc.physical_type() == PhysicalType::BYTE_ARRAY {
                return false;
            }
            pred_leaves += 1;
            pred_compressed_bytes = pred_compressed_bytes.saturating_add(comp);
            pred_uncompressed_bytes = pred_uncompressed_bytes.saturating_add(uncomp);
        } else {
            let Some(LeafByteWidth::Fixed(width)) = classify_flat_leaf(&col_desc) else {
                return false;
            };
            non_pred_leaves += 1;
            non_pred_fixed_bytes = non_pred_fixed_bytes.saturating_add(width);
            non_pred_compressed_bytes = non_pred_compressed_bytes.saturating_add(comp);
            non_pred_uncompressed_bytes =
                non_pred_uncompressed_bytes.saturating_add(uncomp);
        }
    }

    if pred_leaves == 0 || non_pred_leaves == 0 {
        return false;
    }
    if non_pred_fixed_bytes > DEFAULT_NARROW_BULK_SPLIT_MAX_PAYLOAD_BYTES {
        return false;
    }
    let wide_column_count = non_pred_leaves >= WIDE_NON_PRED_LEAF_THRESHOLD
        && non_pred_leaves >= pred_leaves.saturating_mul(2);
    let dominant_payload_bytes = non_pred_leaves >= WIDE_BYTE_RATIO_MIN_NON_PRED_LEAVES
        && (non_pred_compressed_bytes
            >= pred_compressed_bytes.saturating_mul(WIDE_NON_PRED_BYTE_MULTIPLIER)
            || non_pred_uncompressed_bytes
                >= pred_uncompressed_bytes.saturating_mul(WIDE_NON_PRED_BYTE_MULTIPLIER));
    !(wide_column_count || dominant_payload_bytes)
}

impl FilteredBufferedReaders {
    fn can_row_filter_skip_columns(&self) -> bool {
        if self
            .adaptive_context
            .as_ref()
            .is_some_and(|ctx| ctx.has_dynamic_join_filter())
        {
            return true;
        }
        if self.row_filter_context.num_predicates() >= 2 {
            return true;
        }
        let proj_mask = self.projection.projection_mask();
        let num_leaves = self.reader_metadata.parquet_schema().num_columns();
        (0..num_leaves).any(|leaf_idx| {
            proj_mask.leaf_included(leaf_idx)
                && !self.row_filter_context.reads_leaf(leaf_idx)
        })
    }

    fn is_wide_non_pred_payload(&self, rg_index: usize) -> bool {
        let proj_mask = self.projection.projection_mask();
        let rg_meta = self.reader_metadata.metadata().row_group(rg_index);
        let num_leaves = self.reader_metadata.parquet_schema().num_columns();
        let mut pred_leaves = 0usize;
        let mut non_pred_leaves = 0usize;
        let mut pred_compressed_bytes = 0u64;
        let mut non_pred_compressed_bytes = 0u64;
        let mut pred_uncompressed_bytes = 0u64;
        let mut non_pred_uncompressed_bytes = 0u64;
        for leaf_idx in 0..num_leaves {
            let is_pred = self.row_filter_context.reads_leaf(leaf_idx);
            let is_proj = proj_mask.leaf_included(leaf_idx);
            if !is_pred && !is_proj {
                continue;
            }
            let col_meta = rg_meta.column(leaf_idx);
            let comp = col_meta.compressed_size().max(0) as u64;
            let uncomp = col_meta.uncompressed_size().max(0) as u64;
            if is_pred {
                pred_leaves += 1;
                pred_compressed_bytes = pred_compressed_bytes.saturating_add(comp);
                pred_uncompressed_bytes = pred_uncompressed_bytes.saturating_add(uncomp);
            } else {
                non_pred_leaves += 1;
                non_pred_compressed_bytes =
                    non_pred_compressed_bytes.saturating_add(comp);
                non_pred_uncompressed_bytes =
                    non_pred_uncompressed_bytes.saturating_add(uncomp);
            }
        }
        if pred_leaves == 0 || non_pred_leaves == 0 {
            return false;
        }
        let wide_column_count = non_pred_leaves >= WIDE_NON_PRED_LEAF_THRESHOLD
            && non_pred_leaves >= pred_leaves.saturating_mul(2);
        let dominant_payload_bytes = non_pred_leaves
            >= WIDE_BYTE_RATIO_MIN_NON_PRED_LEAVES
            && (non_pred_compressed_bytes
                >= pred_compressed_bytes.saturating_mul(WIDE_NON_PRED_BYTE_MULTIPLIER)
                || non_pred_uncompressed_bytes
                    >= pred_uncompressed_bytes
                        .saturating_mul(WIDE_NON_PRED_BYTE_MULTIPLIER));
        wide_column_count || dominant_payload_bytes
    }

    fn has_varlen_filtered_or_payload_col(&self) -> bool {
        let proj_mask = self.projection.projection_mask();
        let schema_descr = self.reader_metadata.parquet_schema();
        let num_preds = self.row_filter_context.num_predicates();
        (0..schema_descr.num_columns()).any(|leaf_idx| {
            let is_varlen =
                schema_descr.column(leaf_idx).physical_type() == PhysicalType::BYTE_ARRAY;
            if !is_varlen {
                return false;
            }
            let is_pred = self.row_filter_context.reads_leaf(leaf_idx);
            let is_proj = proj_mask.leaf_included(leaf_idx);
            (is_proj && !is_pred) || (num_preds >= 2 && is_pred)
        })
    }

    fn build_rg_decoder(
        &self,
        selection: RowGroupSelection,
        projection: &DecoderProjection,
        install_filter: bool,
        rg_handle: &mut Option<RgProbeHandle>,
        split_slice_rows: Option<usize>,
    ) -> Result<ParquetPushDecoder> {
        let rg_rows = usize::try_from(
            self.reader_metadata
                .metadata()
                .row_group(selection.rg_index)
                .num_rows(),
        )
        .unwrap_or(0);
        let mut builder = apply_row_group_selections(
            ParquetPushDecoderBuilder::new_with_metadata(self.reader_metadata.clone())
                .with_projection(projection.projection_mask().clone())
                .with_batch_size(self.batch_size)
                .with_metrics(self.arrow_reader_metrics.clone()),
            &[selection],
            self.reader_metadata.metadata(),
        );
        let use_varlen_selectors = install_filter
            && self
                .adaptive_context
                .as_deref()
                .is_some_and(AdaptiveRowFilterContext::is_observed_high_pruning)
            && self.has_varlen_filtered_or_payload_col();
        if self.force_filter_selections || use_varlen_selectors {
            // Only switch to `Selectors` after a static scan has actually
            // observed high pruning (<= 25% surviving rows) and decodes a
            // variable-length column under a `RowSelection`, so dynamic-join
            // Bloom, TopN, skip-bulk-probe, fixed-width, and high-selectivity
            // scans all remain on `Auto`.
            builder = builder.with_row_selection_policy(RowSelectionPolicy::Selectors);
        } else if let Some(slice_rows) = split_slice_rows
            && slice_rows > 0
            && rg_rows > slice_rows
        {
            // `parquet`'s `Auto` policy checks `rg_rows < run_count * threshold`
            // (default threshold = 32). A split slice wraps its rows in outer
            // `skip(lo)` + `skip(rg_rows - hi)`, inflating `rg_rows` by
            // `rg_rows / slice_rows` relative to the slice's runs; scale
            // `threshold` by that ratio so dense predicates still choose fast
            // vectorized `Mask` execution instead of per-run `Selectors`.
            let scale = rg_rows.div_ceil(slice_rows);
            builder = builder.with_row_selection_policy(RowSelectionPolicy::Auto {
                threshold: 32usize.saturating_mul(scale),
            });
        }
        if install_filter {
            let row_filter = if let (Some(adaptive), Some(rf_plan)) =
                (&self.adaptive_context, &self.file_rf_plan)
            {
                if let Some(handle) = rg_handle.as_mut() {
                    let (order, order_key) = adaptive.row_filter_order(rf_plan);
                    handle.set_rf_order_key(order_key);
                    self.row_filter_context.build_row_filter_with_order(&order)
                } else {
                    // Untracked callers (e.g. split RG slices) must read the
                    // current incumbent order without consuming bandit trials.
                    let order = adaptive.peek_row_filter_order(rf_plan);
                    self.row_filter_context.build_row_filter_with_order(&order)
                }
            } else {
                self.row_filter_context.build_row_filter()
            };
            builder = builder.with_row_filter(row_filter);
            if let Some(cap) = self.max_predicate_cache_size {
                builder = builder.with_max_predicate_cache_size(cap);
            }
        }
        Ok(builder.build()?)
    }

    fn cache_metrics(&self) -> PredicateCacheMetrics {
        PredicateCacheMetrics {
            arrow_reader_metrics: self.arrow_reader_metrics.clone(),
            predicate_cache_inner_records: self.predicate_cache_inner_records.clone(),
            predicate_cache_records: self.predicate_cache_records.clone(),
        }
    }

    fn has_more_work(&self) -> bool {
        self.handback_rx.is_some()
            || self.active_split.is_some()
            || !self.pending.is_empty()
    }

    fn publish_morsel(self: Box<Self>, morsel: Box<dyn Morsel>) -> MorselPlan {
        let mut plan = MorselPlan::new().with_morsels(vec![morsel]);
        if self.has_more_work() {
            plan = plan.with_planners(vec![Box::new(BufferedReaders::Filtered(self))]);
        }
        plan
    }

    /// Before any slice of the active split row group has been published, fall
    /// back cleanly to the unsplit reader instead of failing on memory pressure.
    fn fallback_active_split_to_unsplit(
        &mut self,
        mut restored_handle: Option<RgProbeHandle>,
    ) {
        let Some(split_rg) = self.active_split.take() else {
            return;
        };
        debug_assert_eq!(split_rg.slices_published, 0);
        let original_selection = split_rg.original_selection;
        let entry = split_rg.entry;
        let split_context = split_rg.split_context;
        let mut handle = restored_handle.take().or(split_rg.first_slice_handle);
        if let Some(h) = handle.as_mut() {
            h.input_rows = split_rg.rg_rows;
        }
        let preassigned = Some((
            split_rg.install_filter,
            split_rg.use_bulk_projection,
            handle,
        ));
        // Release frontier_guard and broker before re-queuing unsplit work.
        drop(split_rg.frontier_guard);
        drop(split_rg.broker);
        split_context
            .metrics
            .record_unsplit_rg(UnsplitReason::MemoryPoolCap);
        self.pending.push_front(FilteredRgWork::Unsplit {
            selection: original_selection,
            entry,
            preassigned,
        });
    }

    /// Mark one slice of the active split row group as published and release
    /// `active_split` (including its `FrontierGuard`) once the last slice is
    /// registered in-flight.
    fn finish_published_split_slice(&mut self, is_last_slice: bool, fully_matched: bool) {
        if let Some(rg) = self.active_split.as_mut() {
            if rg.slices_published == 0 {
                rg.split_context.metrics.record_split_rg();
                if fully_matched && self.row_group_pruner.is_none() {
                    self.row_filter_skipped_fully_matched.add_one();
                }
            }
            rg.slices_published += 1;
        }
        if is_last_slice {
            self.active_split = None;
        }
    }

    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let elapsed_compute = self.baseline.elapsed_compute().clone();
        let _timer = elapsed_compute.timer();

        // For custom reader factories, serve any Phase-2 range reads for the
        // previously published row group / slice on this file lane until it
        // finishes or publishes its decode-only reader (dropping its sender).
        if let Some(mut rx) = self.handback_rx.take() {
            return Ok(Some(MorselPlan::new().with_pending_planner(async move {
                while let Some((ranges, reply_tx)) = rx.recv().await {
                    let result = self
                        .reader
                        .get_byte_ranges(ranges)
                        .await
                        .map_err(DataFusionError::from);
                    let _ = reply_tx.send(result);
                }
                Ok(Box::new(BufferedReaders::Filtered(self)) as Box<dyn MorselPlanner>)
            })));
        }

        if let Some(in_flight) = self.in_flight.take() {
            match in_flight {
                InFlight::Filtered {
                    mut decoder,
                    entry,
                    ranges,
                    bytes,
                    split_meta,
                    mut rg_handle,
                } => {
                    let buffered_bytes = bytes.iter().map(Bytes::len).sum();
                    if let Some(handle) = rg_handle.as_mut() {
                        handle.add_bytes_fetched(buffered_bytes as u64);
                    }
                    if let Some(meta) = &split_meta {
                        let ctx = format!(
                            "file={}, row_group={}, rows={}..{}",
                            self.file_name,
                            meta.rg_index,
                            meta.row_range.start,
                            meta.row_range.end
                        );
                        decoder.push_ranges(ranges, bytes).map_err(|e| {
                            DataFusionError::from(e)
                                .context(format!("Pushing Parquet split ranges ({ctx})"))
                        })?;
                        meta.split_context.metrics.record_slice(meta.selected_rows);
                        if let Some(credit) = meta.credit_entry_bytes {
                            self.byte_progress.credit(credit);
                        }
                    } else {
                        decoder.push_ranges(ranges, bytes)?;
                        self.byte_progress.credit(entry.bytes);
                    }
                    let transport = match &self.direct_fetcher {
                        Some(fetcher) => Phase2Transport::Direct(Arc::clone(fetcher)),
                        None => {
                            let (tx, rx) = mpsc::unbounded_channel();
                            self.handback_rx = Some(rx);
                            Phase2Transport::Handback(tx)
                        }
                    };
                    let (row_context, decoded_lease, split_phase2, in_flight_guard) =
                        match split_meta {
                            Some(meta) => {
                                // Track filter planner BEFORE releasing active_split's
                                // FrontierGuard on the last slice so waiters never see
                                // zero active lanes + zero in-flight planners while
                                // this slice's buffers are still live.
                                let guard =
                                    meta.split_context.budget.track_filter_planner();
                                self.finish_published_split_slice(
                                    meta.is_last_slice,
                                    entry.fully_matched,
                                );
                                (
                                    Some((meta.rg_index, meta.row_range)),
                                    Some(meta.decoded_lease),
                                    Some(SplitPhase2State {
                                        broker: meta.broker,
                                        tracker: meta.tracker,
                                        phase2_lease: meta.phase2_lease,
                                        split_context: meta.split_context,
                                    }),
                                    Some(guard),
                                )
                            }
                            None => (None, None, None, None),
                        };
                    let payload_total_bytes: u64 = {
                        let rg =
                            self.reader_metadata.metadata().row_group(entry.rg_index);
                        let proj_mask = self.projection.projection_mask();
                        rg.columns()
                            .iter()
                            .enumerate()
                            .filter(|(leaf_idx, _)| {
                                proj_mask.leaf_included(*leaf_idx)
                                    && !self.row_filter_context.reads_leaf(*leaf_idx)
                            })
                            .map(|(_, col)| col.byte_range().1)
                            .sum()
                    };
                    let rg_planner: Box<dyn MorselPlanner> =
                        Box::new(FilteredRowGroupPlanner {
                            decoder,
                            stage: RgStage::RunFilter,
                            pending_predicates: self.row_filter_context.num_predicates(),
                            buffered_bytes,
                            fetched: None,
                            transport,
                            projection: Arc::clone(&self.projection),
                            file_name: Arc::clone(&self.file_name),
                            rg_index: entry.rg_index,
                            row_context,
                            elapsed_compute: elapsed_compute.clone(),
                            cache_metrics: self.cache_metrics(),
                            decoded_lease,
                            split_phase2,
                            rg_handle,
                            prefetch_controller: self.prefetch_controller.clone(),
                            payload_total_bytes,
                            prefetch_observed: false,
                            row_group_pruner: self.row_group_pruner.clone(),
                            row_groups_pruned_dynamic: self
                                .row_groups_pruned_dynamic
                                .clone(),
                            _in_flight_guard: in_flight_guard,
                        });
                    let file_continuation: Box<dyn MorselPlanner> =
                        if self.has_more_work() {
                            Box::new(BufferedReaders::Filtered(self))
                        } else {
                            Box::new(EmptyDonePlanner)
                        };
                    // Two ready planners signal `[file_continuation, worker_filter_step]`
                    // to the native Parquet driver without touching stock `FileStream`.
                    return Ok(Some(
                        MorselPlan::new()
                            .with_planners(vec![file_continuation, rg_planner]),
                    ));
                }
                InFlight::FullyMatched {
                    mut decoder,
                    entry,
                    ranges,
                    bytes,
                    mut fetched_bytes,
                    split_meta,
                    use_bulk_projection,
                    mut rg_handle,
                } => {
                    fetched_bytes += bytes.iter().map(Bytes::len).sum::<usize>();
                    if let Some(meta) = &split_meta {
                        let ctx = format!(
                            "file={}, row_group={}, rows={}..{}",
                            self.file_name,
                            meta.rg_index,
                            meta.row_range.start,
                            meta.row_range.end
                        );
                        decoder.push_ranges(ranges, bytes).map_err(|e| {
                            DataFusionError::from(e)
                                .context(format!("Pushing Parquet split ranges ({ctx})"))
                        })?;
                    } else {
                        decoder.push_ranges(ranges, bytes)?;
                    }
                    match decoder.try_next_reader()? {
                        DecodeResult::NeedsData(more_ranges) => {
                            return Ok(Some(MorselPlan::new().with_pending_planner(
                                async move {
                                    let bytes = match split_meta {
                                        Some(mut meta) => {
                                            let ctx = format!(
                                                "file={}, row_group={}, rows={}..{}",
                                                self.file_name,
                                                meta.rg_index,
                                                meta.row_range.start,
                                                meta.row_range.end
                                            );
                                            let broker = Arc::clone(&meta.broker);
                                            let reader = &mut self.reader;
                                            let res = resolve_with_reader(
                                                &broker,
                                                &more_ranges,
                                                &mut meta.tracker,
                                                RangeAdmission::Phase1FollowUp,
                                                &ctx,
                                                reader,
                                            )
                                            .await?;
                                            self.in_flight =
                                                Some(InFlight::FullyMatched {
                                                    decoder,
                                                    entry,
                                                    ranges: more_ranges,
                                                    bytes: res,
                                                    fetched_bytes,
                                                    split_meta: Some(meta),
                                                    use_bulk_projection,
                                                    rg_handle,
                                                });
                                            return Ok(
                                                Box::new(BufferedReaders::Filtered(self))
                                                    as Box<dyn MorselPlanner>,
                                            );
                                        }
                                        None => {
                                            self.reader
                                                .get_byte_ranges(more_ranges.clone())
                                                .await?
                                        }
                                    };
                                    self.in_flight = Some(InFlight::FullyMatched {
                                        decoder,
                                        entry,
                                        ranges: more_ranges,
                                        bytes,
                                        fetched_bytes,
                                        split_meta: None,
                                        use_bulk_projection,
                                        rg_handle,
                                    });
                                    Ok(Box::new(BufferedReaders::Filtered(self))
                                        as Box<dyn MorselPlanner>)
                                },
                            )));
                        }
                        DecodeResult::Data(reader) => {
                            let (row_context, decoded_lease, in_flight_guard) =
                                match split_meta {
                                    Some(meta) => {
                                        meta.split_context
                                            .metrics
                                            .record_slice(meta.selected_rows);
                                        if let Some(credit) = meta.credit_entry_bytes {
                                            self.byte_progress.credit(credit);
                                        }
                                        // Register decode reader BEFORE dropping
                                        // active_split's FrontierGuard on last slice.
                                        let guard = meta
                                            .split_context
                                            .budget
                                            .track_decode_reader();
                                        self.finish_published_split_slice(
                                            meta.is_last_slice,
                                            entry.fully_matched,
                                        );
                                        drop(meta.phase2_lease);
                                        (
                                            Some((meta.rg_index, meta.row_range)),
                                            Some(meta.decoded_lease),
                                            Some(guard),
                                        )
                                    }
                                    None => {
                                        self.byte_progress.credit(entry.bytes);
                                        (None, None, None)
                                    }
                                };
                            if let Some(handle) = rg_handle.as_mut() {
                                handle.add_bytes_fetched(fetched_bytes as u64);
                            }
                            let projection = if use_bulk_projection {
                                self.bulk_projection.as_ref().map_or_else(
                                    || Arc::clone(&self.projection),
                                    Arc::clone,
                                )
                            } else {
                                Arc::clone(&self.projection)
                            };
                            let morsel = Box::new(BufferedReader {
                                reader,
                                compressed_bytes: fetched_bytes as u64,
                                projection,
                                file_name: Arc::clone(&self.file_name),
                                row_context,
                                elapsed_compute: elapsed_compute.clone(),
                                cache_metrics: Some(self.cache_metrics()),
                                decoded_lease,
                                in_flight_guard,
                                rg_handle,
                            });
                            return Ok(Some(self.publish_morsel(morsel)));
                        }
                        DecodeResult::Finished => {
                            if let Some(mut handle) = rg_handle.take() {
                                handle.add_bytes_fetched(fetched_bytes as u64);
                                handle.record_zero_output_rows_if_tracked();
                                handle.finish(0);
                            }
                            if let Some(meta) = split_meta {
                                if let Some(credit) = meta.credit_entry_bytes {
                                    self.byte_progress.credit(credit);
                                }
                                if meta.is_last_slice {
                                    self.active_split = None;
                                }
                            } else {
                                self.byte_progress.credit(entry.bytes);
                            }
                        }
                    }
                }
            }
        }

        loop {
            if let Some(mut split_rg) = self.active_split.take() {
                if split_rg.frontier_guard.is_none() {
                    let frontier_bytes = split_rg.plan.frontier_bytes;
                    let pool_frontier_bytes = split_rg.plan.pool_frontier_bytes;
                    let is_first_slice = split_rg.slices_published == 0;
                    let budget = Arc::clone(&split_rg.split_context.budget);
                    self.active_split = Some(split_rg);
                    return Ok(Some(MorselPlan::new().with_pending_planner(
                        async move {
                            match budget
                                .acquire_frontier(frontier_bytes, pool_frontier_bytes)
                                .await
                            {
                                Ok(guard) => {
                                    if let Some(rg) = self.active_split.as_mut() {
                                        rg.frontier_guard = Some(guard);
                                    }
                                }
                                Err(DataFusionError::ResourcesExhausted(_))
                                    if is_first_slice =>
                                {
                                    self.fallback_active_split_to_unsplit(None);
                                }
                                Err(err) => return Err(err),
                            }
                            Ok(Box::new(BufferedReaders::Filtered(self))
                                as Box<dyn MorselPlanner>)
                        },
                    )));
                }
                let Some(slice) = split_rg.plan.slices.pop_front() else {
                    self.byte_progress.credit(split_rg.entry.bytes);
                    continue;
                };
                let is_last = split_rg.plan.slices.is_empty();
                let is_first_slice = split_rg.slices_published == 0;
                let credit_entry_bytes = is_last.then_some(split_rg.entry.bytes);
                let install_filter = split_rg.install_filter;
                let use_bulk_projection = split_rg.use_bulk_projection;
                let mut slice_handle =
                    if let Some(mut handle) = split_rg.first_slice_handle.take() {
                        handle.input_rows = slice.selected_rows as u64;
                        Some(handle)
                    } else if use_bulk_projection {
                        self.adaptive_context.as_ref().map(|adaptive| {
                            RgProbeHandle::bulk_slice(Arc::clone(adaptive))
                        })
                    } else {
                        None
                    };
                let shared_keys = split_rg
                    .plan
                    .shared_ranges_per_slice
                    .get(slice.slice_idx)
                    .cloned()
                    .unwrap_or_default();
                let mut tracker =
                    Phase2SliceTracker::new(Arc::clone(&split_rg.broker), shared_keys);
                let ctx = format!(
                    "file={}, row_group={}, rows={}..{}",
                    self.file_name,
                    split_rg.rg_index,
                    slice.row_range.start,
                    slice.row_range.end
                );
                let decoder_projection = if use_bulk_projection {
                    self.bulk_projection.as_ref().unwrap_or(&self.projection)
                } else {
                    &self.projection
                };
                let mut decoder = self
                    .build_rg_decoder(
                        RowGroupSelection::new(split_rg.rg_index, Some(slice.selection)),
                        decoder_projection,
                        install_filter,
                        &mut slice_handle,
                        Some(slice.selected_rows),
                    )
                    .map_err(|e| {
                        e.context(format!("Building Parquet split decoder ({ctx})"))
                    })?;
                let entry = split_rg.entry.clone();
                let rg_index = split_rg.rg_index;
                let decoded_estimate = slice.decoded_estimate;
                let all_ranges = slice.all_ranges;
                let broker = Arc::clone(&split_rg.broker);
                let split_context = Arc::clone(&split_rg.split_context);
                // Always retain `active_split` (including its `FrontierGuard`)
                // across the last slice's Phase-1 fetch until it is published!
                self.active_split = Some(split_rg);

                match decoder.try_next_reader().map_err(|e| {
                    DataFusionError::from(e)
                        .context(format!("Preparing Parquet split reader ({ctx})"))
                })? {
                    DecodeResult::NeedsData(ranges) => {
                        let phase1_set: HashSet<(u64, u64)> =
                            ranges.iter().map(|r| (r.start, r.end)).collect();
                        let phase2_candidates: Vec<(u64, u64)> = if install_filter {
                            all_ranges
                                .into_iter()
                                .filter(|k| !phase1_set.contains(k))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let prefetch_batch: Vec<(u64, u64)> = if split_context
                            .config
                            .prefetch_rg_ranges
                            && let Some(active_rg) = self.active_split.as_ref()
                            && !(self.has_prefetcher
                                && (install_filter || active_rg.prefetched_combined))
                            && broker.has_uncached(&ranges)
                            && !active_rg.plan.slices.is_empty()
                        {
                            // When `WorkUnitPrefetcher` already prefetched Phase-1
                            // predicate leaves (e.g. a dynamic `BulkDecode` switch on
                            // a non-combined RG), only batch non-predicate payload
                            // ranges into the broker so predicate ranges remain
                            // zero-copy hits in `WorkUnitPrefetcher`.
                            let skip_pred_ranges = self.has_prefetcher && !install_filter;
                            let cur_pred_set: HashSet<(u64, u64)> = if skip_pred_ranges {
                                slice.pred_ranges.iter().copied().collect()
                            } else {
                                HashSet::new()
                            };
                            let headroom = split_context.budget.prefetch_headroom_bytes();
                            let initial_batch: Vec<(u64, u64)> = ranges
                                .iter()
                                .map(|r| (r.start, r.end))
                                .filter(|k| !cur_pred_set.contains(k))
                                .collect();
                            let cur_bytes: usize = initial_batch
                                .iter()
                                .map(|&(s, e)| (e - s) as usize)
                                .sum();
                            if headroom > cur_bytes {
                                let mut batch = initial_batch;
                                let mut seen: HashSet<(u64, u64)> =
                                    batch.iter().copied().collect();
                                let mut total_batch_bytes = cur_bytes;
                                let mut included_future = false;
                                for future_slice in &active_rg.plan.slices {
                                    let future_pred_set: HashSet<(u64, u64)> =
                                        if skip_pred_ranges {
                                            future_slice
                                                .pred_ranges
                                                .iter()
                                                .copied()
                                                .collect()
                                        } else {
                                            HashSet::new()
                                        };
                                    let future_keys = if install_filter {
                                        &future_slice.pred_ranges
                                    } else {
                                        &future_slice.all_ranges
                                    };
                                    let mut slice_new: Vec<(u64, u64)> = Vec::new();
                                    let mut slice_new_bytes = 0usize;
                                    for &(s, e) in future_keys {
                                        let key = (s, e);
                                        if seen.contains(&key)
                                            || future_pred_set.contains(&key)
                                        {
                                            continue;
                                        }
                                        slice_new_bytes = slice_new_bytes
                                            .saturating_add((e - s) as usize);
                                        slice_new.push(key);
                                    }
                                    if total_batch_bytes.saturating_add(slice_new_bytes)
                                        > headroom
                                    {
                                        break;
                                    }
                                    if !slice_new.is_empty() {
                                        included_future = true;
                                        total_batch_bytes += slice_new_bytes;
                                        for key in slice_new {
                                            seen.insert(key);
                                            batch.push(key);
                                        }
                                    }
                                }
                                if included_future { batch } else { Vec::new() }
                            } else {
                                Vec::new()
                            }
                        } else {
                            Vec::new()
                        };
                        return Ok(Some(MorselPlan::new().with_pending_planner(
                            async move {
                                if !prefetch_batch.is_empty() {
                                    broker
                                        .prefetch_ranges(
                                            &prefetch_batch,
                                            &ctx,
                                            &mut self.reader,
                                        )
                                        .await?;
                                }
                                let mut admitted: Option<(
                                    Phase2BudgetLease,
                                    SplitDecodedLease,
                                )> = None;
                                let bytes = match resolve_with_reader(
                                    &broker,
                                    &ranges,
                                    &mut tracker,
                                    RangeAdmission::Phase1 {
                                        phase2_candidates: &phase2_candidates,
                                        decoded_estimate,
                                        out_leases: &mut admitted,
                                    },
                                    &ctx,
                                    &mut self.reader,
                                )
                                .await
                                {
                                    Ok(bytes) => bytes,
                                    Err(DataFusionError::ResourcesExhausted(_))
                                        if is_first_slice =>
                                    {
                                        drop(tracker);
                                        drop(admitted);
                                        self.fallback_active_split_to_unsplit(
                                            slice_handle,
                                        );
                                        return Ok(Box::new(BufferedReaders::Filtered(
                                            self,
                                        ))
                                            as Box<dyn MorselPlanner>);
                                    }
                                    Err(err) => return Err(err),
                                };
                                let (phase2_lease, decoded_lease) = admitted
                                    .expect("Phase1 admission always populates leases");
                                let meta = Box::new(SplitSliceMeta {
                                    rg_index,
                                    row_range: slice.row_range,
                                    selected_rows: slice.selected_rows,
                                    is_last_slice: is_last,
                                    credit_entry_bytes,
                                    phase2_lease,
                                    decoded_lease,
                                    tracker,
                                    broker,
                                    split_context,
                                });
                                self.in_flight = Some(if install_filter {
                                    InFlight::Filtered {
                                        decoder,
                                        entry,
                                        ranges,
                                        bytes,
                                        split_meta: Some(meta),
                                        rg_handle: slice_handle,
                                    }
                                } else {
                                    InFlight::FullyMatched {
                                        decoder,
                                        entry,
                                        ranges,
                                        bytes,
                                        fetched_bytes: 0,
                                        split_meta: Some(meta),
                                        use_bulk_projection,
                                        rg_handle: slice_handle,
                                    }
                                });
                                Ok(Box::new(BufferedReaders::Filtered(self))
                                    as Box<dyn MorselPlanner>)
                            },
                        )));
                    }
                    DecodeResult::Data(reader) => {
                        let decoded_lease = split_context
                            .budget
                            .try_reserve_decoded_sync(decoded_estimate);
                        let slice_projection = if use_bulk_projection {
                            self.bulk_projection
                                .as_ref()
                                .map_or_else(|| Arc::clone(&self.projection), Arc::clone)
                        } else {
                            Arc::clone(&self.projection)
                        };
                        let Some(decoded_lease) = decoded_lease else {
                            let row_range = slice.row_range;
                            let selected_rows = slice.selected_rows;
                            let projection = slice_projection;
                            let file_name = Arc::clone(&self.file_name);
                            let cache_metrics = self.cache_metrics();
                            let elapsed_compute_owned = elapsed_compute.clone();
                            return Ok(Some(MorselPlan::new().with_pending_planner(
                                async move {
                                    let decoded_lease = match split_context
                                        .budget
                                        .reserve_decoded(decoded_estimate)
                                        .await
                                    {
                                        Ok(lease) => lease,
                                        Err(DataFusionError::ResourcesExhausted(_))
                                            if is_first_slice =>
                                        {
                                            drop(tracker);
                                            self.fallback_active_split_to_unsplit(
                                                slice_handle,
                                            );
                                            return Ok(
                                                Box::new(BufferedReaders::Filtered(self))
                                                    as Box<dyn MorselPlanner>,
                                            );
                                        }
                                        Err(err) => return Err(err),
                                    };
                                    split_context.metrics.record_slice(selected_rows);
                                    if let Some(credit) = credit_entry_bytes {
                                        self.byte_progress.credit(credit);
                                    }
                                    let in_flight_guard =
                                        split_context.budget.track_decode_reader();
                                    self.finish_published_split_slice(
                                        is_last,
                                        entry.fully_matched,
                                    );
                                    let morsel = Box::new(BufferedReader {
                                        reader,
                                        compressed_bytes: 0,
                                        projection,
                                        file_name,
                                        row_context: Some((rg_index, row_range)),
                                        elapsed_compute: elapsed_compute_owned,
                                        cache_metrics: Some(cache_metrics),
                                        decoded_lease: Some(decoded_lease),
                                        in_flight_guard: Some(in_flight_guard),
                                        rg_handle: slice_handle,
                                    });
                                    Ok(Box::new(PublishReadyMorsel {
                                        morsel: Some(morsel),
                                        continuation: self.has_more_work().then(|| {
                                            Box::new(BufferedReaders::Filtered(self))
                                                as Box<dyn MorselPlanner>
                                        }),
                                    })
                                        as Box<dyn MorselPlanner>)
                                },
                            )));
                        };
                        split_context.metrics.record_slice(slice.selected_rows);
                        if let Some(credit) = credit_entry_bytes {
                            self.byte_progress.credit(credit);
                        }
                        let in_flight_guard = split_context.budget.track_decode_reader();
                        self.finish_published_split_slice(is_last, entry.fully_matched);
                        let morsel = Box::new(BufferedReader {
                            reader,
                            compressed_bytes: 0,
                            projection: slice_projection,
                            file_name: Arc::clone(&self.file_name),
                            row_context: Some((rg_index, slice.row_range)),
                            elapsed_compute: elapsed_compute.clone(),
                            cache_metrics: Some(self.cache_metrics()),
                            decoded_lease: Some(decoded_lease),
                            in_flight_guard: Some(in_flight_guard),
                            rg_handle: slice_handle,
                        });
                        return Ok(Some(self.publish_morsel(morsel)));
                    }
                    DecodeResult::Finished => {
                        if let Some(credit) = credit_entry_bytes {
                            self.byte_progress.credit(credit);
                        }
                        if is_last {
                            self.active_split = None;
                        }
                        continue;
                    }
                }
            }

            let Some(next) = self.pending.pop_front() else {
                return Ok(None);
            };
            let (rg_index, entry_bytes) = match &next {
                FilteredRgWork::Unsplit { entry, .. } => (entry.rg_index, entry.bytes),
                FilteredRgWork::Split {
                    rg_index, entry, ..
                } => (*rg_index, entry.bytes),
            };
            if let Some(pruner) = &self.row_group_pruner
                && pruner.lock().should_prune(&[rg_index])
            {
                self.row_groups_pruned_dynamic.add(1);
                self.byte_progress.credit(entry_bytes);
                continue;
            }
            match next {
                FilteredRgWork::Split {
                    rg_index,
                    original_selection,
                    entry,
                    plan,
                    force_bulk_decode,
                    prefetched_combined,
                } => {
                    let rg_rows = self
                        .reader_metadata
                        .metadata()
                        .row_group(rg_index)
                        .num_rows()
                        .max(0) as u64;
                    let (install_filter, use_bulk_projection, first_slice_handle) =
                        if entry.fully_matched && self.row_group_pruner.is_none() {
                            (false, false, None)
                        } else if force_bulk_decode {
                            let handle = self
                                .adaptive_context
                                .as_ref()
                                .expect("force_bulk_decode requires adaptive_context")
                                .assign_bulk_split_rg(rg_rows);
                            (false, true, Some(handle))
                        } else if let Some(adaptive) = &self.adaptive_context {
                            let can_skip = self.can_row_filter_skip_columns();
                            let skip_bulk_probe_rg =
                                self.is_wide_non_pred_payload(rg_index);
                            let handle = adaptive.assign_rg(
                                can_skip,
                                skip_bulk_probe_rg,
                                self.file_surviving_rgs,
                                rg_rows,
                            );
                            match handle.mode() {
                                RgFilterMode::RowFilter => (true, false, Some(handle)),
                                RgFilterMode::BulkDecode => (false, true, Some(handle)),
                            }
                        } else {
                            (true, false, None)
                        };
                    let split_context = Arc::clone(
                        self.split_context
                            .as_ref()
                            .expect("split work requires split_context"),
                    );
                    let frontier_guard = split_context.budget.try_acquire_frontier(
                        plan.frontier_bytes,
                        plan.pool_frontier_bytes,
                    );
                    let broker = Arc::new(AsyncRangeBroker::new_with_boundaries(
                        plan.shared_consumer_counts.clone(),
                        plan.chunk_boundaries.clone(),
                        Arc::clone(&split_context),
                    ));
                    self.active_split = Some(Box::new(ActiveSplitFilteredRg {
                        rg_index,
                        rg_rows,
                        original_selection,
                        entry,
                        plan,
                        slices_published: 0,
                        install_filter,
                        use_bulk_projection,
                        prefetched_combined,
                        first_slice_handle,
                        frontier_guard,
                        broker,
                        split_context,
                    }));
                }
                FilteredRgWork::Unsplit {
                    selection,
                    entry,
                    preassigned,
                } => {
                    let (install_filter, use_bulk_projection, mut rg_handle) =
                        if let Some(assigned) = preassigned {
                            if entry.fully_matched && self.row_group_pruner.is_none() {
                                self.row_filter_skipped_fully_matched.add_one();
                            }
                            assigned
                        } else if entry.fully_matched && self.row_group_pruner.is_none() {
                            self.row_filter_skipped_fully_matched.add_one();
                            (false, false, None)
                        } else if let Some(adaptive) = &self.adaptive_context {
                            let rg_rows = self
                                .reader_metadata
                                .metadata()
                                .row_group(entry.rg_index)
                                .num_rows()
                                .max(0) as u64;
                            let can_skip = self.can_row_filter_skip_columns();
                            let skip_bulk_probe_rg =
                                self.is_wide_non_pred_payload(entry.rg_index);
                            let handle = adaptive.assign_rg(
                                can_skip,
                                skip_bulk_probe_rg,
                                self.file_surviving_rgs,
                                rg_rows,
                            );
                            match handle.mode() {
                                RgFilterMode::RowFilter => (true, false, Some(handle)),
                                RgFilterMode::BulkDecode => (false, true, Some(handle)),
                            }
                        } else {
                            (true, false, None)
                        };
                    let decoder_projection = if use_bulk_projection {
                        self.bulk_projection.as_ref().unwrap_or(&self.projection)
                    } else {
                        &self.projection
                    };
                    let mut decoder = self.build_rg_decoder(
                        selection,
                        decoder_projection,
                        install_filter,
                        &mut rg_handle,
                        None,
                    )?;
                    match decoder.try_next_reader()? {
                        DecodeResult::NeedsData(ranges) => {
                            return Ok(Some(MorselPlan::new().with_pending_planner(
                                async move {
                                    let bytes = self
                                        .reader
                                        .get_byte_ranges(ranges.clone())
                                        .await?;
                                    self.in_flight = Some(if install_filter {
                                        InFlight::Filtered {
                                            decoder,
                                            entry,
                                            ranges,
                                            bytes,
                                            split_meta: None,
                                            rg_handle,
                                        }
                                    } else {
                                        InFlight::FullyMatched {
                                            decoder,
                                            entry,
                                            ranges,
                                            bytes,
                                            fetched_bytes: 0,
                                            split_meta: None,
                                            use_bulk_projection,
                                            rg_handle,
                                        }
                                    });
                                    Ok(Box::new(BufferedReaders::Filtered(self))
                                        as Box<dyn MorselPlanner>)
                                },
                            )));
                        }
                        DecodeResult::Data(reader) => {
                            self.byte_progress.credit(entry.bytes);
                            let projection = if use_bulk_projection {
                                self.bulk_projection.as_ref().map_or_else(
                                    || Arc::clone(&self.projection),
                                    Arc::clone,
                                )
                            } else {
                                Arc::clone(&self.projection)
                            };
                            let morsel = Box::new(BufferedReader {
                                reader,
                                compressed_bytes: 0,
                                projection,
                                file_name: Arc::clone(&self.file_name),
                                row_context: None,
                                elapsed_compute: elapsed_compute.clone(),
                                cache_metrics: Some(self.cache_metrics()),
                                decoded_lease: None,
                                in_flight_guard: None,
                                rg_handle,
                            });
                            return Ok(Some(self.publish_morsel(morsel)));
                        }
                        DecodeResult::Finished => {
                            if let Some(mut handle) = rg_handle {
                                handle.record_zero_output_rows_if_tracked();
                                handle.finish(0);
                            }
                            self.byte_progress.credit(entry.bytes);
                        }
                    }
                }
            }
        }
    }
}

/// Helper to run `AsyncRangeBroker::resolve_ranges` against an exclusively
/// owned `Box<dyn AsyncFileReader>` on the file I/O lane.
async fn resolve_with_reader(
    broker: &Arc<AsyncRangeBroker>,
    requested: &[Range<u64>],
    tracker: &mut Phase2SliceTracker,
    admission: RangeAdmission<'_>,
    err_ctx: &str,
    reader: &mut Box<dyn AsyncFileReader>,
) -> Result<Vec<Bytes>> {
    // Since `AsyncFileReader::get_byte_ranges` takes `&mut self` (called at
    // most once inside `resolve_ranges` when there are misses, and possibly
    // once on takeover), wrap in a RefCell-free tokio::sync::Mutex that is
    // uncontended on this single lane.
    let reader = tokio::sync::Mutex::new(reader);
    broker
        .resolve_ranges(requested, tracker, admission, err_ctx, |ranges| {
            let reader = &reader;
            async move {
                let mut guard = reader.lock().await;
                guard
                    .get_byte_ranges(ranges)
                    .await
                    .map_err(DataFusionError::from)
            }
        })
        .await
}

enum RgStage {
    /// Ready to run `RowFilter` CPU evaluation synchronously on a worker.
    RunFilter,
    /// Returned from a Phase-2 `PendingMorselPlanner` on an I/O lane with newly
    /// fetched bytes in `fetched`.
    AfterIo,
}

struct SplitPhase2State {
    broker: Arc<AsyncRangeBroker>,
    tracker: Phase2SliceTracker,
    phase2_lease: Phase2BudgetLease,
    split_context: Arc<SplitContext>,
}

/// Per-row-group (or per-slice) state machine separating worker `RowFilter`
/// CPU work from I/O-lane Phase-2 range fetches.
///
/// Field drop order is load-bearing: `decoder`, `fetched`, `decoded_lease`, and
/// `split_phase2` (all holding buffer/pool reservations) MUST drop before
/// `_in_flight_guard` signals waiters.
struct FilteredRowGroupPlanner {
    decoder: ParquetPushDecoder,
    stage: RgStage,
    pending_predicates: usize,
    buffered_bytes: usize,
    fetched: Option<(Vec<Range<u64>>, Vec<Bytes>)>,
    transport: Phase2Transport,
    projection: Arc<DecoderProjection>,
    file_name: Arc<str>,
    rg_index: usize,
    row_context: Option<(usize, Range<usize>)>,
    elapsed_compute: Time,
    cache_metrics: PredicateCacheMetrics,
    decoded_lease: Option<SplitDecodedLease>,
    split_phase2: Option<SplitPhase2State>,
    rg_handle: Option<RgProbeHandle>,
    prefetch_controller: Option<Arc<PrefetchModeController>>,
    payload_total_bytes: u64,
    prefetch_observed: bool,
    row_group_pruner: Option<Arc<Mutex<RowGroupPruner>>>,
    row_groups_pruned_dynamic: Count,
    _in_flight_guard: Option<InFlightReaderGuard>,
}

impl fmt::Debug for FilteredRowGroupPlanner {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FilteredRowGroupPlanner")
            .finish_non_exhaustive()
    }
}

impl FilteredRowGroupPlanner {
    fn err_context_str(&self) -> String {
        match &self.row_context {
            Some((rg, rows)) => format!(
                "Decoding Parquet split morsel from {} (row_group={rg}, rows={}..{})",
                self.file_name, rows.start, rows.end
            ),
            None => format!("Decoding Parquet morsel from {}", self.file_name),
        }
    }

    fn context_err(&self, err: DataFusionError) -> DataFusionError {
        err.context(self.err_context_str())
    }

    fn into_decode_morsel(self, reader: ParquetRecordBatchReader) -> Box<dyn Morsel> {
        let Self {
            decoder,
            buffered_bytes,
            fetched,
            projection,
            file_name,
            row_context,
            elapsed_compute,
            cache_metrics,
            decoded_lease,
            split_phase2,
            rg_handle,
            _in_flight_guard: filter_guard,
            ..
        } = self;
        let in_flight_guard = split_phase2
            .as_ref()
            .map(|s| s.split_context.budget.track_decode_reader());
        // Release decoder, fetched buffers, and any unused Phase-2 headroom
        // BEFORE dropping the filter-planner guard.
        drop(decoder);
        drop(fetched);
        drop(split_phase2);
        drop(filter_guard);
        Box::new(BufferedReader {
            reader,
            compressed_bytes: buffered_bytes as u64,
            projection,
            file_name,
            row_context,
            elapsed_compute,
            cache_metrics: Some(cache_metrics),
            decoded_lease,
            in_flight_guard,
            rg_handle,
        })
    }

    fn schedule_fetch(mut self: Box<Self>, ranges: Vec<Range<u64>>) -> MorselPlan {
        self.stage = RgStage::AfterIo;
        let transport = self.transport.clone();
        let err_ctx = self.err_context_str();
        MorselPlan::new().with_pending_planner(async move {
            let bytes = if let Some(split_phase2) = self.split_phase2.as_mut() {
                let broker = Arc::clone(&split_phase2.broker);
                broker
                    .resolve_ranges(
                        &ranges,
                        &mut split_phase2.tracker,
                        RangeAdmission::Phase2 {
                            phase2_lease: Some(&mut split_phase2.phase2_lease),
                        },
                        &err_ctx,
                        |fetch_ranges| {
                            let transport = transport.clone();
                            async move { transport.get_byte_ranges(fetch_ranges).await }
                        },
                    )
                    .await?
            } else {
                transport.get_byte_ranges(ranges.clone()).await?
            };
            self.fetched = Some((ranges, bytes));
            Ok(self as Box<dyn MorselPlanner>)
        })
    }
}

impl MorselPlanner for FilteredRowGroupPlanner {
    fn buffered_bytes_estimate(&self) -> usize {
        self.buffered_bytes
    }

    fn plan(mut self: Box<Self>) -> Result<Option<MorselPlan>> {
        let elapsed_compute = self.elapsed_compute.clone();
        let _timer = elapsed_compute.timer();

        match self.stage {
            RgStage::RunFilter => {
                if let Some(pruner) = &self.row_group_pruner
                    && pruner.lock().should_prune(&[self.rg_index])
                {
                    if self.row_context.is_none() {
                        self.row_groups_pruned_dynamic.add(1);
                    }
                    if let Some(mut handle) = self.rg_handle.take() {
                        handle.record_zero_output_rows_if_tracked();
                        handle.finish(0);
                    }
                    return Ok(None);
                }
                let start = self
                    .rg_handle
                    .as_ref()
                    .is_some_and(RgProbeHandle::needs_worker_timing)
                    .then(Instant::now);
                let result = self
                    .decoder
                    .try_next_reader()
                    .map_err(|err| self.context_err(DataFusionError::from(err)))?;
                if let (Some(t0), Some(handle)) = (start, self.rg_handle.as_mut()) {
                    handle.add_cpu_ns(t0.elapsed().as_nanos() as u64);
                }
                self.pending_predicates = self.pending_predicates.saturating_sub(1);
                match result {
                    DecodeResult::Finished => {
                        if !self.prefetch_observed {
                            self.prefetch_observed = true;
                            if let Some(ctrl) = &self.prefetch_controller {
                                ctrl.observe(0, self.payload_total_bytes);
                            }
                        }
                        self.cache_metrics.copy_to_gauges();
                        if let Some(mut handle) = self.rg_handle.take() {
                            handle.record_zero_output_rows_if_tracked();
                            handle.finish(0);
                        }
                        Ok(None)
                    }
                    DecodeResult::Data(reader) => {
                        if !self.prefetch_observed && self.pending_predicates == 0 {
                            self.prefetch_observed = true;
                            if let Some(ctrl) = &self.prefetch_controller {
                                ctrl.observe(0, self.payload_total_bytes);
                            }
                        }
                        let morsel = self.into_decode_morsel(reader);
                        Ok(Some(MorselPlan::new().with_morsels(vec![morsel])))
                    }
                    DecodeResult::NeedsData(ranges) => {
                        if !self.prefetch_observed && self.pending_predicates == 0 {
                            self.prefetch_observed = true;
                            if let Some(ctrl) = &self.prefetch_controller {
                                let p_read: u64 =
                                    ranges.iter().map(|r| r.end - r.start).sum();
                                ctrl.observe(p_read, self.payload_total_bytes);
                            }
                        }
                        Ok(Some(self.schedule_fetch(ranges)))
                    }
                }
            }
            RgStage::AfterIo => {
                if let Some((ranges, bytes)) = self.fetched.take() {
                    let added = bytes.iter().map(Bytes::len).sum::<usize>();
                    self.buffered_bytes += added;
                    if let Some(handle) = self.rg_handle.as_mut() {
                        handle.add_bytes_fetched(added as u64);
                    }
                    self.decoder
                        .push_ranges(ranges, bytes)
                        .map_err(|err| self.context_err(DataFusionError::from(err)))?;
                }
                if self.pending_predicates > 0 {
                    // More RowFilter conjuncts remain: send back to pipeline
                    // workers without decoding on the I/O lane.
                    self.stage = RgStage::RunFilter;
                    return Ok(Some(
                        MorselPlan::new()
                            .with_planners(vec![Box::new(EmptyDonePlanner), self]),
                    ));
                }
                // All predicates have run: build the decode-only reader from
                // the buffered chunks without decoding output rows here.
                let start = self
                    .rg_handle
                    .as_ref()
                    .is_some_and(RgProbeHandle::needs_worker_timing)
                    .then(Instant::now);
                let result = self
                    .decoder
                    .try_next_reader()
                    .map_err(|err| self.context_err(DataFusionError::from(err)))?;
                if let (Some(t0), Some(handle)) = (start, self.rg_handle.as_mut()) {
                    handle.add_cpu_ns(t0.elapsed().as_nanos() as u64);
                }
                match result {
                    DecodeResult::Finished => {
                        self.cache_metrics.copy_to_gauges();
                        if let Some(mut handle) = self.rg_handle.take() {
                            handle.record_zero_output_rows_if_tracked();
                            handle.finish(0);
                        }
                        Ok(None)
                    }
                    DecodeResult::Data(reader) => {
                        let morsel = self.into_decode_morsel(reader);
                        Ok(Some(MorselPlan::new().with_morsels(vec![morsel])))
                    }
                    DecodeResult::NeedsData(more_ranges) => {
                        Ok(Some(self.schedule_fetch(more_ranges)))
                    }
                }
            }
        }
    }
}

/// Decode-ready morsel. Field drop order is load-bearing: `reader` holds
/// `TrackedBytes` leases and MUST drop before `decoded_lease` and
/// `in_flight_guard` so waiters never observe zero in-flight readers while
/// compressed bytes are still counted in `SplitBudget::live_bytes`.
struct BufferedReader {
    reader: ParquetRecordBatchReader,
    decoded_lease: Option<SplitDecodedLease>,
    in_flight_guard: Option<InFlightReaderGuard>,
    rg_handle: Option<RgProbeHandle>,
    compressed_bytes: u64,
    projection: Arc<DecoderProjection>,
    file_name: Arc<str>,
    row_context: Option<(usize, Range<usize>)>,
    elapsed_compute: Time,
    cache_metrics: Option<PredicateCacheMetrics>,
}

/// Iterator wrapper guaranteeing `reader` drops BEFORE `decoded_lease` and
/// `in_flight_guard` (struct fields drop strictly in declaration order).
struct BufferedReaderIter {
    reader: ParquetRecordBatchReader,
    _decoded_lease: Option<SplitDecodedLease>,
    _in_flight_guard: Option<InFlightReaderGuard>,
    projection: Arc<DecoderProjection>,
    file_name: Arc<str>,
    row_context: Option<(usize, Range<usize>)>,
    elapsed_compute: Time,
    cache_metrics: Option<PredicateCacheMetrics>,
}

fn array_has_byte_view(dt: &DataType) -> bool {
    match dt {
        DataType::Utf8View | DataType::BinaryView => true,
        DataType::Dictionary(_, val) => array_has_byte_view(val),
        _ => false,
    }
}

fn detach_byte_view_array(array: &ArrayRef) -> Result<ArrayRef> {
    match array.data_type() {
        DataType::Utf8View => {
            let view = array.as_string_view();
            if view.data_buffers().is_empty() {
                Ok(Arc::clone(array))
            } else {
                Ok(Arc::new(view.gc()))
            }
        }
        DataType::BinaryView => {
            let view = array.as_binary_view();
            if view.data_buffers().is_empty() {
                Ok(Arc::clone(array))
            } else {
                Ok(Arc::new(view.gc()))
            }
        }
        DataType::Dictionary(key_type, val_type) if array_has_byte_view(val_type) => {
            macro_rules! detach_dict {
                ($kt:ty) => {{
                    let dict = array.as_dictionary::<$kt>();
                    let detached_values = detach_byte_view_array(dict.values())?;
                    Ok(Arc::new(dict.with_values(detached_values)) as ArrayRef)
                }};
            }
            match key_type.as_ref() {
                DataType::Int8 => detach_dict!(Int8Type),
                DataType::Int16 => detach_dict!(Int16Type),
                DataType::Int32 => detach_dict!(Int32Type),
                DataType::Int64 => detach_dict!(Int64Type),
                DataType::UInt8 => detach_dict!(UInt8Type),
                DataType::UInt16 => detach_dict!(UInt16Type),
                DataType::UInt32 => detach_dict!(UInt32Type),
                DataType::UInt64 => detach_dict!(UInt64Type),
                _ => Ok(Arc::clone(array)),
            }
        }
        _ => Ok(Arc::clone(array)),
    }
}

/// Detach any `Utf8View`/`BinaryView` data buffers emitted by a split Parquet
/// slice so output [`RecordBatch`]es never retain `TrackedBytes` /
/// [`SplitBufferLease`] references past the lifetime of the slice reader
/// (for example on uncompressed pages or DataPage V2 pages written with
/// `is_compressed=false`).
fn detach_split_view_buffers(batch: RecordBatch) -> Result<RecordBatch> {
    if !batch
        .columns()
        .iter()
        .any(|col| array_has_byte_view(col.data_type()))
    {
        return Ok(batch);
    }
    let schema = batch.schema();
    let detached_cols = batch
        .columns()
        .iter()
        .map(detach_byte_view_array)
        .collect::<Result<Vec<_>>>()?;
    Ok(RecordBatch::try_new(schema, detached_cols)?)
}

impl Iterator for BufferedReaderIter {
    type Item = Result<RecordBatch>;

    fn next(&mut self) -> Option<Self::Item> {
        let _timer = self.elapsed_compute.timer();
        let next = self.reader.next();
        if let Some(metrics) = &self.cache_metrics {
            metrics.copy_to_gauges();
        }
        next.map(|batch| {
            batch
                .map_err(DataFusionError::from)
                .and_then(|batch| self.projection.map(&batch))
                .and_then(|batch| {
                    if self.row_context.is_some() {
                        detach_split_view_buffers(batch)
                    } else {
                        Ok(batch)
                    }
                })
                .map_err(|err| match &self.row_context {
                    Some((rg, rows)) => err.context(format!(
                        "Decoding Parquet split morsel from {} (row_group={rg}, rows={}..{})",
                        self.file_name, rows.start, rows.end
                    )),
                    None => err.context(format!(
                        "Decoding Parquet morsel from {}",
                        self.file_name
                    )),
                })
        })
    }
}

impl fmt::Debug for BufferedReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferedReader").finish_non_exhaustive()
    }
}

impl Morsel for BufferedReader {
    fn buffered_bytes_estimate(&self) -> usize {
        self.compressed_bytes as usize
    }

    fn into_stream(self: Box<Self>) -> stream::BoxStream<'static, Result<RecordBatch>> {
        let Self {
            reader,
            decoded_lease,
            in_flight_guard,
            rg_handle,
            projection,
            file_name,
            row_context,
            elapsed_compute,
            cache_metrics,
            ..
        } = *self;
        if let Some(handle) = rg_handle {
            let is_bulk = handle.is_bulk();
            if !publish_into_stream_handle(handle) && is_bulk {
                return stream::once(async {
                    Err(internal_datafusion_err!(
                        "BulkDecode Parquet morsel consumed without an active capture_rg_handle scope"
                    ))
                })
                .boxed();
            }
        }
        stream::iter(BufferedReaderIter {
            reader,
            _decoded_lease: decoded_lease,
            _in_flight_guard: in_flight_guard,
            projection,
            file_name,
            row_context,
            elapsed_compute,
            cache_metrics,
        })
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use arrow::array::{
        Array, Int32Array, Int64Array, ListArray, StringArray, StructArray,
    };
    use arrow::buffer::{BooleanBuffer, OffsetBuffer};
    use arrow::datatypes::{DataType, Field, Fields, Schema};
    use datafusion_common_runtime::SpawnedTask;
    use datafusion_execution::memory_pool::GreedyMemoryPool;
    use datafusion_physical_expr::projection::ProjectionExprs;
    use futures::future::BoxFuture;
    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ArrowReaderOptions;
    use parquet::file::metadata::{PageIndexPolicy, ParquetMetaDataReader};
    use parquet::file::properties::{EnabledStatistics, WriterProperties};
    use tokio::sync::Barrier;

    fn write_parquet_bytes(batch: &RecordBatch, props: WriterProperties) -> Bytes {
        let mut buf = Vec::new();
        let mut writer =
            ArrowWriter::try_new(&mut buf, batch.schema(), Some(props)).unwrap();
        writer.write(batch).unwrap();
        writer.close().unwrap();
        Bytes::from(buf)
    }

    fn load_metadata(data: &Bytes, load_offset_index: bool) -> ArrowReaderMetadata {
        let mut reader = ParquetMetaDataReader::new();
        if load_offset_index {
            reader = reader
                .with_offset_index_policy(PageIndexPolicy::Optional)
                .with_column_index_policy(PageIndexPolicy::Optional);
        }
        reader.try_parse(data).unwrap();
        let meta = Arc::new(reader.finish().unwrap());
        let opts =
            ArrowReaderOptions::new().with_page_index_policy(if load_offset_index {
                PageIndexPolicy::Optional
            } else {
                PageIndexPolicy::Skip
            });
        ArrowReaderMetadata::try_new(meta, opts).unwrap()
    }

    #[derive(Clone)]
    struct RecordingReader {
        data: Bytes,
        recorded: Arc<Mutex<Vec<Range<u64>>>>,
        fail_on_call: Option<usize>,
        calls: Arc<AtomicUsize>,
    }

    impl RecordingReader {
        fn new(data: Bytes) -> Self {
            Self {
                data,
                recorded: Arc::new(Mutex::new(Vec::new())),
                fail_on_call: None,
                calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn with_fail_on_call(mut self, call_idx: usize) -> Self {
            self.fail_on_call = Some(call_idx);
            self
        }

        fn recorded_ranges(&self) -> Vec<Range<u64>> {
            self.recorded.lock().clone()
        }
    }

    impl AsyncFileReader for RecordingReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            let start = range.start as usize;
            let end = range.end as usize;
            let slice = self.data.slice(start..end);
            Box::pin(async move { Ok(slice) })
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if self.fail_on_call == Some(call) {
                return Box::pin(async move {
                    Err(ParquetError::External(Box::new(std::io::Error::other(
                        "injected storage read failure",
                    ))))
                });
            }
            self.recorded.lock().extend(ranges.iter().cloned());
            let out: Vec<Bytes> = ranges
                .into_iter()
                .map(|r| self.data.slice(r.start as usize..r.end as usize))
                .collect();
            Box::pin(async move { Ok(out) })
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            let meta = load_metadata(&self.data, true).metadata().clone();
            Box::pin(async move { Ok(meta) })
        }
    }

    async fn drive_planner_collect(
        mut planner: Box<dyn MorselPlanner>,
    ) -> Result<(Vec<RecordBatch>, usize)> {
        let mut batches = Vec::new();
        let mut morsel_count = 0usize;
        while let Some(mut step) = planner.plan()? {
            for morsel in step.take_morsels() {
                morsel_count += 1;
                let mut stream = morsel.into_stream();
                while let Some(batch) = stream.next().await {
                    batches.push(batch?);
                }
            }
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            planner = if let Some(io) = pending {
                io.await?
            } else if let Some(next) = ready.pop() {
                next
            } else {
                break;
            };
        }
        Ok((batches, morsel_count))
    }

    fn selected_row_indices(selection: &RowSelection, total_rows: usize) -> Vec<usize> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        for sel in selection.iter() {
            let end = (pos + sel.row_count).min(total_rows);
            if !sel.skip {
                out.extend(pos..end);
            }
            pos = end;
        }
        out
    }

    #[test]
    fn split_selection_disjoint_and_exact_union() {
        // Full RG with short final slice
        let slices = split_selection_into_slices(None, 105, 30);
        assert_eq!(slices.len(), 4);
        assert_eq!(slices[3].row_range, 90..105);
        assert_eq!(slices[3].selected_rows, 15);
        let mut covered = Vec::new();
        for s in &slices {
            let rows = selected_row_indices(&s.selection, 105);
            assert_eq!(rows.len(), s.selected_rows);
            covered.extend(rows);
        }
        assert_eq!(covered, (0..105).collect::<Vec<_>>());

        // Zero-row input
        assert!(split_selection_into_slices(None, 0, 30).is_empty());

        // Sparse selector-backed selection with completely pruned middle slice
        let sparse = RowSelection::from(vec![
            RowSelector::skip(5),
            RowSelector::select(10), // 5..15 (in slice 0: 0..30)
            RowSelector::skip(55),   // 15..70 (slice 1: 30..60 is empty!)
            RowSelector::select(25), // 70..95 (straddles 60..90 and 90..105)
            RowSelector::skip(10),   // 95..105
        ]);
        let slices = split_selection_into_slices(Some(&sparse), 105, 30);
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].row_range, 0..30);
        assert_eq!(slices[1].row_range, 60..90);
        assert_eq!(slices[2].row_range, 90..105);
        let expected = selected_row_indices(&sparse, 105);
        let mut actual = Vec::new();
        for s in &slices {
            assert_eq!(s.selection.iter().map(|r| r.row_count).sum::<usize>(), 105);
            actual.extend(selected_row_indices(&s.selection, 105));
        }
        assert_eq!(actual, expected);

        // Mask-backed selection
        let bits: Vec<bool> = (0..100).map(|i| i % 7 == 0 || i == 99).collect();
        let mask_sel = RowSelection::from(BooleanBuffer::from(bits));
        let slices = split_selection_into_slices(Some(&mask_sel), 100, 25);
        let mut actual = Vec::new();
        for s in &slices {
            assert_eq!(s.selection.iter().map(|r| r.row_count).sum::<usize>(), 100);
            actual.extend(selected_row_indices(&s.selection, 100));
        }
        assert_eq!(actual, selected_row_indices(&mask_sel, 100));

        // Short selection (fewer rows than total_rows -> implicit trailing skip)
        let short = RowSelection::from(vec![RowSelector::select(12)]);
        let slices = split_selection_into_slices(Some(&short), 100, 25);
        assert_eq!(slices.len(), 1);
        assert_eq!(
            selected_row_indices(&slices[0].selection, 100),
            (0..12).collect::<Vec<_>>()
        );
    }

    #[test]
    fn choose_aligned_boundaries_prefers_tight_window_and_widens_for_large_pages() {
        let loc = |offset, size, first_row| PageLocation {
            offset,
            compressed_page_size: size,
            first_row_index: first_row,
        };
        // Wide column has pages every 140 rows (size 1000); narrow column has pages
        // every 275 rows (size 400). Target=128 -> tight window [64, 192] snaps to
        // wide column's 140-row page boundaries.
        let wide: Vec<PageLocation> =
            (0..10).map(|i| loc(i * 1000, 1000, i * 140)).collect();
        let narrow: Vec<PageLocation> =
            (0..6).map(|i| loc(i * 400, 400, i * 275)).collect();
        let ranges = choose_aligned_boundaries(1400, 128, &[&wide, &narrow]);
        assert!(ranges.len() >= 8);
        assert_eq!(ranges[0], 0..140);
        assert_eq!(ranges.last().unwrap().end, 1400);
        for w in ranges.windows(2) {
            assert_eq!(w[0].end, w[1].start);
        }

        // Narrow-only query (275-row pages): tight window [64, 192] has no boundary,
        // so it widens to [64, 384] and snaps cleanly to 275-row page boundaries.
        let narrow_ranges = choose_aligned_boundaries(1400, 128, &[&narrow]);
        assert_eq!(narrow_ranges[0], 0..275);
        assert_eq!(narrow_ranges[1], 275..550);
        assert_eq!(narrow_ranges.last().unwrap().end, 1400);
    }

    #[test]
    fn validate_offset_index_edge_cases() {
        let loc = |offset, compressed_page_size, first_row_index| PageLocation {
            offset,
            compressed_page_size,
            first_row_index,
        };
        let valid = vec![loc(100, 50, 0), loc(150, 60, 10)];
        assert!(validate_offset_index(&valid, 20, 100, 110));
        // Dictionary prefix before first page is valid
        assert!(validate_offset_index(&valid, 20, 80, 130));
        // Empty locations
        assert!(!validate_offset_index(&[], 20, 100, 110));
        // First page does not start at row 0
        assert!(!validate_offset_index(&[loc(100, 50, 1)], 20, 100, 110));
        // Non-monotonic first_row_index
        assert!(!validate_offset_index(
            &[loc(100, 50, 0), loc(150, 50, 0)],
            20,
            100,
            110
        ));
        // Overlapping byte ranges
        assert!(!validate_offset_index(
            &[loc(100, 50, 0), loc(140, 50, 10)],
            20,
            100,
            110
        ));
        // Out of chunk bounds
        assert!(!validate_offset_index(&valid, 20, 100, 100));
        // Zero compressed_page_size
        assert!(!validate_offset_index(&[loc(100, 0, 0)], 20, 100, 110));
    }

    #[test]
    fn coalesce_misses_respects_boundaries_gaps_and_lifetimes() {
        let mut last_consumer = HashMap::new();
        // dict (0..100) retained through slice 5; interior pages (100..200, 200..300)
        // end at slice 0; gap at 300..350; interior (350..450); boundary page (450..550)
        // retained through slice 1.
        last_consumer.insert((0, 100), 5);
        last_consumer.insert((100, 200), 0);
        last_consumer.insert((200, 300), 0);
        last_consumer.insert((350, 450), 0);
        last_consumer.insert((450, 550), 1);

        let misses = vec![0..100, 100..200, 200..300, 350..450, 450..550];
        let groups = coalesce_misses(misses, &last_consumer, 0, 1024);
        let ranges: Vec<Range<u64>> = groups.iter().map(|g| g.range.clone()).collect();
        // dict kept separate from interior; interior 100..200 + 200..300 merged;
        // gap 300..350 NOT fetched; boundary 450..550 kept separate from interior 350..450.
        assert_eq!(ranges, vec![0..100, 100..300, 350..450, 450..550]);

        // Max coalesced size cap splits adjacent interior misses and allows a single oversized page
        let big = vec![0..600, 600..1200, 1200..3000];
        let mut lc = HashMap::new();
        lc.insert((0, 600), 0);
        lc.insert((600, 1200), 0);
        lc.insert((1200, 3000), 0);
        let groups = coalesce_misses(big, &lc, 0, 1000);
        let ranges: Vec<Range<u64>> = groups.iter().map(|g| g.range.clone()).collect();
        assert_eq!(ranges, vec![0..600, 600..1200, 1200..3000]);
    }

    #[test]
    fn plan_row_group_splits_eligibility_and_rejections() {
        let n = 512usize;
        let ids = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let vals = Arc::new(Int32Array::from_iter_values((0..n as i32).map(|x| x * 3)));
        let strings = Arc::new(StringArray::from(vec!["hello"; n]));
        let struct_arr = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("s_id", DataType::Int32, false)),
            vals.clone() as _,
        )]));
        let list_offsets = OffsetBuffer::from_lengths(vec![1usize; n]);
        let list_arr = Arc::new(ListArray::new(
            Arc::new(Field::new("item", DataType::Int32, false)),
            list_offsets,
            vals.clone(),
            None,
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int32, false),
            Field::new("s", DataType::Utf8, false),
            Field::new(
                "st",
                DataType::Struct(Fields::from(vec![Field::new(
                    "s_id",
                    DataType::Int32,
                    false,
                )])),
                false,
            ),
            Field::new(
                "lst",
                DataType::List(Arc::new(Field::new("item", DataType::Int32, false))),
                false,
            ),
        ]));
        let batch =
            RecordBatch::try_new(schema, vec![ids, vals, strings, struct_arr, list_arr])
                .unwrap();

        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_write_batch_size(32)
            .set_data_page_row_count_limit(64)
            .set_data_page_size_limit(256)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(false)
            .build();
        let data = write_parquet_bytes(&batch, props);
        let meta_indexed = load_metadata(&data, true);
        let meta_unindexed = load_metadata(&data, false);

        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 256,
            target_slice_rows: 128,
            ..Default::default()
        };

        // Eligible: flat fixed-width leaves 0 & 1
        assert!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0 || i == 1,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .is_ok()
        );

        // Disabled
        let mut disabled = cfg.clone();
        disabled.enabled = false;
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &disabled,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::Disabled)
        );

        // Page index disabled
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &cfg,
                false,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::PageIndexDisabled)
        );

        // Below threshold
        let mut high_thresh = cfg.clone();
        high_thresh.min_row_group_rows = 1024;
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &high_thresh,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::BelowThreshold)
        );

        // Metadata-only (0 leaves)
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |_| false,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::MetadataOnly)
        );

        // Flat UTF-8 (leaf 2) is eligible; nested Struct (leaf 3) & List (leaf 4) remain unsupported.
        assert!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 2,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .is_ok(),
            "expected flat Utf8 leaf 2 to be split-eligible"
        );
        for bad_leaf in [3usize, 4] {
            assert_eq!(
                plan_row_group_splits(
                    meta_indexed.metadata(),
                    0,
                    None,
                    |i| i == bad_leaf,
                    |_| false,
                    &cfg,
                    true,
                    64,
                    None,
                )
                .err(),
                Some(UnsplitReason::UnsupportedColumnType),
                "leaf {bad_leaf}"
            );
        }

        // Missing offset index
        assert_eq!(
            plan_row_group_splits(
                meta_unindexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::MissingOffsetIndex)
        );

        // Single surviving slice after selection pruning
        let single_slice_sel =
            RowSelection::from(vec![RowSelector::select(10), RowSelector::skip(n - 10)]);
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                Some(&single_slice_sel),
                |i| i == 0,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::SingleSlice)
        );

        // Decoded workspace cap
        let mut tiny_decode = cfg.clone();
        tiny_decode.max_decoded_bytes = 64;
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &tiny_decode,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::DecodedWorkspaceCap)
        );

        // Per-slice compressed cap
        let mut tiny_slice = cfg.clone();
        tiny_slice.max_slice_compressed_bytes = 1;
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &tiny_slice,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::SliceCompressedCap)
        );

        // Finite memory pool smaller than pool frontier rejected at planning time
        assert_eq!(
            plan_row_group_splits(
                meta_indexed.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &cfg,
                true,
                64,
                Some(64),
            )
            .err(),
            Some(UnsplitReason::MemoryPoolCap)
        );

        // Single giant page rejected by decode amplification heuristic (> 2x)
        let one_page_props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_data_page_row_count_limit(n * 4)
            .set_data_page_size_limit(1 << 20)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(false)
            .build();
        let one_page_data = write_parquet_bytes(&batch, one_page_props);
        let one_page_meta = load_metadata(&one_page_data, true);
        assert_eq!(
            plan_row_group_splits(
                one_page_meta.metadata(),
                0,
                None,
                |i| i == 0,
                |_| false,
                &cfg,
                true,
                64,
                None,
            )
            .err(),
            Some(UnsplitReason::DecodeAmplification)
        );
    }

    fn build_indexed_dict_fixture(n: usize) -> (Bytes, Arc<Schema>) {
        let ids = Arc::new(Int64Array::from_iter_values(0..n as i64));
        // Repeated small set of values -> dictionary encoded
        let dict_col = Arc::new(Int32Array::from(
            (0..n)
                .map(|i| {
                    if i % 13 == 0 {
                        None
                    } else {
                        Some((i % 7) as i32)
                    }
                })
                .collect::<Vec<_>>(),
        ));
        // Unprojected column to verify we never fetch its byte range
        let unused =
            Arc::new(Int64Array::from_iter_values((0..n as i64).map(|x| x * 99)));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("dict_col", DataType::Int32, true),
            Field::new("unused", DataType::Int64, false),
        ]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![ids, dict_col, unused])
                .unwrap();
        // Force multiple small pages with boundaries misaligned relative to 400-row slices
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_data_page_row_count_limit(70)
            .set_data_page_size_limit(256)
            .set_dictionary_page_size_limit(256)
            .set_write_batch_size(35)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(true)
            .build();
        (write_parquet_bytes(&batch, props), schema)
    }

    fn make_split_plain_planner(
        data: &Bytes,
        reader: RecordingReader,
        proj_indices: &[usize],
        split_ctx: Arc<SplitContext>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Box<dyn MorselPlanner> {
        let reader_metadata = load_metadata(data, true);
        let file_schema = Arc::clone(reader_metadata.schema());
        let output_schema = Arc::new(file_schema.project(proj_indices).unwrap());
        let projection_exprs = ProjectionExprs::from_indices(proj_indices, &file_schema);
        let projection = Arc::new(
            DecoderProjection::try_new(
                &projection_exprs,
                &file_schema,
                reader_metadata.parquet_schema(),
                &output_schema,
                None,
            )
            .unwrap(),
        );
        let rg_bytes = reader_metadata.metadata().row_group(0).compressed_size() as u64;
        let pending = vec![(
            RowGroupSelection::new(0, None),
            RgPlanEntry {
                rg_index: 0,
                bytes: rg_bytes,
                fully_matched: false,
            },
        )];
        let cfg = SplitPlainBufferedReadersConfig {
            pending,
            reader_metadata,
            projection,
            batch_size: 64,
            force_filter_selections: false,
            enable_page_index: true,
            arrow_reader_metrics: ArrowReaderMetrics::enabled(),
            file_name: Arc::from("fixture.parquet"),
            baseline: BaselineMetrics::new(metrics, 0),
            byte_progress: ByteProgress::new(
                rg_bytes,
                MetricBuilder::new(metrics).counter("bytes_processed", 0),
            ),
            reader: Box::new(reader),
            split_context: split_ctx,
            row_group_pruner: None,
            row_groups_pruned_dynamic: Count::new(),
        };
        let readers = BufferedReaders::try_split_plain(cfg)
            .unwrap_or_else(|_| panic!("expected row group to split"));
        Box::new(readers)
    }

    #[tokio::test]
    async fn recording_reader_shares_boundary_page_and_dictionary_once() {
        let n = 2400usize;
        let (data, _schema) = build_indexed_dict_fixture(n);
        let meta = load_metadata(&data, true);
        // Confirm dict_col actually wrote a dictionary prefix and multiple pages
        {
            let rg_meta = meta.metadata().row_group(0);
            let (s, _) = rg_meta.column(1).byte_range();
            let locs = meta.metadata().offset_index().unwrap()[0][1].page_locations();
            assert!(
                dictionary_range(s, locs).is_some(),
                "expected dict_col to have a dictionary page"
            );
            assert!(locs.len() > 2, "expected multiple data pages for dict_col");
        }
        let unused_range = {
            let (s, l) = meta.metadata().row_group(0).column(2).byte_range();
            s..s + l
        };

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400, // 6 slices; misaligned with 70-row pages!
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let recorder = RecordingReader::new(data.clone());
        let planner = make_split_plain_planner(
            &data,
            recorder.clone(),
            &[0, 1],
            Arc::clone(&split_ctx),
            &metrics,
        );

        let (batches, morsels) = drive_planner_collect(planner).await.unwrap();
        assert!(
            morsels >= 4,
            "expected multiple split slices, got {morsels}"
        );
        let mut ids = Vec::new();
        for b in &batches {
            let id_arr = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let dict_arr = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            for row in 0..b.num_rows() {
                let id = id_arr.value(row);
                ids.push(id);
                if id % 13 == 0 {
                    assert!(dict_arr.is_null(row));
                } else {
                    assert_eq!(dict_arr.value(row), (id % 7) as i32);
                }
            }
        }
        assert_eq!(ids, (0..n as i64).collect::<Vec<_>>());

        // Verify no byte was fetched twice (every recorded byte range is disjoint)
        // and the unprojected column was never read.
        let mut recorded = recorder.recorded_ranges();
        assert!(!recorded.is_empty());
        recorded.sort_unstable_by_key(|r| (r.start, r.end));
        for win in recorded.windows(2) {
            assert!(
                win[0].end <= win[1].start,
                "duplicate/overlapping storage read: {:?} and {:?}",
                win[0],
                win[1]
            );
        }
        for r in &recorded {
            assert!(
                r.end <= unused_range.start || r.start >= unused_range.end,
                "unprojected column range {unused_range:?} overlapped read {r:?}"
            );
        }

        // Verify metrics & cleanup
        let snap = metrics.clone_inner();
        assert_eq!(
            snap.sum_by_name("parquet_split_row_groups")
                .unwrap()
                .as_usize(),
            1
        );
        assert_eq!(
            snap.sum_by_name("parquet_split_slices").unwrap().as_usize(),
            morsels
        );
        assert_eq!(
            snap.sum_by_name("parquet_split_selected_rows")
                .unwrap()
                .as_usize(),
            n
        );
        assert!(
            snap.sum_by_name("parquet_split_reused_bytes")
                .unwrap()
                .as_usize()
                > 0,
            "expected shared boundary/dictionary reuse"
        );
        assert!(
            snap.sum_by_name("parquet_split_peak_unique_compressed_bytes")
                .unwrap()
                .as_usize()
                > 0
        );
        // Logical byte progress credited once for the RG.
        let rg_bytes = meta.metadata().row_group(0).compressed_size() as usize;
        assert_eq!(
            snap.sum_by_name("bytes_processed").unwrap().as_usize(),
            rg_bytes
        );
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn tiny_buffer_cap_multiple_lanes_makes_progress_without_deadlock() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let meta = load_metadata(&data, true);
        let probe_cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            ..Default::default()
        };
        let probe_plan = plan_row_group_splits(
            meta.metadata(),
            0,
            None,
            |i| i == 0 || i == 1,
            |_| false,
            &probe_cfg,
            true,
            64,
            None,
        )
        .unwrap();
        // Set query-wide cap just large enough for ONE lane's frontier, forcing
        // 4 concurrent lanes to serialize frontier admission without deadlocking.
        let tight_cap = probe_plan.frontier_bytes + 64;
        let cfg = ParquetSplitConfig {
            split_buffer_cap_bytes: tight_cap,
            ..probe_cfg
        };
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));

        let mut handles = Vec::new();
        for _ in 0..4 {
            let planner = make_split_plain_planner(
                &data,
                RecordingReader::new(data.clone()),
                &[0, 1],
                Arc::clone(&split_ctx),
                &metrics,
            );
            handles.push(SpawnedTask::spawn(async move {
                drive_planner_collect(planner).await
            }));
        }

        for h in handles {
            let (batches, morsels) = tokio::time::timeout(Duration::from_secs(10), h)
                .await
                .expect("timed out: possible deadlock")
                .unwrap()
                .unwrap();
            assert!(
                morsels >= 4,
                "expected multiple split slices, got {morsels}"
            );
            let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, n);
        }

        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn memory_pool_exhaustion_falls_back_on_slice0_and_errors_mid_rg() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            ..Default::default()
        };

        // Case 1: Pool fits pool_frontier statically, then an external consumer
        // occupies the pool before slice 0 reserves -> cleanly falls back to
        // unsplit reader before publishing any slice, returning all rows.
        let pool_cap1 = 1 << 20;
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_cap1));
        let metrics = ExecutionPlanMetricsSet::new();
        let split_ctx = Arc::new(SplitContext::new(
            cfg.clone(),
            Some(Arc::clone(&tight_pool)),
            metrics.clone(),
        ));
        let planner = make_split_plain_planner(
            &data,
            RecordingReader::new(data.clone()),
            &[0, 1],
            Arc::clone(&split_ctx),
            &metrics,
        );
        let external_blocker = MemoryConsumer::new("external").register(&tight_pool);
        external_blocker.try_grow(pool_cap1 - 1).unwrap();
        let (batches, morsels) =
            tokio::time::timeout(Duration::from_secs(5), drive_planner_collect(planner))
                .await
                .expect("must not deadlock on slice-0 pool exhaustion")
                .expect("slice-0 pool denial should fall back to unsplit reader");
        assert_eq!(morsels, 1);
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), n);
        let snap = metrics.clone_inner();
        assert_eq!(
            snap.sum_by_name("parquet_split_row_groups")
                .map_or(0, |v| v.as_usize()),
            0
        );
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        drop(external_blocker);
        assert_eq!(tight_pool.reserved(), 0);

        // Case 2: Pool fits slice 0, then external consumer drains the pool
        // before slice 1 -> MUST return ResourcesExhausted without deadlocking
        // or replaying slice 0.
        let pool_cap = 1 << 20;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(pool_cap));
        let metrics2 = ExecutionPlanMetricsSet::new();
        let split_ctx2 = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics2.clone(),
        ));
        let mut planner = make_split_plain_planner(
            &data,
            RecordingReader::new(data.clone()),
            &[0, 1],
            Arc::clone(&split_ctx2),
            &metrics2,
        );
        // Drain slice 0 completely so slices_published == 1 and in_flight == 0.
        loop {
            let mut step = planner.plan().unwrap().unwrap();
            let morsels = step.take_morsels();
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            planner = if let Some(io) = pending {
                io.await.unwrap()
            } else {
                ready.pop().unwrap()
            };
            if !morsels.is_empty() {
                for m in morsels {
                    let mut stream = m.into_stream();
                    while let Some(b) = stream.next().await {
                        b.unwrap();
                    }
                }
                break;
            }
        }
        // Exhaust remaining pool capacity externally before driving slice 1.
        let external = MemoryConsumer::new("external").register(&pool);
        external.try_grow(pool_cap - pool.reserved()).unwrap();
        let err =
            tokio::time::timeout(Duration::from_secs(5), drive_planner_collect(planner))
                .await
                .expect("must not deadlock on mid-RG pool exhaustion")
                .unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted mid-RG, got: {err:?}"
        );
        assert_eq!(split_ctx2.budget.live_bytes(), 0);
        assert_eq!(split_ctx2.budget.admitted_frontier_bytes(), 0);
        drop(external);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn injected_storage_error_mid_rg_reports_context_and_never_replays() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        // Slice 0 succeeds (call 0), slice 1 fails (call 1).
        let recorder = RecordingReader::new(data.clone()).with_fail_on_call(1);
        let planner = make_split_plain_planner(
            &data,
            recorder.clone(),
            &[0, 1],
            Arc::clone(&split_ctx),
            &metrics,
        );

        let err = drive_planner_collect(planner)
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("fixture.parquet"), "{err}");
        assert!(err.contains("row_group=0"), "{err}");
        assert!(err.contains("rows="), "{err}");
        assert!(err.contains("injected storage read failure"), "{err}");
        // Only 2 calls happened (slice 0 succeeded, slice 1 failed; no replay).
        assert_eq!(recorder.calls.load(Ordering::SeqCst), 2);
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn stream_drop_mid_rg_releases_all_reservations() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let mut planner = make_split_plain_planner(
            &data,
            RecordingReader::new(data.clone()),
            &[0, 1],
            Arc::clone(&split_ctx),
            &metrics,
        );

        // Advance until the first slice morsel is published, then drop both
        // the morsel and the remaining planner without draining them.
        let mut first_morsel = None;
        while first_morsel.is_none() {
            let mut step = planner.plan().unwrap().unwrap();
            if let Some(m) = step.take_morsels().pop() {
                first_morsel = Some(m);
            }
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            planner = if let Some(io) = pending {
                io.await.unwrap()
            } else {
                ready.pop().unwrap()
            };
        }
        assert!(split_ctx.budget.live_bytes() > 0);
        assert!(split_ctx.budget.admitted_frontier_bytes() > 0);
        assert!(pool.reserved() > 0);

        drop(first_morsel);
        drop(planner);

        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn async_range_broker_deduplicates_concurrent_in_flight_shared_range() {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let split_ctx = Arc::new(SplitContext::new(
            ParquetSplitConfig::default(),
            Some(Arc::clone(&pool)),
            metrics,
        ));
        let shared_key = (100u64, 228u64);
        let counts = HashMap::from([(shared_key, 2usize)]);
        let broker = Arc::new(AsyncRangeBroker::new(counts, Arc::clone(&split_ctx)));

        let fetch_calls = Arc::new(AtomicUsize::new(0));
        let started = Arc::new(Barrier::new(2));
        let release_io = Arc::new(Barrier::new(2));

        let b1 = Arc::clone(&broker);
        let calls1 = Arc::clone(&fetch_calls);
        let s1 = Arc::clone(&started);
        let r1 = Arc::clone(&release_io);
        let req_range = 100u64..228u64;
        let req1 = req_range.clone();
        let t1 = SpawnedTask::spawn(async move {
            let mut tracker = Phase2SliceTracker::new(Arc::clone(&b1), vec![shared_key]);
            b1.resolve_ranges(
                std::slice::from_ref(&req1),
                &mut tracker,
                RangeAdmission::Phase2 { phase2_lease: None },
                "slice0",
                move |ranges| {
                    let calls = Arc::clone(&calls1);
                    let s = Arc::clone(&s1);
                    let r = Arc::clone(&r1);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        s.wait().await;
                        r.wait().await;
                        Ok(ranges
                            .into_iter()
                            .map(|rng| {
                                Bytes::from(vec![42u8; (rng.end - rng.start) as usize])
                            })
                            .collect())
                    }
                },
            )
            .await
            .unwrap()
        });

        // Wait until t1 has claimed `shared_key` as InFlight and entered I/O.
        started.wait().await;

        let b2 = Arc::clone(&broker);
        let calls2 = Arc::clone(&fetch_calls);
        let t2 = SpawnedTask::spawn(async move {
            let mut tracker = Phase2SliceTracker::new(Arc::clone(&b2), vec![shared_key]);
            b2.resolve_ranges(
                std::slice::from_ref(&req_range),
                &mut tracker,
                RangeAdmission::Phase2 { phase2_lease: None },
                "slice1",
                move |_ranges| {
                    let calls = Arc::clone(&calls2);
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        panic!("second consumer must deduplicate in-flight fetch")
                    }
                },
            )
            .await
            .unwrap()
        });

        // Give t2 a moment to register on the watch channel, then release t1's I/O.
        tokio::task::yield_now().await;
        release_io.wait().await;

        let res1 = t1.await.unwrap();
        let res2 = t2.await.unwrap();
        assert_eq!(fetch_calls.load(Ordering::SeqCst), 1);
        assert_eq!(res1[0], res2[0]);
        assert_eq!(res1[0].len(), 128);
        // Both views still alive -> live_bytes == 128 (counted ONCE, not 256!)
        assert_eq!(split_ctx.budget.live_bytes(), 128);
        assert_eq!(pool.reserved(), 128);
        drop(res1);
        // One view still alive -> still 128!
        assert_eq!(split_ctx.budget.live_bytes(), 128);
        drop(res2);
        // Final view dropped -> back to 0!
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
        assert!(broker.state.lock().is_empty());
    }

    /// Backing buffer owner that tracks live allocated bytes returned by
    /// `MergingAllocReader` (mimicking `LocalFileSystem::get_ranges` merging
    /// contiguous ranges into a single allocation).
    struct CountedAlloc {
        buf: Vec<u8>,
        live: Arc<AtomicUsize>,
    }

    impl CountedAlloc {
        fn into_bytes(buf: Vec<u8>, live: Arc<AtomicUsize>) -> Bytes {
            live.fetch_add(buf.len(), Ordering::SeqCst);
            Bytes::from_owner(Self { buf, live })
        }
    }

    impl AsRef<[u8]> for CountedAlloc {
        fn as_ref(&self) -> &[u8] {
            &self.buf
        }
    }

    impl Drop for CountedAlloc {
        fn drop(&mut self) {
            self.live.fetch_sub(self.buf.len(), Ordering::SeqCst);
        }
    }

    #[derive(Clone)]
    struct MergingAllocReader {
        data: Bytes,
        live_allocated: Arc<AtomicUsize>,
        merged_calls: Arc<AtomicUsize>,
    }

    impl MergingAllocReader {
        fn new(data: Bytes) -> Self {
            Self {
                data,
                live_allocated: Arc::new(AtomicUsize::new(0)),
                merged_calls: Arc::new(AtomicUsize::new(0)),
            }
        }

        fn live_allocated(&self) -> usize {
            self.live_allocated.load(Ordering::SeqCst)
        }

        /// Merge contiguous ranges into single `CountedAlloc` buffers and
        /// return slices matching the exact order of `ranges`.
        fn fetch_merged(&self, ranges: &[Range<u64>]) -> Vec<Bytes> {
            if ranges.is_empty() {
                return Vec::new();
            }
            let mut indexed: Vec<(usize, Range<u64>)> =
                ranges.iter().cloned().enumerate().collect();
            indexed.sort_unstable_by_key(|(_, r)| (r.start, r.end));

            struct MergedSpan {
                range: Range<u64>,
                members: Vec<(usize, Range<u64>)>,
            }
            // Group contiguous/overlapping ranges into merged spans.
            let mut spans: Vec<MergedSpan> = Vec::new();
            for (orig_idx, r) in indexed {
                if let Some(last) = spans.last_mut()
                    && r.start <= last.range.end
                {
                    last.range.end = last.range.end.max(r.end);
                    last.members.push((orig_idx, r));
                } else {
                    spans.push(MergedSpan {
                        range: r.clone(),
                        members: vec![(orig_idx, r)],
                    });
                }
            }
            if spans.len() < ranges.len() {
                self.merged_calls.fetch_add(1, Ordering::SeqCst);
            }

            let mut out = vec![Bytes::new(); ranges.len()];
            for span in spans {
                let raw = self.data[span.range.start as usize..span.range.end as usize]
                    .to_vec();
                let merged =
                    CountedAlloc::into_bytes(raw, Arc::clone(&self.live_allocated));
                for (orig_idx, r) in span.members {
                    let lo = (r.start - span.range.start) as usize;
                    let hi = (r.end - span.range.start) as usize;
                    out[orig_idx] = merged.slice(lo..hi);
                }
            }
            out
        }
    }

    impl AsyncFileReader for MergingAllocReader {
        fn get_bytes(
            &mut self,
            range: Range<u64>,
        ) -> BoxFuture<'_, parquet::errors::Result<Bytes>> {
            let mut res = self.fetch_merged(std::slice::from_ref(&range));
            let slice = res.pop().unwrap();
            Box::pin(async move { Ok(slice) })
        }

        fn get_byte_ranges(
            &mut self,
            ranges: Vec<Range<u64>>,
        ) -> BoxFuture<'_, parquet::errors::Result<Vec<Bytes>>> {
            let out = self.fetch_merged(&ranges);
            Box::pin(async move { Ok(out) })
        }

        fn get_metadata<'a>(
            &'a mut self,
            _options: Option<&'a ArrowReaderOptions>,
        ) -> BoxFuture<'a, parquet::errors::Result<Arc<ParquetMetaData>>> {
            let meta = load_metadata(&self.data, true).metadata().clone();
            Box::pin(async move { Ok(meta) })
        }
    }

    #[tokio::test]
    async fn merging_reader_range_broker_live_allocations_bounded_by_budget() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let reader_metadata = load_metadata(&data, true);
        let file_schema = Arc::clone(reader_metadata.schema());
        let proj_indices = [0usize, 1];
        let output_schema = Arc::new(file_schema.project(&proj_indices).unwrap());
        let projection_exprs = ProjectionExprs::from_indices(&proj_indices, &file_schema);
        let projection = Arc::new(
            DecoderProjection::try_new(
                &projection_exprs,
                &file_schema,
                reader_metadata.parquet_schema(),
                &output_schema,
                None,
            )
            .unwrap(),
        );
        let rg_bytes = reader_metadata.metadata().row_group(0).compressed_size() as u64;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let merging = MergingAllocReader::new(data.clone());
        let pending = vec![(
            RowGroupSelection::new(0, None),
            RgPlanEntry {
                rg_index: 0,
                bytes: rg_bytes,
                fully_matched: false,
            },
        )];
        let readers = BufferedReaders::try_split_plain(SplitPlainBufferedReadersConfig {
            pending,
            reader_metadata,
            projection,
            batch_size: 64,
            force_filter_selections: false,
            enable_page_index: true,
            arrow_reader_metrics: ArrowReaderMetrics::enabled(),
            file_name: Arc::from("merging.parquet"),
            baseline: BaselineMetrics::new(&metrics, 0),
            byte_progress: ByteProgress::new(
                rg_bytes,
                MetricBuilder::new(&metrics).counter("bytes_processed", 0),
            ),
            reader: Box::new(merging.clone()),
            split_context: Arc::clone(&split_ctx),
            row_group_pruner: None,
            row_groups_pruned_dynamic: Count::new(),
        })
        .unwrap_or_else(|_| panic!("expected row group to split"));

        let mut planner: Box<dyn MorselPlanner> = Box::new(readers);
        let mut total_rows = 0usize;
        let mut morsels = 0usize;
        while let Some(mut step) = planner.plan().unwrap() {
            for morsel in step.take_morsels() {
                morsels += 1;
                // While the slice reader is live, store allocations must not exceed live_bytes.
                assert!(
                    merging.live_allocated() <= split_ctx.budget.live_bytes(),
                    "while slice {morsels} live: allocated {} > budget {}",
                    merging.live_allocated(),
                    split_ctx.budget.live_bytes()
                );
                let mut stream = morsel.into_stream();
                while let Some(batch) = stream.next().await {
                    total_rows += batch.unwrap().num_rows();
                }
                drop(stream);
                // After the slice reader drops, cached dictionary/boundary entries
                // are detached and MUST NOT keep any merged store allocation alive.
                assert_eq!(
                    merging.live_allocated(),
                    0,
                    "after slice {morsels} dropped: merged store allocation still pinned"
                );
                assert!(
                    merging.live_allocated() <= split_ctx.budget.live_bytes(),
                    "after slice {morsels} dropped: allocated {} > budget {}",
                    merging.live_allocated(),
                    split_ctx.budget.live_bytes()
                );
            }
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            planner = if let Some(io) = pending {
                io.await.unwrap()
            } else if let Some(next) = ready.pop() {
                next
            } else {
                break;
            };
        }

        assert!(morsels >= 4);
        assert_eq!(total_rows, n);
        assert!(
            merging.merged_calls.load(Ordering::SeqCst) > 0,
            "test must exercise contiguous range merging in the reader"
        );
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn merging_reader_async_range_broker_live_allocations_bounded_by_budget() {
        // Contiguous byte layout:
        // [0..375]    shared dictionary (consumed by slices 0 and 1)
        // [375..2375] private page 0 (slice 0 only)
        // [2375..4375] private page 1 (slice 0 only)
        // [4375..4750] shared boundary page (consumed by slices 0 and 1)
        let data =
            Bytes::from((0..5000usize).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let merging = MergingAllocReader::new(data.clone());
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let split_ctx = Arc::new(SplitContext::new(
            ParquetSplitConfig {
                enabled: true,
                max_coalesced_request_bytes: 2048,
                ..Default::default()
            },
            Some(Arc::clone(&pool)),
            metrics,
        ));

        let dict_key = (0u64, 375u64);
        let bound_key = (4375u64, 4750u64);
        let counts = HashMap::from([(dict_key, 2usize), (bound_key, 2usize)]);
        let broker = Arc::new(AsyncRangeBroker::new(counts, Arc::clone(&split_ctx)));

        // Slice 0 fetches all four contiguous ranges in one Phase-1/Phase-2 call;
        // `MergingAllocReader` merges all 4750 bytes into a single allocation.
        let mut tracker0 =
            Phase2SliceTracker::new(Arc::clone(&broker), vec![dict_key, bound_key]);
        let req0 = vec![0..375, 375..2375, 2375..4375, 4375..4750];
        let mut admitted0: Option<(Phase2BudgetLease, SplitDecodedLease)> = None;
        let merging_fetch = merging.clone();
        let mut views0 = broker
            .resolve_ranges(
                &req0,
                &mut tracker0,
                RangeAdmission::Phase1 {
                    phase2_candidates: &[],
                    decoded_estimate: 1024,
                    out_leases: &mut admitted0,
                },
                "slice0",
                move |ranges| {
                    let r = merging_fetch.clone();
                    async move { Ok(r.fetch_merged(&ranges)) }
                },
            )
            .await
            .unwrap();
        assert!(
            merging.merged_calls.load(Ordering::SeqCst) > 0,
            "test must merge contiguous ranges into one backing allocation"
        );
        assert_eq!(merging.live_allocated(), 4750);
        // Budget accounts for the full merged call (4750) + detached shared copies (750).
        assert!(
            merging.live_allocated() <= split_ctx.budget.live_bytes(),
            "while slice 0 live: allocated {} > budget {}",
            merging.live_allocated(),
            split_ctx.budget.live_bytes()
        );

        // Drop only the first private view (views0[1]): the second private view
        // (views0[2]) still pins the merged 4750 B allocation, so the shared
        // call lease MUST stay alive and keep allocated <= budget.live_bytes().
        views0[1] = Bytes::new();
        assert_eq!(merging.live_allocated(), 4750);
        assert!(
            merging.live_allocated() <= split_ctx.budget.live_bytes(),
            "after dropping one private view: allocated {} > budget {}",
            merging.live_allocated(),
            split_ctx.budget.live_bytes()
        );

        // Drop all slice 0 views & leases while dict + boundary remain cached
        // as `Ready` for slice 1. The merged 4750 B store allocation MUST drop
        // to 0, leaving only the detached 750 B cached entries accounted.
        drop(views0);
        drop(admitted0);
        drop(tracker0);
        assert_eq!(
            merging.live_allocated(),
            0,
            "cached Ready entries must not pin merged store allocation"
        );
        assert_eq!(split_ctx.budget.live_bytes(), 375 + 375);
        assert!(merging.live_allocated() <= split_ctx.budget.live_bytes());

        // Slice 1 hits both cached Ready entries with zero storage reads.
        let mut tracker1 =
            Phase2SliceTracker::new(Arc::clone(&broker), vec![dict_key, bound_key]);
        let views1 = broker
            .resolve_ranges(
                &[0..375, 4375..4750],
                &mut tracker1,
                RangeAdmission::Phase2 { phase2_lease: None },
                "slice1",
                |_ranges| async move {
                    panic!("slice 1 must hit Ready cache without storage I/O")
                },
            )
            .await
            .unwrap();
        assert_eq!(views1[0].as_ref(), &data[0..375]);
        assert_eq!(views1[1].as_ref(), &data[4375..4750]);
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 375 + 375);

        drop(views1);
        drop(tracker1);
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
        assert!(broker.state.lock().is_empty());
    }

    #[test]
    fn adaptive_controller_probe_commit_reprobe_hysteresis_backoff_and_stale_epochs() {
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = AdaptiveRowFilterConfig {
            mode: AdaptiveRowFilterMode::Adaptive,
            probe_rgs_per_mode: 2,
            reprobe_interval: 4,
            test_mode_costs_ns_per_row: None,
        };
        let ctx = Arc::new(AdaptiveRowFilterContext::new(
            cfg, 1, false, None, None, &metrics,
        ));

        // 1. Fast-path metadata gate (can_skip_columns = false) -> BulkDecode immediately.
        let fast = ctx.assign_rg(false, false, 20, 1000);
        assert_eq!(fast.mode(), RgFilterMode::BulkDecode);
        assert!(!fast.needs_worker_timing());
        fast.finish(500);
        assert_eq!(
            metrics
                .clone_inner()
                .sum_by_name("adaptive_fast_path_bulk_rgs")
                .unwrap()
                .as_usize(),
            1
        );

        // 2. Small-scan bypass (< MIN_RGS_FOR_ADAPTIVE_PROBE) -> RowFilter directly.
        let small = ctx.assign_rg(true, false, 4, 1000);
        assert_eq!(small.mode(), RgFilterMode::RowFilter);
        assert!(!small.needs_worker_timing());
        small.finish(500);

        // 3. Initial probe dispatches exactly 2 RowFilter + 2 BulkDecode tracked handles.
        let p0 = ctx.assign_rg(true, false, 40, 1000);
        let p1 = ctx.assign_rg(true, false, 40, 1000);
        let p2 = ctx.assign_rg(true, false, 40, 1000);
        let p3 = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(p0.mode(), RgFilterMode::RowFilter);
        assert_eq!(p1.mode(), RgFilterMode::BulkDecode);
        assert_eq!(p2.mode(), RgFilterMode::RowFilter);
        assert_eq!(p3.mode(), RgFilterMode::BulkDecode);
        assert!(p0.needs_worker_timing());
        assert!(p1.needs_worker_timing());

        // Extra concurrent RG while probes are in flight is NOT tracked (bounded probes).
        let in_flight_extra = ctx.assign_rg(true, false, 40, 1000);
        assert!(!in_flight_extra.needs_worker_timing());
        assert_eq!(in_flight_extra.mode(), RgFilterMode::BulkDecode);

        // BulkDecode is 1.2x cheaper (< 1.5x -> no backoff, reprobe_interval stays 4).
        p0.finish(120_000);
        p1.finish(100_000);
        p2.finish(120_000);
        p3.finish(100_000);
        assert_eq!(
            metrics
                .clone_inner()
                .sum_by_name("adaptive_mode_switches")
                .unwrap()
                .as_usize(),
            1
        );

        // Next 4 committed RGs run BulkDecode untracked.
        for _ in 0..4 {
            let h = ctx.assign_rg(true, false, 40, 1000);
            assert_eq!(h.mode(), RgFilterMode::BulkDecode);
            assert!(!h.needs_worker_timing());
            h.finish(100_000);
        }

        // 4. Reprobe triggers after 4 committed RGs: 1 challenger (RowFilter) + 1 incumbent (BulkDecode).
        let r0 = ctx.assign_rg(true, false, 40, 1000);
        let r1 = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(r0.mode(), RgFilterMode::RowFilter);
        assert_eq!(r1.mode(), RgFilterMode::BulkDecode);
        assert!(r0.needs_worker_timing());
        assert!(r1.needs_worker_timing());

        // Stale epoch sample (epoch 1) is ignored and must not corrupt epoch 2 reprobe.
        ctx.report_mode_sample(RgFilterMode::RowFilter, 1, 1000, None, 1, 0);

        // Hysteresis test: challenger only 3% faster (97k vs 100k, within 5% margin) -> keep BulkDecode.
        r0.finish(97_000);
        r1.finish(100_000);
        assert_eq!(
            metrics
                .clone_inner()
                .sum_by_name("adaptive_mode_switches")
                .unwrap()
                .as_usize(),
            1
        );
        for _ in 0..4 {
            let h = ctx.assign_rg(true, false, 40, 1000);
            assert_eq!(h.mode(), RgFilterMode::BulkDecode);
            h.finish(100_000);
        }

        // 5. Reprobe where RowFilter wins by > 2.0x (including bytes_fetched credit):
        // switches to RowFilter and triggers 4x exponential backoff (4 * 4 = 16 RGs).
        let mut r2 = ctx.assign_rg(true, false, 40, 1000);
        let mut r3 = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(r2.mode(), RgFilterMode::RowFilter);
        assert_eq!(r3.mode(), RgFilterMode::BulkDecode);
        r2.add_bytes_fetched(10_000); // +5_000 ns
        r3.add_bytes_fetched(400_000); // +200_000 ns
        r2.finish(20_000); // total 25_000 ns
        r3.finish(100_000); // total 300_000 ns -> 12x win -> 4x backoff = 16 RGs!
        assert_eq!(
            metrics
                .clone_inner()
                .sum_by_name("adaptive_mode_switches")
                .unwrap()
                .as_usize(),
            2
        );
        for _ in 0..16 {
            let h = ctx.assign_rg(true, false, 40, 1000);
            assert_eq!(h.mode(), RgFilterMode::RowFilter);
            assert!(!h.needs_worker_timing());
        }
        // 17th RG starts the next reprobe (challenger = BulkDecode).
        let next_reprobe = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(next_reprobe.mode(), RgFilterMode::BulkDecode);
        assert!(next_reprobe.needs_worker_timing());
    }

    #[test]
    fn adaptive_controller_forced_and_alternating_modes() {
        for (mode, expected) in [
            (
                AdaptiveRowFilterMode::ForceRowFilter,
                vec![RgFilterMode::RowFilter; 4],
            ),
            (
                AdaptiveRowFilterMode::ForceBulk,
                vec![RgFilterMode::BulkDecode; 4],
            ),
            (
                AdaptiveRowFilterMode::AlternateForTest,
                vec![
                    RgFilterMode::RowFilter,
                    RgFilterMode::BulkDecode,
                    RgFilterMode::RowFilter,
                    RgFilterMode::BulkDecode,
                ],
            ),
        ] {
            let metrics = ExecutionPlanMetricsSet::new();
            let ctx = Arc::new(AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig {
                    mode,
                    ..Default::default()
                },
                1,
                false,
                None,
                None,
                &metrics,
            ));
            let actual: Vec<_> = (0..4)
                .map(|_| ctx.assign_rg(false, false, 2, 100).mode())
                .collect();
            assert_eq!(actual, expected, "mode={mode:?}");
        }
    }

    #[test]
    fn row_filter_order_bandit_bounded_trial_keep_revert_and_stale_epoch() {
        let mut bandit = RowFilterOrderBandit::new(vec![0, 1]);

        // Warmup (2 iterations) + execute (16 iterations) with cost 100.0 for [0, 1].
        for _ in 0..(RF_BANDIT_WARMUP + RF_BANDIT_EXECUTE_INTERVAL) {
            let (order, epoch) = bandit.current_order();
            assert_eq!(order, vec![0, 1]);
            bandit.report(epoch.unwrap(), 100.0);
        }

        // Now in observe mode: peeking (as split RG slices do without a handle)
        // must return the incumbent order without consuming trial dispatches.
        assert_eq!(bandit.peek_order(), vec![0, 1]);
        assert_eq!(bandit.trial_dispatched, 0);

        // Strictly RF_BANDIT_OBSERVE_INTERVAL (2) dispatches receive the trial
        // order [1, 0]; concurrent callers get incumbent [0, 1] untracked.
        let (t0, e0) = bandit.current_order();
        assert_eq!(bandit.peek_order(), vec![0, 1]);
        assert_eq!(bandit.trial_dispatched, 1);
        let (t1, e1) = bandit.current_order();
        let (overflow, e_overflow) = bandit.current_order();
        assert_eq!(t0, vec![1, 0]);
        assert_eq!(t1, vec![1, 0]);
        assert!(e0.is_some() && e0 == e1);
        assert_eq!(overflow, vec![0, 1]);
        assert_eq!(e_overflow, None);

        // Stale epoch report from before the swap must be ignored.
        bandit.report(e0.unwrap() - 1, 1.0);
        assert!(bandit.observe);

        // Trial improves cost (20.0 < 100.0) -> keeps [1, 0] and keeps likeliness at 100.
        bandit.report(e0.unwrap(), 20.0);
        bandit.report(e1.unwrap(), 20.0);
        assert!(!bandit.observe);
        assert_eq!(bandit.permutation, vec![1, 0]);
        assert_eq!(bandit.swap_likeliness, vec![RF_BANDIT_INITIAL_LIKELINESS]);

        // Execute 16 iterations at cost 20.0 -> triggers next trial swap back to [0, 1].
        for _ in 0..RF_BANDIT_EXECUTE_INTERVAL {
            let (order, epoch) = bandit.current_order();
            assert_eq!(order, vec![1, 0]);
            bandit.report(epoch.unwrap(), 20.0);
        }
        let (b0, eb0) = bandit.current_order();
        let (b1, eb1) = bandit.current_order();
        assert_eq!(b0, vec![0, 1]);
        assert_eq!(b1, vec![0, 1]);

        // Regressing trial (100.0 >= 20.0) -> reverts to [1, 0] and halves likeliness (100 -> 50).
        bandit.report(eb0.unwrap(), 100.0);
        bandit.report(eb1.unwrap(), 100.0);
        assert!(!bandit.observe);
        assert_eq!(bandit.permutation, vec![1, 0]);
        assert_eq!(
            bandit.swap_likeliness,
            vec![RF_BANDIT_INITIAL_LIKELINESS / 2]
        );
    }

    #[test]
    fn row_filter_order_per_signature_isolation_and_fixed_identity() {
        let metrics = ExecutionPlanMetricsSet::new();
        let ctx = AdaptiveRowFilterContext::new(
            AdaptiveRowFilterConfig::default(),
            2,
            false,
            None,
            None,
            &metrics,
        );

        let sig_a = Arc::new(vec!["a".to_owned(), "b".to_owned()]);
        let sig_b = Arc::new(vec!["a".to_owned(), "c".to_owned()]);
        let plan_a = FileRowFilterPlan::Adaptive {
            signature: Arc::clone(&sig_a),
            initial_order: vec![1, 0],
        };
        let plan_b = FileRowFilterPlan::Adaptive {
            signature: Arc::clone(&sig_b),
            initial_order: vec![0, 1],
        };
        let plan_fallible = FileRowFilterPlan::FixedIdentity(vec![0, 1]);

        let (ord_a, key_a) = ctx.row_filter_order(&plan_a);
        let (ord_b, key_b) = ctx.row_filter_order(&plan_b);
        let (ord_f, key_f) = ctx.row_filter_order(&plan_fallible);

        assert_eq!(ord_a, vec![1, 0]);
        assert!(key_a.is_some());
        assert_eq!(ord_b, vec![0, 1]);
        assert!(key_b.is_some());
        assert_eq!(ord_f, vec![0, 1]);
        assert!(key_f.is_none());
    }

    #[tokio::test]
    async fn bulk_decode_morsel_fails_closed_without_capture_scope() {
        let schema = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(Int32Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        let data = write_parquet_bytes(&batch, WriterProperties::builder().build());
        let reader_metadata = load_metadata(&data, false);
        let proj = ProjectionExprs::from_indices(&[0], &schema);
        let decoder_proj = Arc::new(
            DecoderProjection::try_new(
                &proj,
                &schema,
                reader_metadata.parquet_schema(),
                &schema,
                None,
            )
            .unwrap(),
        );

        let build_morsel = |mode: AdaptiveRowFilterMode| {
            let metrics = ExecutionPlanMetricsSet::new();
            let ctx = Arc::new(AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig {
                    mode,
                    ..Default::default()
                },
                1,
                false,
                None,
                None,
                &metrics,
            ));
            let handle = ctx.assign_rg(true, false, 1, 4);
            let reader =
                parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder::try_new(
                    data.clone(),
                )
                .unwrap()
                .build()
                .unwrap();
            Box::new(BufferedReader {
                reader,
                decoded_lease: None,
                in_flight_guard: None,
                rg_handle: Some(handle),
                compressed_bytes: data.len() as u64,
                projection: Arc::clone(&decoder_proj),
                file_name: Arc::from("test.parquet"),
                row_context: None,
                elapsed_compute: Time::new(),
                cache_metrics: None,
            }) as Box<dyn Morsel>
        };

        // 1. Calling `into_stream()` on a BulkDecode morsel WITHOUT `capture_rg_handle`
        // must fail closed with an error rather than yielding unfiltered rows.
        let bulk_morsel = build_morsel(AdaptiveRowFilterMode::ForceBulk);
        let mut uncaptured_stream = bulk_morsel.into_stream();
        let first = uncaptured_stream.next().await.expect("expected error item");
        let err = first.expect_err("uncaptured BulkDecode morsel must error");
        assert!(
            err.to_string().contains("BulkDecode"),
            "unexpected error: {err}"
        );

        // 2. Calling `into_stream()` on a BulkDecode morsel WITH `capture_rg_handle`
        // captures the handle cleanly and streams batches.
        let bulk_morsel_ok = build_morsel(AdaptiveRowFilterMode::ForceBulk);
        let (mut captured_stream, handle) =
            capture_rg_handle(|| bulk_morsel_ok.into_stream());
        let handle = handle.expect("expected captured RgProbeHandle");
        assert!(handle.is_bulk());
        let out = captured_stream
            .next()
            .await
            .expect("expected batch")
            .expect("captured BulkDecode stream should succeed");
        assert_eq!(out.num_rows(), 4);
        handle.finish(100);

        // 3. Calling `into_stream()` on an already-filtered RowFilter morsel without
        // `capture_rg_handle` still streams normally (rows are already filtered).
        let rf_morsel = build_morsel(AdaptiveRowFilterMode::ForceRowFilter);
        let mut rf_stream = rf_morsel.into_stream();
        let rf_batch = rf_stream
            .next()
            .await
            .expect("expected batch")
            .expect("RowFilter morsel should succeed without capture scope");
        assert_eq!(rf_batch.num_rows(), 4);
    }

    #[test]
    fn adaptive_prefer_rf_wave1_and_skip_bulk_probe_policies() {
        // 1. Default static scan (`prefer_rf_wave1 = false`): after the initial
        // 2+2 probe RGs are dispatched in flight, wave-1 overflow defaults to BulkDecode.
        let m_default = ExecutionPlanMetricsSet::new();
        let ctx_default = Arc::new(AdaptiveRowFilterContext::new(
            AdaptiveRowFilterConfig::default(),
            4,
            false,
            None,
            None,
            &m_default,
        ));
        let mut inflight = Vec::new();
        for _ in 0..4 {
            inflight.push(ctx_default.assign_rg(true, false, 10, 1000));
        }
        let wave1_default = ctx_default.assign_rg(true, false, 10, 1000);
        assert!(wave1_default.is_bulk());
        drop(inflight);

        // Per-RG `skip_bulk_probe_rg = true` bypasses BulkDecode probing even on
        // a default static AdaptiveRowFilterContext (wide non-predicate payload).
        let m_wide = ExecutionPlanMetricsSet::new();
        let ctx_wide = Arc::new(AdaptiveRowFilterContext::new(
            AdaptiveRowFilterConfig::default(),
            4,
            false,
            None,
            None,
            &m_wide,
        ));
        for _ in 0..10 {
            let h = ctx_wide.assign_rg(true, true, 10, 1000);
            assert!(!h.is_bulk());
        }
        assert_eq!(
            m_wide
                .clone_inner()
                .sum_by_name("adaptive_bulk_decode_rgs")
                .map_or(0, |v| v.as_usize()),
            0
        );

        // 2. Scoped `prefer_rf_wave1 = true`: wave-1 overflow defaults to RowFilter
        // while still dispatching the initial 2+2 probes.
        let m_rf = ExecutionPlanMetricsSet::new();
        let ctx_rf = Arc::new(
            AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig::default(),
                4,
                false,
                None,
                None,
                &m_rf,
            )
            .with_prefer_rf_wave1(true),
        );
        let mut inflight = Vec::new();
        let mut probe_bulk = 0usize;
        for _ in 0..4 {
            let h = ctx_rf.assign_rg(true, false, 10, 1000);
            if h.is_bulk() {
                probe_bulk += 1;
            }
            inflight.push(h);
        }
        assert_eq!(probe_bulk, 2);
        let wave1_rf = ctx_rf.assign_rg(true, false, 10, 1000);
        assert!(!wave1_rf.is_bulk());
        drop(inflight);

        // 3. `skip_bulk_probe = true`: dispatches pure RowFilter without BulkDecode probes
        // in Adaptive mode, while still honoring ForceBulk and deterministic test costs.
        let m_skip = ExecutionPlanMetricsSet::new();
        let ctx_skip = Arc::new(
            AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig::default(),
                4,
                true,
                None,
                None,
                &m_skip,
            )
            .with_skip_bulk_probe(true),
        );
        for _ in 0..10 {
            let h = ctx_skip.assign_rg(true, false, 10, 1000);
            assert!(!h.is_bulk());
        }
        assert_eq!(
            m_skip
                .clone_inner()
                .sum_by_name("adaptive_bulk_decode_rgs")
                .map_or(0, |v| v.as_usize()),
            0
        );

        let m_force = ExecutionPlanMetricsSet::new();
        let ctx_force = Arc::new(
            AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig {
                    mode: AdaptiveRowFilterMode::ForceBulk,
                    ..AdaptiveRowFilterConfig::default()
                },
                4,
                true,
                None,
                None,
                &m_force,
            )
            .with_skip_bulk_probe(true),
        );
        assert!(ctx_force.assign_rg(true, true, 10, 1000).is_bulk());

        let m_det = ExecutionPlanMetricsSet::new();
        let ctx_det = Arc::new(
            AdaptiveRowFilterContext::new(
                AdaptiveRowFilterConfig {
                    mode: AdaptiveRowFilterMode::Adaptive,
                    test_mode_costs_ns_per_row: Some((10, 50)),
                    ..AdaptiveRowFilterConfig::default()
                },
                4,
                true,
                None,
                None,
                &m_det,
            )
            .with_skip_bulk_probe(true),
        );
        let mut saw_bulk_probe = false;
        for _ in 0..4 {
            if ctx_det.assign_rg(true, true, 10, 1000).is_bulk() {
                saw_bulk_probe = true;
            }
        }
        assert!(saw_bulk_probe);
    }

    #[test]
    fn prefetch_controller_bidirectional_hysteresis() {
        let ctrl = PrefetchModeController::new();
        assert_eq!(ctrl.mode(), PrefetchMode::Phase1Only);

        // Selective workload (10% payload read) stays Phase1Only.
        for _ in 0..8 {
            ctrl.observe(100_000, 1_000_000);
            assert_eq!(ctrl.mode(), PrefetchMode::Phase1Only);
        }

        // Dense workload (95% payload read) shifts Phase1Only -> Combined.
        for _ in 0..10 {
            ctrl.observe(950_000, 1_000_000);
        }
        assert_eq!(ctrl.mode(), PrefetchMode::Combined);

        // Hysteresis band (~65% read) does NOT prematurely drop back to Phase1Only.
        for _ in 0..10 {
            ctrl.observe(650_000, 1_000_000);
        }
        assert_eq!(ctrl.mode(), PrefetchMode::Combined);

        // Selectivity tightens mid-scan (5% read) -> shifts BACK Combined -> Phase1Only.
        for _ in 0..10 {
            ctrl.observe(50_000, 1_000_000);
        }
        assert_eq!(ctrl.mode(), PrefetchMode::Phase1Only);
    }

    #[test]
    fn adaptive_high_pruning_reprobe_hysteresis_and_high_selectivity_switch() {
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = AdaptiveRowFilterConfig {
            mode: AdaptiveRowFilterMode::Adaptive,
            probe_rgs_per_mode: 2,
            reprobe_interval: 4,
            test_mode_costs_ns_per_row: None,
        };
        let ctx = Arc::new(
            AdaptiveRowFilterContext::new(cfg, 1, false, None, None, &metrics)
                .with_prefer_rf_wave1(true)
                .with_track_output_selectivity(true),
        );
        assert!(!ctx.is_observed_high_pruning());

        // Initial probe: RowFilter wins cleanly (50k vs 70k, 1.4x -> interval stays 4).
        let mut p0 = ctx.assign_rg(true, false, 40, 1000);
        let mut p1 = ctx.assign_rg(true, false, 40, 1000);
        let mut p2 = ctx.assign_rg(true, false, 40, 1000);
        let mut p3 = ctx.assign_rg(true, false, 40, 1000);
        // Even if one BulkDecode probe completes first, prefer_rf_wave1 keeps
        // wave-1 overflow on RowFilter until both modes report samples.
        p1.add_output_rows(100);
        p1.finish(70_000);
        let wave1 = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(wave1.mode(), RgFilterMode::RowFilter);

        p0.add_output_rows(100);
        p0.finish(50_000);
        p2.add_output_rows(100);
        p2.finish(50_000);
        p3.add_output_rows(100);
        p3.finish(70_000);
        assert!(ctx.is_observed_high_pruning());

        for _ in 0..4 {
            assert_eq!(
                ctx.assign_rg(true, false, 40, 1000).mode(),
                RgFilterMode::RowFilter
            );
        }

        // Reprobe #1 with high pruning (10% surviving = 90% pruned): a 15% lower
        // BulkDecode sample (85k vs 100k) must NOT flip away from RowFilter.
        let mut r0 = ctx.assign_rg(true, false, 40, 1000); // BulkDecode challenger
        let mut r1 = ctx.assign_rg(true, false, 40, 1000); // RowFilter incumbent
        assert_eq!(r0.mode(), RgFilterMode::BulkDecode);
        assert_eq!(r1.mode(), RgFilterMode::RowFilter);
        r0.add_output_rows(100);
        r1.add_output_rows(100);
        r0.finish(85_000);
        r1.finish(100_000);

        for _ in 0..4 {
            assert_eq!(
                ctx.assign_rg(true, false, 40, 1000).mode(),
                RgFilterMode::RowFilter
            );
        }

        // Reprobe #2 when selectivity rises to 95% passing: a 10% faster BulkDecode
        // sample (90k vs 100k) cleanly switches RowFilter -> BulkDecode and clears
        // the observed high-pruning flag.
        let mut r2 = ctx.assign_rg(true, false, 40, 1000);
        let mut r3 = ctx.assign_rg(true, false, 40, 1000);
        assert_eq!(r2.mode(), RgFilterMode::BulkDecode);
        assert_eq!(r3.mode(), RgFilterMode::RowFilter);
        r2.add_output_rows(950);
        r3.add_output_rows(950);
        r2.finish(90_000);
        r3.finish(100_000);
        assert!(!ctx.is_observed_high_pruning());

        assert_eq!(
            ctx.assign_rg(true, false, 40, 1000).mode(),
            RgFilterMode::BulkDecode
        );

        // Partial selectivity reporting must never bias reprobe hysteresis: when
        // `track_output_selectivity` is false (e.g. dynamic-join or inexact-wrapper
        // scans), reader-side empty RGs must not trigger the 25% high-pruning margin.
        let m_untracked = ExecutionPlanMetricsSet::new();
        let ctx_untracked = Arc::new(AdaptiveRowFilterContext::new(
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::Adaptive,
                probe_rgs_per_mode: 1,
                reprobe_interval: 2,
                test_mode_costs_ns_per_row: None,
            },
            1,
            true,
            None,
            None,
            &m_untracked,
        ));
        let mut u0 = ctx_untracked.assign_rg(true, false, 40, 1000);
        let u1 = ctx_untracked.assign_rg(true, false, 40, 1000);
        u0.record_zero_output_rows_if_tracked();
        u0.finish(50_000);
        u1.finish(70_000);
        assert!(!ctx_untracked.is_observed_high_pruning());
        for _ in 0..2 {
            assert_eq!(
                ctx_untracked.assign_rg(true, false, 40, 1000).mode(),
                RgFilterMode::RowFilter
            );
        }
        // Even if only 1 of the 2 reprobe samples reports 0 output rows, the
        // window is incomplete so standard 5% hysteresis applies (85k < 95k -> BulkDecode).
        let u2 = ctx_untracked.assign_rg(true, false, 40, 1000); // BulkDecode
        let mut u3 = ctx_untracked.assign_rg(true, false, 40, 1000); // RowFilter
        u3.add_output_rows(0);
        u2.finish(85_000);
        u3.finish(100_000);
        assert_eq!(
            ctx_untracked.assign_rg(true, false, 40, 1000).mode(),
            RgFilterMode::BulkDecode
        );
    }

    #[test]
    fn row_filter_plan_orders_cheaper_predicates_before_like_and_not_like() {
        use crate::row_filter::prebuild_row_filter_candidates_with_grouping;
        use datafusion_common::ScalarValue;
        use datafusion_expr::Operator;
        use datafusion_physical_expr::expressions::{
            BinaryExpr, Column, LikeExpr, Literal,
        };

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("search_phrase", DataType::Utf8, false),
            Field::new("title", DataType::Utf8, false),
            Field::new("url", DataType::Utf8, false),
        ]));
        let n = 512usize;
        // Make `url` repetitive (smallest compressed bytes) and `title` larger
        // than `url` (matching ClickBench `hits` where `Title` is ~3x larger
        // than `URL`), verifying that cost tiers place:
        //   Tier 0 (`id > 0`) -> Tier 1 (`search_phrase <> ''`)
        //   -> Tier 2 (`title LIKE`) -> Tier 3 (`url NOT LIKE`).
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(
                    (0..n).map(|i| (i as i64).wrapping_mul(6364136223846793005)),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..n).map(|i| format!("unique_search_phrase_value_{i:06}")),
                )),
                Arc::new(StringArray::from_iter_values((0..n).map(|i| {
                    format!("Unique Wide Page Title Value {i:06} extra text")
                }))),
                Arc::new(StringArray::from_iter_values(
                    (0..n).map(|_| "https://same.url/"),
                )),
            ],
        )
        .unwrap();
        let data = write_parquet_bytes(&batch, WriterProperties::builder().build());
        let meta = load_metadata(&data, false);

        let pred_title_like: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
            false,
            false,
            Arc::new(Column::new("title", 2)),
            Arc::new(Literal::new(ScalarValue::Utf8(Some(
                "%Google%".to_string(),
            )))),
        ));
        let pred_url_not_like: Arc<dyn PhysicalExpr> = Arc::new(LikeExpr::new(
            true,
            false,
            Arc::new(Column::new("url", 3)),
            Arc::new(Literal::new(ScalarValue::Utf8(Some(
                "%.google.%".to_string(),
            )))),
        ));
        let pred_sp_ne: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("search_phrase", 1)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Utf8(Some(String::new())))),
        ));
        let pred_id_gt: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("id", 0)),
            Operator::Gt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(0)))),
        ));

        let combined: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(BinaryExpr::new(
                pred_url_not_like,
                Operator::And,
                pred_title_like,
            )),
            Operator::And,
            Arc::new(BinaryExpr::new(pred_sp_ne, Operator::And, pred_id_gt)),
        ));
        let analyzer: ConjunctAnalyzer = Arc::new(|expr, _schema| {
            if let Some(like) = expr.downcast_ref::<LikeExpr>() {
                (true, if like.negated() { 240 } else { 200 })
            } else if let Some(bin) = expr.downcast_ref::<BinaryExpr>() {
                let cost = match bin.op() {
                    Operator::NotEq => 60,
                    Operator::Gt => 8,
                    _ => 50,
                };
                (true, cost)
            } else {
                (true, 100)
            }
        });
        let candidates = prebuild_row_filter_candidates_with_grouping(
            &combined,
            &schema,
            meta.metadata(),
            true,
            None,
            Some(&analyzer),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(candidates.len(), 4);
        // Verify test setup: `title` really is smaller in compressed bytes than `id` and `search_phrase`.
        let by_col = |name: &str| {
            candidates
                .iter()
                .position(|c| c.projected_schema().field(0).name() == name)
                .unwrap()
        };
        let id_idx = by_col("id");
        let sp_idx = by_col("search_phrase");
        let title_idx = by_col("title");
        let url_idx = by_col("url");
        assert!(
            candidates[url_idx].required_bytes() < candidates[title_idx].required_bytes()
        );
        assert!(
            candidates[url_idx].required_bytes() < candidates[sp_idx].required_bytes()
        );

        let FileRowFilterPlan::Adaptive { initial_order, .. } =
            build_file_row_filter_plan(&candidates, Some(&analyzer))
        else {
            panic!("expected adaptive RowFilter plan");
        };
        assert_eq!(
            initial_order,
            vec![id_idx, sp_idx, title_idx, url_idx],
            "expected id > 0 (tier 0) -> search_phrase <> '' (tier 1) -> title LIKE (tier 2) -> url NOT LIKE (tier 3)"
        );
    }

    #[test]
    fn adaptive_split_config_and_effective_target_sizing() {
        let single = ParquetSplitConfig::adaptive(1);
        assert!(!single.enabled, "single worker must not auto-split");

        let four = ParquetSplitConfig::adaptive(4);
        assert!(four.enabled);
        assert_eq!(four.max_surviving_row_groups, Some(3));
        assert_eq!(four.target_slices_per_rg, Some(16));
        assert!(four.allow_unindexed);
        // <= 256 Ki rows stays below threshold
        assert!((1 << 18) < four.min_row_group_rows);
        // 1M rows, 1 surviving RG on 4 workers -> target clamped to 128 Ki -> ~8 slices
        assert_eq!(
            four.effective_target_slice_rows_for_rgs(1_000_000, 1),
            1 << 17
        );

        let sixteen = ParquetSplitConfig::adaptive(16);
        assert_eq!(sixteen.max_surviving_row_groups, Some(12));
        assert_eq!(sixteen.target_slices_per_rg, Some(64));
        // 8 surviving RGs x 2M rows on 16 workers -> ceil(64 / 8) = 8 slices/RG
        // (250K rows/slice, ~64 total morsels = 4 * workers, not 512 morsels!).
        assert_eq!(
            sixteen.effective_target_slice_rows_for_rgs(2_000_000, 8),
            250_000
        );

        let thirty = ParquetSplitConfig::adaptive(30);
        assert!(thirty.enabled);
        assert_eq!(thirty.max_surviving_row_groups, Some(22));
        assert_eq!(thirty.target_slices_per_rg, Some(120));
        // 25.6M rows, 1 surviving RG on 30 workers -> 25.6M / 120 = 213,334 rows/slice
        let target_tsbs_one = thirty.effective_target_slice_rows_for_rgs(25_600_000, 1);
        assert_eq!(target_tsbs_one, 25_600_000usize.div_ceil(120));
        // 25.6M rows, 2 surviving RGs on 30 workers -> ceil(120 / 2) = 60 slices/RG (~427K rows/slice)
        let target_tsbs_two = thirty.effective_target_slice_rows_for_rgs(25_600_000, 2);
        assert_eq!(target_tsbs_two, 25_600_000usize.div_ceil(60));
        // 100M rows, 1 surviving RG on 30 workers -> scaled up to ~833K rows/slice
        assert_eq!(
            thirty.effective_target_slice_rows_for_rgs(100_000_000, 1),
            100_000_000usize.div_ceil(120)
        );
        assert!(thirty.split_two_phase_filter);
        assert!(!thirty.prefer_bulk_decode_narrow_split);
        assert_eq!(thirty.two_phase_min_row_group_rows, None);
        assert_eq!(thirty.two_phase_min_slice_rows, None);

        // Remote store policy: enables both Case A (narrow BulkDecode split) and
        // Case B (coarse >= 512 Ki two-phase split for >= 1M-row RGs).
        let remote16 = ParquetSplitConfig::adaptive_for_store(16, false);
        assert!(remote16.enabled);
        assert!(remote16.split_two_phase_filter);
        assert!(remote16.prefer_bulk_decode_narrow_split);
        assert_eq!(
            remote16.two_phase_min_row_group_rows,
            Some(DEFAULT_REMOTE_TWO_PHASE_MIN_ROW_GROUP_ROWS)
        );
        assert_eq!(
            remote16.two_phase_min_slice_rows,
            Some(DEFAULT_REMOTE_TWO_PHASE_MIN_SLICE_ROWS)
        );
        assert_eq!(remote16.two_phase_target_slices_per_rg, Some(32));
        let remote16_two_phase = remote16.for_two_phase_filter();
        assert_eq!(
            remote16_two_phase.min_row_group_rows,
            DEFAULT_REMOTE_TWO_PHASE_MIN_ROW_GROUP_ROWS
        );
        assert_eq!(
            remote16_two_phase.target_slice_rows,
            DEFAULT_REMOTE_TWO_PHASE_MIN_SLICE_ROWS
        );
        assert_eq!(remote16_two_phase.target_slices_per_rg, Some(32));
        assert!(remote16_two_phase.max_slice_compressed_bytes >= 64 << 20);
        // 2M rows, 1 RG -> coarse 512 Ki slices (~4 slices, not 16)
        assert_eq!(
            remote16_two_phase.effective_target_slice_rows_for_rgs(2_000_000, 1),
            1 << 19
        );
        // 25.6M rows, 1 RG on 16 workers -> 25.6M / 32 = 800K rows/slice
        assert_eq!(
            remote16_two_phase.effective_target_slice_rows_for_rgs(25_600_000, 1),
            800_000
        );
    }

    #[test]
    fn narrow_fixed_width_phase2_payload_classification() {
        use datafusion_common::ScalarValue;
        use datafusion_expr::Operator;
        use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};

        let schema = Arc::new(Schema::new(vec![
            Field::new("ts", DataType::Int64, false),
            Field::new("u1", DataType::Float64, false),
            Field::new("u2", DataType::Float64, false),
            Field::new("u3", DataType::Float64, false),
            Field::new("u4", DataType::Float64, false),
            Field::new("u5", DataType::Float64, false),
            Field::new("title", DataType::Utf8, false),
        ]));
        let n = 64usize;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from_iter_values(0..n as i64)),
                Arc::new(arrow::array::Float64Array::from_iter_values(
                    (0..n).map(|i| i as f64),
                )),
                Arc::new(arrow::array::Float64Array::from_iter_values(
                    (0..n).map(|i| (i * 2) as f64),
                )),
                Arc::new(arrow::array::Float64Array::from_iter_values(
                    (0..n).map(|i| (i * 3) as f64),
                )),
                Arc::new(arrow::array::Float64Array::from_iter_values(
                    (0..n).map(|i| (i * 4) as f64),
                )),
                Arc::new(arrow::array::Float64Array::from_iter_values(
                    (0..n).map(|i| (i * 5) as f64),
                )),
                Arc::new(StringArray::from_iter_values(
                    (0..n).map(|i| format!("wide-title-value-{i:04}")),
                )),
            ],
        )
        .unwrap();
        let data = write_parquet_bytes(&batch, WriterProperties::builder().build());
        let meta = load_metadata(&data, false);
        let parquet_schema = meta.metadata().file_metadata().schema_descr();

        let ts_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("ts", 0)),
            Operator::Lt,
            Arc::new(Literal::new(ScalarValue::Int64(Some(32)))),
        ));
        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetFileMetrics::new(0, "narrow_test.parquet", &metrics);
        let rf_single = RowFilterContext::try_new(
            &ts_pred,
            &schema,
            meta.metadata(),
            false,
            file_metrics.clone(),
            None,
            true,
            None,
            None,
            None,
        )
        .unwrap();

        // 1. Narrow fixed-width payload (ts + u1 = 8B non-pred) -> true (Case A)
        let proj_narrow = parquet::arrow::ProjectionMask::leaves(parquet_schema, [0, 1]);
        assert!(is_narrow_fixed_width_phase2_payload(
            meta.metadata(),
            0,
            &proj_narrow,
            &rf_single,
        ));

        // 2. Predicate-only (0 non-pred leaves) -> false (handled by fast-path)
        let proj_pred_only = parquet::arrow::ProjectionMask::leaves(parquet_schema, [0]);
        assert!(!is_narrow_fixed_width_phase2_payload(
            meta.metadata(),
            0,
            &proj_pred_only,
            &rf_single,
        ));

        // 3. Variable-length string payload (ts + title) -> false (Case B)
        let proj_string = parquet::arrow::ProjectionMask::leaves(parquet_schema, [0, 6]);
        assert!(!is_narrow_fixed_width_phase2_payload(
            meta.metadata(),
            0,
            &proj_string,
            &rf_single,
        ));

        // 4. Wide fixed-width payload (5 x 8B = 40B > 32B) -> false (Case B)
        let proj_wide_fixed =
            parquet::arrow::ProjectionMask::leaves(parquet_schema, [0, 1, 2, 3, 4, 5]);
        assert!(!is_narrow_fixed_width_phase2_payload(
            meta.metadata(),
            0,
            &proj_wide_fixed,
            &rf_single,
        ));

        // 5. Multi-predicate with varlen second predicate (ts < 32 AND title <> '') -> false
        let title_pred: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::new(Column::new("title", 6)),
            Operator::NotEq,
            Arc::new(Literal::new(ScalarValue::Utf8(Some(String::new())))),
        ));
        let multi_pred: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(ts_pred, Operator::And, title_pred));
        let rf_multi_varlen = RowFilterContext::try_new(
            &multi_pred,
            &schema,
            meta.metadata(),
            false,
            file_metrics,
            None,
            true,
            None,
            None,
            None,
        )
        .unwrap();
        assert!(!is_narrow_fixed_width_phase2_payload(
            meta.metadata(),
            0,
            &proj_narrow,
            &rf_multi_varlen,
        ));
    }

    #[tokio::test]
    async fn split_gate_adaptive_threshold_wave_settlement_and_abort() {
        // Case 1: 12 files on 8 workers (threshold=6), first 4 files: 3 pruned,
        // 1 surviving -> projected = 1 + ceil(8 * 1/4) = 3 < 6 -> splits.
        let info = ParquetSplitScanInfo::new(8, 12, 4, true, false, true);
        let cfg = ParquetSplitConfig::adaptive(8);
        let ctx = Arc::new(SplitContext::new_with_scan_info(
            cfg,
            Some(&info),
            None,
            ExecutionPlanMetricsSet::new(),
        ));
        assert!(ctx.needs_wave_wait(true));
        assert!(!ctx.needs_wave_wait(false));
        let waiter = {
            let ctx = Arc::clone(&ctx);
            SpawnedTask::spawn(async move {
                ctx.wait_wave_settled().await;
            })
        };
        // First 4 files: 3 pruned, 1 surviving -> projected = 1 + ceil(8 * 1/4) = 3 < 8
        ctx.record_file_pruned(0);
        ctx.record_file_pruned(0);
        ctx.record_file_pruned(1);
        ctx.record_file_pruned(0);
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("wave waiter timed out")
            .unwrap();
        assert!(ctx.should_split_scan());

        // Case 2: 8 files on 4 workers (threshold=8), no predicate -> never waits, never splits.
        let info_many = ParquetSplitScanInfo::new(4, 8, 4, false, false, true);
        let ctx_many = SplitContext::new_with_scan_info(
            ParquetSplitConfig::adaptive(4),
            Some(&info_many),
            None,
            ExecutionPlanMetricsSet::new(),
        );
        assert!(!ctx_many.needs_wave_wait(true));
        assert!(!ctx_many.should_split_scan());

        // Case 3: 8 files on 4 workers with predicate matching all files -> does not split.
        let info_match = ParquetSplitScanInfo::new(4, 8, 4, true, false, true);
        let ctx_match = SplitContext::new_with_scan_info(
            ParquetSplitConfig::adaptive(4),
            Some(&info_match),
            None,
            ExecutionPlanMetricsSet::new(),
        );
        for _ in 0..4 {
            ctx_match.record_file_pruned(1);
        }
        assert!(!ctx_match.needs_wave_wait(true));
        assert!(!ctx_match.should_split_scan());

        // Case 4: Lane abort wakes wave waiter immediately without deadlock.
        let info_abort = ParquetSplitScanInfo::new(4, 4, 4, true, false, true);
        let ctx_abort = Arc::new(SplitContext::new_with_scan_info(
            ParquetSplitConfig::adaptive(4),
            Some(&info_abort),
            None,
            ExecutionPlanMetricsSet::new(),
        ));
        ctx_abort.record_file_pruned(1);
        assert!(ctx_abort.needs_wave_wait(true));
        let waiter = {
            let ctx = Arc::clone(&ctx_abort);
            SpawnedTask::spawn(async move {
                ctx.wait_wave_settled().await;
            })
        };
        info_abort.notify_lane_abort();
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("aborted wave waiter timed out")
            .unwrap();

        // Case 5: Wrapper-skipped file causes sibling lane to exit cleanly
        // without calling `record_file_pruned` -> waiting lane settles
        // immediately via `notify_lane_exit` and still splits!
        let info_skip = ParquetSplitScanInfo::new(4, 10, 2, true, false, true);
        let ctx_skip = Arc::new(SplitContext::new_with_scan_info(
            ParquetSplitConfig::adaptive(4),
            Some(&info_skip),
            None,
            ExecutionPlanMetricsSet::new(),
        ));
        ctx_skip.record_file_pruned(1);
        assert!(ctx_skip.needs_wave_wait(true));
        let waiter = {
            let ctx = Arc::clone(&ctx_skip);
            SpawnedTask::spawn(async move {
                ctx.wait_wave_settled().await;
            })
        };
        info_skip.notify_lane_exit();
        tokio::time::timeout(Duration::from_secs(2), waiter)
            .await
            .expect("wrapper-skip wave waiter timed out")
            .unwrap();
        assert!(
            ctx_skip.should_split_scan(),
            "settled lane after wrapper-skipped files must still split when surviving_rgs < threshold"
        );
    }

    #[tokio::test]
    async fn unindexed_allow_unindexed_splits_and_fetches_chunk_once() {
        let n = 2400usize;
        let ids = Arc::new(Int64Array::from_iter_values(0..n as i64));
        let labels = Arc::new(StringArray::from_iter_values(
            (0..n).map(|i| format!("host_{}", i % 17)),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("host", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(schema, vec![ids, labels]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_write_batch_size(64)
            .set_data_page_row_count_limit(128)
            .set_data_page_size_limit(512)
            .set_statistics_enabled(EnabledStatistics::Chunk)
            .set_offset_index_disabled(true)
            .build();
        let data = write_parquet_bytes(&batch, props);

        let reader_metadata = load_metadata(&data, false);
        assert!(reader_metadata.metadata().offset_index().is_none());

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            allow_unindexed: true,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let recorder = RecordingReader::new(data.clone());

        let file_schema = Arc::clone(reader_metadata.schema());
        let projection_exprs = ProjectionExprs::from_indices(&[0, 1], &file_schema);
        let projection = Arc::new(
            DecoderProjection::try_new(
                &projection_exprs,
                &file_schema,
                reader_metadata.parquet_schema(),
                &file_schema,
                None,
            )
            .unwrap(),
        );
        let rg_bytes = reader_metadata.metadata().row_group(0).compressed_size() as u64;
        let planner = Box::new(
            BufferedReaders::try_split_plain(SplitPlainBufferedReadersConfig {
                pending: vec![(
                    RowGroupSelection::new(0, None),
                    RgPlanEntry {
                        rg_index: 0,
                        bytes: rg_bytes,
                        fully_matched: false,
                    },
                )],
                reader_metadata,
                projection,
                batch_size: 64,
                force_filter_selections: false,
                enable_page_index: false,
                arrow_reader_metrics: ArrowReaderMetrics::enabled(),
                file_name: Arc::from("unindexed.parquet"),
                baseline: BaselineMetrics::new(&metrics, 0),
                byte_progress: ByteProgress::new(
                    rg_bytes,
                    MetricBuilder::new(&metrics).counter("bytes_processed", 0),
                ),
                reader: Box::new(recorder.clone()),
                split_context: Arc::clone(&split_ctx),
                row_group_pruner: None,
                row_groups_pruned_dynamic: Count::new(),
            })
            .unwrap_or_else(|_| {
                panic!("unindexed RG must split when allow_unindexed=true")
            }),
        );

        let (batches, morsels) = drive_planner_collect(planner).await.unwrap();
        assert_eq!(morsels, 6, "expected 2400/400 = 6 uniform slices");
        let mut seen_ids = Vec::with_capacity(n);
        for b in &batches {
            let id_arr = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let host_arr = b.column(1).as_any().downcast_ref::<StringArray>().unwrap();
            for row in 0..b.num_rows() {
                let id = id_arr.value(row);
                seen_ids.push(id);
                assert_eq!(host_arr.value(row), format!("host_{}", id % 17));
            }
        }
        assert_eq!(seen_ids, (0..n as i64).collect::<Vec<_>>());

        // Each column chunk is fetched exactly ONCE and shared across all 6 slices!
        let mut recorded = recorder.recorded_ranges();
        recorded.sort_unstable_by_key(|r| (r.start, r.end));
        for win in recorded.windows(2) {
            assert!(
                win[0].end <= win[1].start,
                "duplicate/overlapping read on unindexed split: {:?} and {:?}",
                win[0],
                win[1]
            );
        }
        assert_eq!(
            recorder.calls.load(Ordering::SeqCst),
            1,
            "expected all chunks fetched in 1 call on slice 0 and reused across slices 1..5"
        );
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn split_plain_prefetch_rg_ranges_fetches_entire_indexed_rg_in_one_call() {
        let n = 2400usize;
        let (data, _schema) = build_indexed_dict_fixture(n);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            prefetch_rg_ranges: true,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let recorder = RecordingReader::new(data.clone());
        let planner = make_split_plain_planner(
            &data,
            recorder.clone(),
            &[0, 1],
            Arc::clone(&split_ctx),
            &metrics,
        );

        let (batches, morsels) = drive_planner_collect(planner).await.unwrap();
        assert!(
            morsels >= 4,
            "expected multiple split slices, got {morsels}"
        );
        assert_eq!(
            recorder.calls.load(Ordering::SeqCst),
            1,
            "prefetch_rg_ranges must batch all slices of an indexed RG into 1 get_byte_ranges call"
        );
        let mut recorded = recorder.recorded_ranges();
        recorded.sort_unstable_by_key(|r| (r.start, r.end));
        for win in recorded.windows(2) {
            assert!(
                win[0].end <= win[1].start,
                "duplicate/overlapping storage read: {:?} and {:?}",
                win[0],
                win[1]
            );
        }
        let mut ids = Vec::with_capacity(n);
        for b in &batches {
            let id_arr = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let dict_arr = b.column(1).as_any().downcast_ref::<Int32Array>().unwrap();
            for row in 0..b.num_rows() {
                let id = id_arr.value(row);
                ids.push(id);
                if id % 13 == 0 {
                    assert!(dict_arr.is_null(row));
                } else {
                    assert_eq!(dict_arr.value(row), (id % 7) as i32);
                }
            }
        }
        assert_eq!(ids, (0..n as i64).collect::<Vec<_>>());
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(split_ctx.budget.admitted_frontier_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn merging_reader_range_broker_prefetch_live_allocations_bounded_by_budget() {
        let n = 2400usize;
        let (data, _) = build_indexed_dict_fixture(n);
        let reader_metadata = load_metadata(&data, true);
        let file_schema = Arc::clone(reader_metadata.schema());
        let proj_indices = [0usize, 1];
        let output_schema = Arc::new(file_schema.project(&proj_indices).unwrap());
        let projection_exprs = ProjectionExprs::from_indices(&proj_indices, &file_schema);
        let projection = Arc::new(
            DecoderProjection::try_new(
                &projection_exprs,
                &file_schema,
                reader_metadata.parquet_schema(),
                &output_schema,
                None,
            )
            .unwrap(),
        );
        let rg_bytes = reader_metadata.metadata().row_group(0).compressed_size() as u64;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            prefetch_rg_ranges: true,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let merging = MergingAllocReader::new(data.clone());
        let pending = vec![(
            RowGroupSelection::new(0, None),
            RgPlanEntry {
                rg_index: 0,
                bytes: rg_bytes,
                fully_matched: false,
            },
        )];
        let readers = BufferedReaders::try_split_plain(SplitPlainBufferedReadersConfig {
            pending,
            reader_metadata,
            projection,
            batch_size: 64,
            force_filter_selections: false,
            enable_page_index: true,
            arrow_reader_metrics: ArrowReaderMetrics::enabled(),
            file_name: Arc::from("merging_prefetch.parquet"),
            baseline: BaselineMetrics::new(&metrics, 0),
            byte_progress: ByteProgress::new(
                rg_bytes,
                MetricBuilder::new(&metrics).counter("bytes_processed", 0),
            ),
            reader: Box::new(merging.clone()),
            split_context: Arc::clone(&split_ctx),
            row_group_pruner: None,
            row_groups_pruned_dynamic: Count::new(),
        })
        .unwrap_or_else(|_| panic!("expected row group to split"));

        let mut planner: Box<dyn MorselPlanner> = Box::new(readers);
        let mut total_rows = 0usize;
        let mut morsels = 0usize;
        while let Some(mut step) = planner.plan().unwrap() {
            for morsel in step.take_morsels() {
                morsels += 1;
                // Every prefetched range is detached before caching/returning,
                // so the reader's merged backing buffer is never pinned.
                assert_eq!(
                    merging.live_allocated(),
                    0,
                    "while slice {morsels} live: merged store buffer still pinned ({} B vs budget {} B)",
                    merging.live_allocated(),
                    split_ctx.budget.live_bytes()
                );
                assert!(merging.live_allocated() <= split_ctx.budget.live_bytes());
                let mut stream = morsel.into_stream();
                while let Some(batch) = stream.next().await {
                    total_rows += batch.unwrap().num_rows();
                }
                drop(stream);
                assert_eq!(
                    merging.live_allocated(),
                    0,
                    "after slice {morsels} dropped: merged store buffer still pinned"
                );
                assert!(merging.live_allocated() <= split_ctx.budget.live_bytes());
            }
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            planner = if let Some(io) = pending {
                io.await.unwrap()
            } else if let Some(next) = ready.pop() {
                next
            } else {
                break;
            };
        }

        assert!(morsels >= 4);
        assert_eq!(total_rows, n);
        assert!(
            merging.merged_calls.load(Ordering::SeqCst) > 0,
            "test must exercise multi-range merging in MergingAllocReader"
        );
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn merging_reader_async_range_broker_prefetch_live_allocations_bounded_by_budget()
     {
        // Separated ranges (100-byte gaps so `coalesce_adjacent_ranges_bounded`
        // keeps them as single-member requests while `MergingAllocReader` merges
        // them into one backing allocation covering 0..2475).
        let data =
            Bytes::from((0..5000usize).map(|i| (i % 251) as u8).collect::<Vec<_>>());
        let merging = MergingAllocReader::new(data.clone());
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
        let metrics = ExecutionPlanMetricsSet::new();
        let split_ctx = Arc::new(SplitContext::new(
            ParquetSplitConfig {
                enabled: true,
                prefetch_rg_ranges: true,
                ..Default::default()
            },
            Some(Arc::clone(&pool)),
            metrics,
        ));

        let shared_key = (0u64, 375u64);
        let priv0_key = (375u64, 1375u64);
        let priv1_key = (1375u64, 2375u64);
        let counts = HashMap::from([(shared_key, 2usize)]);
        // Column-chunk boundaries keep all three contiguous ranges as
        // single-member requests while MergingAllocReader merges all 2375 bytes
        // into one backing allocation.
        let broker = Arc::new(AsyncRangeBroker::new_with_boundaries(
            counts,
            vec![375, 1375],
            Arc::clone(&split_ctx),
        ));

        let mut reader: Box<dyn AsyncFileReader> = Box::new(merging.clone());
        broker
            .prefetch_ranges(
                &[shared_key, priv0_key, priv1_key],
                "prefetch_test",
                &mut reader,
            )
            .await
            .unwrap();

        assert!(
            merging.merged_calls.load(Ordering::SeqCst) > 0,
            "MergingAllocReader must merge the single-member requests into one allocation"
        );
        // Every shared and private entry is detached, so the merged backing
        // buffer is dropped immediately and never exceeds `budget.live_bytes()`.
        assert_eq!(
            merging.live_allocated(),
            0,
            "prefetched entries must not pin merged store allocation ({} B vs budget {} B)",
            merging.live_allocated(),
            split_ctx.budget.live_bytes()
        );
        assert_eq!(split_ctx.budget.live_bytes(), 2375);
        assert!(merging.live_allocated() <= split_ctx.budget.live_bytes());

        // Resolve slice 0 & slice 1 from the broker with zero additional storage reads.
        let mut tracker0 = Phase2SliceTracker::new(Arc::clone(&broker), vec![shared_key]);
        let mut admitted0: Option<(Phase2BudgetLease, SplitDecodedLease)> = None;
        let views0 = broker
            .resolve_ranges(
                &[0..375, 375..1375],
                &mut tracker0,
                RangeAdmission::Phase1 {
                    phase2_candidates: &[],
                    decoded_estimate: 512,
                    out_leases: &mut admitted0,
                },
                "slice0",
                |_| async { panic!("slice 0 must be served from prefetch cache") },
            )
            .await
            .unwrap();
        assert_eq!(views0[0], data.slice(0..375));
        assert_eq!(views0[1], data.slice(375..1375));
        drop(views0);
        drop(admitted0);
        drop(tracker0);
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 375 + 1000);

        let mut tracker1 = Phase2SliceTracker::new(Arc::clone(&broker), vec![shared_key]);
        let mut admitted1: Option<(Phase2BudgetLease, SplitDecodedLease)> = None;
        let views1 = broker
            .resolve_ranges(
                &[0..375, 1375..2375],
                &mut tracker1,
                RangeAdmission::Phase1 {
                    phase2_candidates: &[],
                    decoded_estimate: 512,
                    out_leases: &mut admitted1,
                },
                "slice1",
                |_| async { panic!("slice 1 must be served from prefetch cache") },
            )
            .await
            .unwrap();
        assert_eq!(views1[0], data.slice(0..375));
        assert_eq!(views1[1], data.slice(1375..2375));
        drop(views1);
        drop(admitted1);
        drop(tracker1);
        assert_eq!(merging.live_allocated(), 0);
        assert_eq!(split_ctx.budget.live_bytes(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    #[tokio::test]
    async fn uncompressed_utf8_view_split_releases_leases_while_batches_retained() {
        use arrow::array::StringViewArray;
        use parquet::basic::Compression;

        let n = 2400usize;
        let ids = Arc::new(Int64Array::from_iter_values(0..n as i64));
        // High-cardinality 64-byte plain strings (non-inline > 12 bytes) written
        // UNCOMPRESSED with dictionary disabled so parquet-rs zero-copy aliases
        // the input page Bytes into Utf8View data_buffers.
        let strings = Arc::new(StringViewArray::from_iter_values(
            (0..n).map(|i| format!("payload_row_{i:08}_{:040}", i * 31 + 7)),
        ));
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("s", DataType::Utf8View, false),
        ]));
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![ids, strings]).unwrap();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(n))
            .set_write_batch_size(64)
            .set_data_page_row_count_limit(128)
            .set_compression(Compression::UNCOMPRESSED)
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let data = write_parquet_bytes(&batch, props);

        let reader_metadata = load_metadata(&data, true);
        let file_schema = Arc::clone(reader_metadata.schema());
        assert_eq!(file_schema.field(1).data_type(), &DataType::Utf8View);
        let projection_exprs = ProjectionExprs::from_indices(&[0, 1], &file_schema);
        let projection = Arc::new(
            DecoderProjection::try_new(
                &projection_exprs,
                &file_schema,
                reader_metadata.parquet_schema(),
                &file_schema,
                None,
            )
            .unwrap(),
        );
        let rg_bytes = reader_metadata.metadata().row_group(0).compressed_size() as u64;
        // Split buffer cap strictly smaller than the whole uncompressed RG so
        // any retained TrackedBytes lease in collected batches would fail!
        let small_cap = (rg_bytes as usize) / 2;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(small_cap * 2));
        let metrics = ExecutionPlanMetricsSet::new();
        let cfg = ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 400,
            split_buffer_cap_bytes: small_cap,
            ..Default::default()
        };
        let split_ctx = Arc::new(SplitContext::new(
            cfg,
            Some(Arc::clone(&pool)),
            metrics.clone(),
        ));
        let planner = Box::new(
            BufferedReaders::try_split_plain(SplitPlainBufferedReadersConfig {
                pending: vec![(
                    RowGroupSelection::new(0, None),
                    RgPlanEntry {
                        rg_index: 0,
                        bytes: rg_bytes,
                        fully_matched: false,
                    },
                )],
                reader_metadata,
                projection,
                batch_size: 128,
                force_filter_selections: false,
                enable_page_index: true,
                arrow_reader_metrics: ArrowReaderMetrics::enabled(),
                file_name: Arc::from("uncompressed_view.parquet"),
                baseline: BaselineMetrics::new(&metrics, 0),
                byte_progress: ByteProgress::new(
                    rg_bytes,
                    MetricBuilder::new(&metrics).counter("bytes_processed", 0),
                ),
                reader: Box::new(RecordingReader::new(data.clone())),
                split_context: Arc::clone(&split_ctx),
                row_group_pruner: None,
                row_groups_pruned_dynamic: Count::new(),
            })
            .unwrap_or_else(|_| panic!("expected uncompressed Utf8View RG to split")),
        );

        let (batches, morsels) = drive_planner_collect(planner).await.unwrap();
        assert!(morsels >= 4);
        // CRITICAL: even while ALL output RecordBatches are still alive in
        // `batches`, SplitBudget::live_bytes and MemoryPool::reserved MUST be 0!
        assert_eq!(
            split_ctx.budget.live_bytes(),
            0,
            "retained Utf8View batches must not pin SplitBufferLease"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "retained Utf8View batches must not pin MemoryPool reservations"
        );
        let mut seen = 0usize;
        for b in &batches {
            let s = b.column(1).as_string_view();
            for row in 0..b.num_rows() {
                assert_eq!(
                    s.value(row),
                    format!("payload_row_{seen:08}_{:040}", seen * 31 + 7)
                );
                seen += 1;
            }
        }
        assert_eq!(seen, n);
    }
}
