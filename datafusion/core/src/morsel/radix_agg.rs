// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Shared radix-partitioned `GROUP BY` buffer, parallel partition finalize,
//! out-of-core partition spilling, recursive radix splitting, and sorted-run
//! skew fallback for `AggregateSink` and `GroupCountSink`.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{ArrayRef, RecordBatch, UInt32Array};
use arrow::compute::{SortOptions, lexsort_to_indices, take_record_batch};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::hash_utils::{RandomState, create_hashes};
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{DataFusionError, Result, exec_datafusion_err, float_semantics};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::spill_file::SpillFile;
use datafusion_physical_expr::expressions::Column;
use datafusion_physical_expr::{LexOrdering, PhysicalSortExpr};
use datafusion_physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet};
use datafusion_physical_plan::sorts::streaming_merge::{
    SortedSpillFile, StreamingMergeBuilder,
};
use futures::StreamExt;
use parking_lot::Mutex;
use tokio::sync::{Notify, mpsc};

use super::metrics::{self, RunMetrics};
use super::radix::{
    DEFAULT_RADIX_BITS, MAX_RADIX_DEPTH, RECURSIVE_RADIX_BITS, RadixChunk, level0_shift,
    next_level_shift, radix_permute_indices, radix_permute_indices_and_hashes,
};
use super::spill::{SpillContext, SyncSpillWriter, spill_batches_async};
use super::{Operator, abort_and_drain, apply_operators};

/// Stay on the unpartitioned `R = 0` fast path while worker-local distinct
/// group count stays at or below this threshold (e.g., TPC-H Q1/Q9/Q12).
pub(super) const RADIX_TRANSITION_GROUPS: usize = 4_096;

/// Flush the worker-local L2 pre-aggregation cache into radix partitions once
/// it reaches this many groups (or `PREAGG_FLUSH_BYTES`).
pub(super) const PREAGG_FLUSH_GROUPS: usize = 16_384;
pub(super) const PREAGG_FLUSH_BYTES: usize = 4 * 1024 * 1024;

/// Minimum batch size for adaptive direct radix scatter so tiny filtered views
/// still accumulate in the worker-local table instead of fragmenting `mem_chunks`.
pub(super) const MIN_DIRECT_SCATTER_ROWS: usize = 1_024;

/// Number of bypassed rows after which adaptive direct radix scatter pauses for
/// one pre-aggregation flush window to re-probe distinct ratio in case input
/// key distribution changed from unique to skewed.
pub(super) const DIRECT_SCATTER_REPROBE_ROWS: usize = 524_288;

/// Conservative upper bound on Phase-2 hash table pre-sizing per partition.
pub(super) const MAX_PHASE2_PRESIZE_ROWS: usize = 4 * 1024 * 1024;

/// Per-partition HyperLogLog sketch precision (`m = 128` registers, 128 bytes
/// per partition = 8 KiB for 64 partitions; ~9.2% standard error). Uses the
/// unused hash bits below the level-0 radix partition bits so Phase-2
/// pre-sizing tracks distinct group count rather than raw row count.
const PART_HLL_P: u32 = 7;
const PART_HLL_M: usize = 1 << PART_HLL_P;
const PART_HLL_MASK: u64 = (PART_HLL_M - 1) as u64;
/// Standard Flajolet HyperLogLog bias constant `0.7213 / (1 + 1.079 / 128) * 128^2`.
const PART_HLL_ALPHA_M_SQ: f64 =
    0.715_270_493_2 * (PART_HLL_M as f64) * (PART_HLL_M as f64);

/// Estimate distinct groups in a partition from its `PART_HLL_M`-register HLL
/// sketch, clamped strictly to `[1, part_rows]` when `part_rows > 0`.
pub(super) fn estimate_hll_distinct(regs: &[u8], part_rows: usize) -> usize {
    if part_rows == 0 || regs.len() != PART_HLL_M {
        return 0;
    }
    let mut sum = 0.0f64;
    let mut zeros = 0usize;
    for &r in regs {
        if r == 0 {
            zeros += 1;
            sum += 1.0;
        } else {
            // Exact IEEE-754 `2^(-r)` for `1 <= r <= 64`.
            sum += f64::from_bits((1023u64 - u64::from(r)) << 52);
        }
    }
    let mut est = PART_HLL_ALPHA_M_SQ / sum;
    if est <= 2.5 * (PART_HLL_M as f64) && zeros > 0 {
        est = (PART_HLL_M as f64) * ((PART_HLL_M as f64) / (zeros as f64)).ln();
    }
    // +10% headroom (~1 standard error) avoids a late final rehash right near
    // hashbrown's 7/8 load factor without over-sizing repeated-key partitions.
    let padded = (est * 1.10).ceil() as usize;
    padded.clamp(1, part_rows)
}

/// Return `true` when `groups / rows >= 0.75` (low pre-aggregation reduction).
#[inline]
pub(super) fn is_low_dedup_ratio(groups: usize, rows: usize) -> bool {
    rows > 0 && groups.saturating_mul(4) >= rows.saturating_mul(3)
}

/// Compute a conservative Phase-2 partition hash table pre-size hint from the
/// estimated distinct group count while respecting `memory_pool` headroom.
pub(super) fn compute_phase2_presize_hint(
    est_distinct: usize,
    worker_count: usize,
    pool: &Arc<dyn MemoryPool>,
) -> usize {
    if est_distinct == 0 {
        return 0;
    }
    let capped = est_distinct.min(MAX_PHASE2_PRESIZE_ROWS);
    match pool.memory_limit() {
        MemoryLimit::Infinite => capped,
        MemoryLimit::Finite(limit) => {
            const EST_BYTES_PER_GROUP: usize = 64;
            let avail = limit.saturating_sub(pool.reserved());
            let worker_budget = avail / worker_count.max(1).saturating_mul(2);
            let affordable = worker_budget / EST_BYTES_PER_GROUP;
            capped.min(affordable)
        }
        MemoryLimit::Unknown => capped.min(65_536),
    }
}

/// Fixed seed shared across all workers and recursive levels for `GROUP BY`
/// radix hashing.
const GROUP_HASH_SEED: u64 = 0x9e37_79b9_7f4a_7c15;

/// Deterministic hash used for `NULL` single-integer group keys.
pub(super) const NULL_GROUP_HASH: u64 = 0x9e37_79b9_7f4a_7c15;

pub(super) fn group_random_state() -> RandomState {
    RandomState::with_seed(GROUP_HASH_SEED)
}

pub(super) fn has_float_group_type(schema: &SchemaRef) -> bool {
    schema.fields().iter().any(|f| {
        matches!(
            f.data_type(),
            DataType::Float16 | DataType::Float32 | DataType::Float64
        )
    })
}

/// Hash group key columns with zero-initialized buffer and `-0.0 -> +0.0` float
/// normalization so equal keys (including `NULL`s and `-0.0`/`+0.0`) always
/// route to the exact same radix partition.
pub(super) fn hash_group_columns(
    cols: &[ArrayRef],
    has_floats: bool,
    hashes: &mut Vec<u64>,
) -> Result<()> {
    let num_rows = cols.first().map_or(0, |c| c.len());
    hashes.resize(num_rows, 0);
    hashes.fill(0);
    if num_rows == 0 {
        return Ok(());
    }
    let state = group_random_state();
    if has_floats {
        let normalized: Vec<ArrayRef> = cols
            .iter()
            .map(|c| {
                if matches!(
                    c.data_type(),
                    DataType::Float16 | DataType::Float32 | DataType::Float64
                ) {
                    float_semantics::normalize(Arc::clone(c))
                } else {
                    Arc::clone(c)
                }
            })
            .collect();
        create_hashes(&normalized, &state, hashes)?;
    } else {
        create_hashes(cols, &state, hashes)?;
    }
    Ok(())
}

/// RAII ticket tracking a worker (or coordinator) that currently holds
/// undrained `RadixPartitionStore::mem_chunks` while a lazy
/// [`SharedRadixAggState`] is attached.
///
/// Created once when `radix` transitions `None -> Some` and dropped as soon as
/// the worker begins draining its `mem_chunks` (or combines/drops them).
pub(super) struct SharedRadixWorkerTicket {
    counter: Arc<AtomicUsize>,
}

impl Drop for SharedRadixWorkerTicket {
    fn drop(&mut self) {
        self.counter.fetch_sub(1, Ordering::Release);
    }
}

/// Outcome of pushing a partial aggregate batch into a worker-local
/// [`RadixPartitionStore`] when a lazy [`SharedRadixAggState`] fallback is
/// available for non-spilling bounded memory pools.
pub(super) enum PushPartialOutcome {
    /// Stored lock-free in `mem_chunks` (or spilled to disk when spilling is enabled).
    Stored,
    /// Non-spilling memory pressure detected (either proactive finite-pool
    /// high-water mark or reactive `ResourcesExhausted` on `try_resize`).
    /// Returns the already-permuted batch and partition ranges so the caller
    /// can activate and drain into `SharedRadixAggState` without re-permuting.
    NeedsSharedRadix {
        permuted: RecordBatch,
        permuted_hashes: Option<Vec<u64>>,
        ranges: Vec<(usize, usize)>,
    },
}

/// Worker-local (and later combined) radix-partitioned store of partial
/// aggregate state batches and spill files.
pub(super) struct RadixPartitionStore {
    pub(super) radix_bits: u32,
    pub(super) shift: u32,
    pub(super) store_hashes: bool,
    pub(super) mem_chunks: Vec<RadixChunk>,
    pub(super) part_non_empty: Vec<bool>,
    pub(super) mem_part_bytes: Vec<usize>,
    pub(super) part_hll: Vec<u8>,
    pub(super) total_mem_bytes: usize,
    pub(super) spill_files: Vec<Vec<Arc<dyn SpillFile>>>,
    pub(super) spilled: bool,
}

impl RadixPartitionStore {
    pub(super) fn new_default() -> Self {
        Self::new(DEFAULT_RADIX_BITS, level0_shift(DEFAULT_RADIX_BITS))
    }

    pub(super) fn new_default_with_hashes() -> Self {
        Self::new_with_hashes(DEFAULT_RADIX_BITS, level0_shift(DEFAULT_RADIX_BITS), true)
    }

    pub(super) fn new(radix_bits: u32, shift: u32) -> Self {
        Self::new_with_hashes(radix_bits, shift, false)
    }

    fn new_with_hashes(radix_bits: u32, shift: u32, store_hashes: bool) -> Self {
        let num_parts = 1usize << radix_bits;
        Self {
            radix_bits,
            shift,
            store_hashes,
            mem_chunks: Vec::new(),
            part_non_empty: vec![false; num_parts],
            mem_part_bytes: vec![0; num_parts],
            part_hll: vec![0u8; num_parts * PART_HLL_M],
            total_mem_bytes: 0,
            spill_files: vec![Vec::new(); num_parts],
            spilled: false,
        }
    }

    fn record_hll(&mut self, hashes: &[u64]) {
        if self.shift <= PART_HLL_P {
            return;
        }
        let num_parts = self.num_partitions();
        debug_assert_eq!(self.part_hll.len(), num_parts * PART_HLL_M);
        let part_mask = (num_parts - 1) as u64;
        let reg_shift = self.shift - PART_HLL_P;
        let rem_shift = 64 - reg_shift;
        // Sentinel bit immediately below the remaining `reg_shift` data bits so
        // `leading_zeros() + 1` stays bounded in `1..=(reg_shift + 1)`.
        let sentinel = 1u64 << (rem_shift - 1);
        for &h in hashes {
            let p = ((h >> self.shift) & part_mask) as usize;
            let reg = ((h >> reg_shift) & PART_HLL_MASK) as usize;
            let rem = (h << rem_shift) | sentinel;
            let rho = (rem.leading_zeros() + 1) as u8;
            let idx = p * PART_HLL_M + reg;
            // SAFETY: `p < num_parts` and `reg < PART_HLL_M`, so `idx < part_hll.len()`.
            let slot = unsafe { self.part_hll.get_unchecked_mut(idx) };
            if rho > *slot {
                *slot = rho;
            }
        }
    }

    pub(super) fn num_partitions(&self) -> usize {
        self.mem_part_bytes.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        !self.spilled
            && self.mem_chunks.is_empty()
            && self.spill_files.iter().all(Vec::is_empty)
    }

    /// Permute a partial-state `RecordBatch` by radix partition in one O(N)
    /// pass and either retain a single [`RadixChunk`] in memory or spill on OOM.
    ///
    /// `extra_bytes` is the caller's other live reservation bytes (e.g. empty
    /// pre-agg table overhead) so `reservation.try_resize` tracks total bytes.
    pub(super) fn push_partial_batch(
        &mut self,
        partial_batch: RecordBatch,
        hashes: &[u64],
        extra_bytes: usize,
        reservation: &MemoryReservation,
        spill: Option<&SpillContext>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let _ = self.push_partial_batch_with_fallback(
            partial_batch,
            hashes,
            extra_bytes,
            reservation,
            spill,
            false,
            |_| false,
            || false,
            tx,
        )?;
        Ok(())
    }

    /// Variant of [`Self::push_partial_batch`] that supports lazy fallback to
    /// [`SharedRadixAggState`] when `spill` is `None` and `has_shared_fallback`
    /// is `true`: if `proactive_shared(batch_bytes)` returns `true` or
    /// `reservation.try_resize` fails with `ResourcesExhausted` (or if
    /// `is_shared_active()` became `true` concurrently during resize), returns
    /// [`PushPartialOutcome::NeedsSharedRadix`] carrying the already-permuted
    /// batch and partition ranges instead of failing or discarding work.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn push_partial_batch_with_fallback(
        &mut self,
        partial_batch: RecordBatch,
        hashes: &[u64],
        extra_bytes: usize,
        reservation: &MemoryReservation,
        spill: Option<&SpillContext>,
        has_shared_fallback: bool,
        proactive_shared: impl FnOnce(usize) -> bool,
        is_shared_active: impl Fn() -> bool,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<PushPartialOutcome> {
        if partial_batch.num_rows() == 0 {
            return Ok(PushPartialOutcome::Stored);
        }
        let in_spill_mode = self.spilled || spill.is_some_and(SpillContext::is_spilled);
        let want_hashes = self.store_hashes && !in_spill_mode;
        let (perm, perm_hashes, ranges) = if want_hashes {
            let (perm, perm_hashes, ranges) =
                radix_permute_indices_and_hashes(hashes, self.shift, self.radix_bits);
            (perm, Some(perm_hashes), ranges)
        } else {
            let (perm, ranges) =
                radix_permute_indices(hashes, self.shift, self.radix_bits);
            (perm, None, ranges)
        };
        let permuted = take_record_batch(&partial_batch, &perm)?;
        drop(partial_batch);

        // If we are already spilling (or trying to grow fails), spill cleanly.
        let hashes_bytes = perm_hashes
            .as_ref()
            .map_or(0, |h| h.capacity().saturating_mul(size_of::<u64>()));
        let batch_bytes =
            get_record_batch_memory_size(&permuted).saturating_add(hashes_bytes);

        if has_shared_fallback && spill.is_none() && proactive_shared(batch_bytes) {
            return Ok(PushPartialOutcome::NeedsSharedRadix {
                permuted,
                permuted_hashes: perm_hashes,
                ranges,
            });
        }

        let prev_bytes = self.total_mem_bytes.saturating_add(extra_bytes);
        let target_bytes = prev_bytes.saturating_add(batch_bytes);

        // Buffer in memory until `try_resize` actually hits the pool ceiling
        // (or buffered bytes reach 16 MiB while in spill mode) so spilled runs
        // write large coalesced partition files instead of 64 tiny files/batch.
        const SPILLED_FLUSH_CAP_BYTES: usize = 16 * 1024 * 1024;
        let mut should_spill = in_spill_mode
            && self.total_mem_bytes.saturating_add(batch_bytes)
                >= SPILLED_FLUSH_CAP_BYTES;
        if !should_spill && let Err(err) = reservation.try_resize(target_bytes) {
            if spill.is_none() {
                if has_shared_fallback
                    && matches!(err, DataFusionError::ResourcesExhausted(_))
                {
                    return Ok(PushPartialOutcome::NeedsSharedRadix {
                        permuted,
                        permuted_hashes: perm_hashes,
                        ranges,
                    });
                }
                return Err(err);
            }
            should_spill = true;
        }
        if !should_spill && has_shared_fallback && spill.is_none() && is_shared_active() {
            // A sibling worker activated SharedRadixAggState concurrently while
            // we were resizing; release the reservation we just grabbed so we do
            // not starve its transition, and route this batch into shared radix.
            reservation.resize(prev_bytes);
            return Ok(PushPartialOutcome::NeedsSharedRadix {
                permuted,
                permuted_hashes: perm_hashes,
                ranges,
            });
        }
        if should_spill {
            drop(perm_hashes);
            let Some(spill_ctx) = spill else {
                return Err(datafusion_common::resources_datafusion_err!(
                    "Morsel radix GROUP BY spill requested without an active SpillContext"
                ));
            };
            self.spilled = true;
            spill_ctx.mark_spilled();
            // Append previously buffered chunks together with the new batch's
            // per-partition slices into the stage-shared partition writers
            // (at most 1 open spill file per partition across all workers!).
            let num_parts = self.num_partitions();
            let writers =
                spill_ctx.get_or_init_partition_writers(num_parts, "MorselGroupBySpill");
            let prev_chunks = std::mem::take(&mut self.mem_chunks);
            for (p, &(offset, len)) in ranges.iter().enumerate() {
                if tx.is_closed() {
                    self.clear_mem_batches();
                    reservation.resize(extra_bytes);
                    return Ok(PushPartialOutcome::Stored);
                }
                let mut to_spill = Vec::new();
                if self.part_non_empty[p] {
                    for c in &prev_chunks {
                        if let Some(s) = c.part_slice(p) {
                            to_spill.push(s);
                        }
                    }
                }
                if len > 0 {
                    to_spill.push(permuted.slice(offset, len));
                }
                if !to_spill.is_empty() {
                    writers.append_batches(p, &to_spill)?;
                }
                self.part_non_empty[p] = false;
                self.mem_part_bytes[p] = 0;
            }
            drop(prev_chunks);
            self.total_mem_bytes = 0;
            drop(permuted);
            reservation.resize(extra_bytes);
            return Ok(PushPartialOutcome::Stored);
        }

        let total_rows = permuted.num_rows().max(1);
        for (p, &(_, len)) in ranges.iter().enumerate() {
            if len > 0 {
                self.part_non_empty[p] = true;
                // Proportional share so releasing individual partitions shrinks
                // the combined reservation smoothly without double-counting.
                let share = batch_bytes.saturating_mul(len) / total_rows;
                self.mem_part_bytes[p] = self.mem_part_bytes[p].saturating_add(share);
            }
        }
        self.record_hll(hashes);
        let chunk = match perm_hashes {
            Some(h) => RadixChunk::from_permuted_with_hashes(permuted, &ranges, h),
            None => RadixChunk::from_permuted(permuted, &ranges),
        };
        self.mem_chunks.push(chunk);
        self.total_mem_bytes = self.total_mem_bytes.saturating_add(batch_bytes);
        Ok(PushPartialOutcome::Stored)
    }

    /// Spill all currently buffered in-memory chunks in this store and reset
    /// `total_mem_bytes` to 0.
    pub(super) fn spill_all_mem(
        &mut self,
        extra_bytes: usize,
        reservation: &MemoryReservation,
        spill: &SpillContext,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        self.spilled = true;
        spill.mark_spilled();
        let num_parts = self.num_partitions();
        let writers =
            spill.get_or_init_partition_writers(num_parts, "MorselGroupBySpill");
        let chunks = std::mem::take(&mut self.mem_chunks);
        for p in 0..num_parts {
            if tx.is_closed() {
                self.clear_mem_batches();
                reservation.resize(extra_bytes);
                return Ok(());
            }
            if self.part_non_empty[p] {
                let batches: Vec<RecordBatch> =
                    chunks.iter().filter_map(|c| c.part_slice(p)).collect();
                if !batches.is_empty() {
                    writers.append_batches(p, &batches)?;
                }
            }
            self.part_non_empty[p] = false;
            self.mem_part_bytes[p] = 0;
        }
        drop(chunks);
        self.total_mem_bytes = 0;
        reservation.resize(extra_bytes);
        Ok(())
    }

    fn clear_mem_batches(&mut self) {
        self.mem_chunks.clear();
        self.part_non_empty.fill(false);
        self.mem_part_bytes.fill(0);
        self.part_hll.fill(0);
        self.total_mem_bytes = 0;
    }

    /// O(`2^R`) lock-free combine: move chunk vectors without hashing or
    /// key comparisons.
    pub(super) fn combine_from(&mut self, mut other: Self) {
        debug_assert_eq!(self.radix_bits, other.radix_bits);
        debug_assert_eq!(self.shift, other.shift);
        self.store_hashes |= other.store_hashes;
        self.spilled |= other.spilled;
        self.total_mem_bytes = self.total_mem_bytes.saturating_add(other.total_mem_bytes);
        self.mem_chunks.append(&mut other.mem_chunks);
        for p in 0..self.num_partitions() {
            self.part_non_empty[p] |= other.part_non_empty[p];
            self.mem_part_bytes[p] =
                self.mem_part_bytes[p].saturating_add(other.mem_part_bytes[p]);
            self.spill_files[p].append(&mut other.spill_files[p]);
        }
        for (dst, &src) in self.part_hll.iter_mut().zip(other.part_hll.iter()) {
            if src > *dst {
                *dst = src;
            }
        }
    }
}

/// Trait implemented by `Grouped`, `DirectGrouped`, and `GroupCount` to plug
/// into the shared parallel radix-finalize and out-of-core spill replay engine.
pub(super) trait RadixGroupMerger: Send + Sync + 'static {
    type Table: Send;

    fn partial_schema(&self) -> &SchemaRef;
    fn num_group_cols(&self) -> usize;
    fn new_table(&self, reservation: MemoryReservation) -> Result<Self::Table>;
    /// Construct a Phase-2 partition table with an estimated distinct-group
    /// capacity hint. Returns `(table, presized)` where `presized` is `true`
    /// only when the memory reservation succeeded and capacity was actually
    /// pre-reserved.
    fn new_table_with_capacity(
        &self,
        reservation: MemoryReservation,
        _estimated_groups: usize,
    ) -> Result<(Self::Table, bool)> {
        Ok((self.new_table(reservation)?, false))
    }
    fn merge_partial_batch(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
    ) -> Result<()>;
    fn merge_partial_slice(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        self.merge_partial_batch(table, &batch.slice(offset, len))
    }
    /// Whether this merger consumes precomputed `u64` hashes via
    /// [`Self::merge_partial_slice_with_hashes`] to avoid recomputing
    /// `foldhash` on group keys.
    fn uses_precomputed_hashes(&self) -> bool {
        false
    }
    /// Like [`Self::merge_partial_slice`], reusing precomputed `u64` hashes
    /// (`hashes.len() == len`) generated with [`group_random_state`].
    fn merge_partial_slice_with_hashes(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
        _hashes: &[u64],
    ) -> Result<()> {
        self.merge_partial_slice(table, batch, offset, len)
    }
    fn hash_partial_batch(
        &self,
        batch: &RecordBatch,
        hashes: &mut Vec<u64>,
    ) -> Result<()>;
    fn table_is_empty(&self, table: &Self::Table) -> bool;
    /// Drain `table` into finalized output `RecordBatch`es of at most
    /// `batch_size` rows (applying `result_operators` and streaming to `tx`).
    fn emit_table<'a>(
        &'a self,
        table: Self::Table,
        result_operators: &'a [Operator],
        batch_size: usize,
        tx: &'a mpsc::Sender<RecordBatch>,
        measurement: Option<&'a RunMetrics>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>>;
}

/// Shared 64-way lock-striped radix partition tables used lazily under memory
/// pressure when disk spilling is disabled (`SpillContext` is `None`).
///
/// Workers start on the lock-free [`RadixPartitionStore::mem_chunks`] path with
/// zero mutex contention. Only when memory pressure occurs (crossing 75% of a
/// finite pool or hitting `ResourcesExhausted`) does a worker activate this
/// shared state, drain its buffered `mem_chunks` chunk-by-chunk (shrinking
/// reservation before growing shared tables), and route subsequent L2 flushes
/// directly into `partitions[p]` in worker-rotated order `(worker_id * 17 + i) % 64`.
///
/// Queries that fit in RAM (including all `UnboundedMemoryPool` queries and
/// in-RAM finite-pool queries) never activate this state and execute Phase 2
/// on the lock-free parallel `finalize_and_emit_radix` path.
pub(super) struct SharedRadixAggState<M: RadixGroupMerger> {
    merger: Arc<M>,
    radix_bits: u32,
    shift: u32,
    partitions: Vec<Mutex<Option<M::Table>>>,
    activated: Arc<AtomicBool>,
    activated_notify: Arc<Notify>,
    unstarted_radix_workers: Arc<AtomicUsize>,
    next_worker_id: AtomicUsize,
    memory_pool: Arc<dyn MemoryPool>,
    consumer_name: &'static str,
}

impl<M: RadixGroupMerger> SharedRadixAggState<M> {
    pub(super) fn new(
        merger: Arc<M>,
        memory_pool: Arc<dyn MemoryPool>,
        consumer_name: &'static str,
    ) -> Self {
        let radix_bits = DEFAULT_RADIX_BITS;
        let shift = level0_shift(radix_bits);
        let num_parts = 1usize << radix_bits;
        Self {
            merger,
            radix_bits,
            shift,
            partitions: (0..num_parts).map(|_| Mutex::new(None)).collect(),
            activated: Arc::new(AtomicBool::new(false)),
            activated_notify: Arc::new(Notify::new()),
            unstarted_radix_workers: Arc::new(AtomicUsize::new(0)),
            next_worker_id: AtomicUsize::new(0),
            memory_pool,
            consumer_name,
        }
    }

    pub(super) fn register_radix_worker(&self) -> SharedRadixWorkerTicket {
        self.unstarted_radix_workers.fetch_add(1, Ordering::AcqRel);
        SharedRadixWorkerTicket {
            counter: Arc::clone(&self.unstarted_radix_workers),
        }
    }

    #[inline]
    pub(super) fn is_activated(&self) -> bool {
        self.activated.load(Ordering::Acquire)
    }

    /// Lazily activate shared lock-striped deduplication and wake any
    /// coordinator holding earlier workers' buffered `mem_chunks`.
    #[inline]
    pub(super) fn activate(&self) {
        if !self.activated.swap(true, Ordering::AcqRel) {
            self.activated_notify.notify_waiters();
        }
    }

    pub(super) fn activated_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.activated)
    }

    pub(super) fn activated_notify(&self) -> (Arc<AtomicBool>, Arc<Notify>) {
        (
            Arc::clone(&self.activated),
            Arc::clone(&self.activated_notify),
        )
    }

    /// Returns `true` if workers may retain worker-local pre-agg hash table
    /// capacity across `flush_to_radix` calls without risking starving a
    /// reactive `mem_chunks -> SharedRadixAggState` transition.
    #[inline]
    pub(super) fn allow_keep_preagg_capacity(&self, retained_bytes: usize) -> bool {
        if self.is_activated() {
            return false;
        }
        match self.memory_pool.memory_limit() {
            MemoryLimit::Infinite => true,
            MemoryLimit::Finite(limit) if limit > 0 => {
                let half = limit / 2;
                self.memory_pool.reserved().saturating_add(retained_bytes) < half
            }
            MemoryLimit::Unknown | MemoryLimit::Finite(_) => false,
        }
    }

    /// Returns `true` if shared radix deduplication is already active or if
    /// adding `incoming_bytes` would cross the 75% high-water mark of a finite
    /// memory pool (leaving 25% headroom for concurrent workers to transition
    /// cleanly without spuriously tripping `ResourcesExhausted`).
    ///
    /// Always returns `false` on `MemoryLimit::Infinite` and `MemoryLimit::Unknown`
    /// (the latter falls back reactively on `ResourcesExhausted`).
    #[inline]
    pub(super) fn should_activate_for_pressure(&self, incoming_bytes: usize) -> bool {
        if self.is_activated() {
            return true;
        }
        match self.memory_pool.memory_limit() {
            MemoryLimit::Finite(limit) if limit > 0 => {
                let threshold = limit - (limit / 4);
                self.memory_pool.reserved().saturating_add(incoming_bytes) >= threshold
            }
            MemoryLimit::Infinite | MemoryLimit::Unknown | MemoryLimit::Finite(_) => {
                false
            }
        }
    }

    #[inline]
    pub(super) fn next_worker_id(&self) -> usize {
        self.next_worker_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Wait briefly if sibling workers still hold undrained `mem_chunks` and
    /// the memory pool lacks headroom for the next partition table growth.
    ///
    /// Fast path (once all workers have started draining): single atomic load,
    /// zero allocations, zero waiting.
    fn wait_for_transition_headroom(
        &self,
        est_bytes: usize,
        tx: &mpsc::Sender<RecordBatch>,
    ) {
        if self.unstarted_radix_workers.load(Ordering::Acquire) == 0 {
            return;
        }
        let probe = MemoryConsumer::new(self.consumer_name)
            .with_can_spill(false)
            .register(&self.memory_pool);
        if probe.try_grow(est_bytes).is_ok() {
            return;
        }
        // Pool is tight while sibling workers still have undrained mem_chunks
        // (e.g. reactive OOM activation on a MemoryLimit::Unknown pool). Yield
        // briefly so sibling workers finish their current batch and drain.
        for _ in 0..250 {
            if tx.is_closed()
                || self.unstarted_radix_workers.load(Ordering::Acquire) == 0
                || probe.try_grow(est_bytes).is_ok()
            {
                return;
            }
            std::thread::sleep(std::time::Duration::from_micros(200));
        }
    }

    fn merge_slice_into_partition(
        &self,
        p: usize,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
        hashes: Option<&[u64]>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if self.unstarted_radix_workers.load(Ordering::Acquire) > 0 {
            let est = len.saturating_mul(64).max(16 * 1024);
            self.wait_for_transition_headroom(est, tx);
        }
        let mut guard = self.partitions[p].lock();
        let table = match guard.as_mut() {
            Some(table) => table,
            None => {
                let res = MemoryConsumer::new(self.consumer_name)
                    .with_can_spill(false)
                    .register(&self.memory_pool);
                guard.insert(self.merger.new_table(res)?)
            }
        };
        if let Some(hashes) = hashes {
            self.merger
                .merge_partial_slice_with_hashes(table, batch, offset, len, hashes)
        } else {
            self.merger.merge_partial_slice(table, batch, offset, len)
        }
    }

    /// Permute a flushed partial-state batch into 64 radix slices and merge
    /// each non-empty slice directly into its lock-striped shared partition
    /// table in worker-rotated order, dropping the temporary batch immediately.
    pub(super) fn push_partial_batch(
        &self,
        partial_batch: RecordBatch,
        hashes: &[u64],
        worker_id: usize,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if partial_batch.num_rows() == 0 || tx.is_closed() {
            return Ok(());
        }
        if self.merger.uses_precomputed_hashes() {
            let (perm, perm_hashes, ranges) =
                radix_permute_indices_and_hashes(hashes, self.shift, self.radix_bits);
            let permuted = take_record_batch(&partial_batch, &perm)?;
            drop(partial_batch);
            self.push_permuted_batch(permuted, Some(&perm_hashes), &ranges, worker_id, tx)
        } else {
            let (perm, ranges) =
                radix_permute_indices(hashes, self.shift, self.radix_bits);
            let permuted = take_record_batch(&partial_batch, &perm)?;
            drop(partial_batch);
            self.push_permuted_batch(permuted, None, &ranges, worker_id, tx)
        }
    }

    /// Merge an already-permuted batch with its radix partition `ranges`
    /// directly into the 64 lock-striped shared partition tables in
    /// worker-rotated order, dropping the batch immediately afterwards.
    pub(super) fn push_permuted_batch(
        &self,
        permuted: RecordBatch,
        permuted_hashes: Option<&[u64]>,
        ranges: &[(usize, usize)],
        worker_id: usize,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if permuted.num_rows() == 0 || tx.is_closed() {
            return Ok(());
        }
        self.activate();
        let num_parts = self.partitions.len();
        let start = worker_id.wrapping_mul(17) % num_parts;
        for i in 0..num_parts {
            if tx.is_closed() {
                return Ok(());
            }
            let p = (start + i) % num_parts;
            let (offset, len) = ranges[p];
            if len == 0 {
                continue;
            }
            let slice_hashes = permuted_hashes.map(|h| &h[offset..offset + len]);
            self.merge_slice_into_partition(p, &permuted, offset, len, slice_hashes, tx)?;
        }
        drop(permuted);
        Ok(())
    }

    /// Activate shared radix mode and drain all buffered `mem_chunks` from
    /// `store` into the 64 lock-striped shared partition tables chunk-by-chunk.
    ///
    /// Releases each chunk's portion of `reservation` *before* merging its
    /// slices into the shared partition tables and immediately drops the chunk
    /// afterwards so transitioning under a tight `GreedyMemoryPool` only
    /// requires the net delta rather than double-counting `mem_chunks` against
    /// the shared tables. Preserves `extra_bytes` in `reservation` on success,
    /// cancellation, or error.
    pub(super) fn drain_radix_store(
        &self,
        mut store: RadixPartitionStore,
        extra_bytes: usize,
        reservation: &MemoryReservation,
        worker_id: usize,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        debug_assert!(!store.spilled);
        debug_assert_eq!(store.radix_bits, self.radix_bits);
        debug_assert_eq!(store.shift, self.shift);
        self.activate();

        let chunks = std::mem::take(&mut store.mem_chunks);
        store.clear_mem_batches();
        drop(store);

        let num_parts = self.partitions.len();
        let start = worker_id.wrapping_mul(17) % num_parts;

        let mut result = Ok(());
        for chunk in chunks {
            let chunk_bytes = get_record_batch_memory_size(&chunk.batch)
                .saturating_add(chunk.hashes_bytes());
            let releasable = reservation.size().saturating_sub(extra_bytes);
            let shrink_by = chunk_bytes.min(releasable);
            if shrink_by > 0 {
                reservation.shrink(shrink_by);
            }
            if tx.is_closed() {
                drop(chunk);
                break;
            }
            for i in 0..num_parts {
                if tx.is_closed() {
                    break;
                }
                let p = (start + i) % num_parts;
                let (offset, len) = chunk.part_range(p);
                if len == 0 {
                    continue;
                }
                let slice_hashes = chunk.part_hashes(p);
                if let Err(err) = self.merge_slice_into_partition(
                    p,
                    &chunk.batch,
                    offset,
                    len,
                    slice_hashes,
                    tx,
                ) {
                    result = Err(err);
                    break;
                }
            }
            drop(chunk);
            if result.is_err() || tx.is_closed() {
                break;
            }
        }

        if reservation.size() > extra_bytes {
            reservation.resize(extra_bytes);
        }
        result
    }

    /// Parallel Phase-2 emit: all 64 partition tables are already deduplicated
    /// and merged. Workers dynamically steal `0..64`, take ownership of each
    /// table, emit through `result_operators` to `tx`, and immediately drop the
    /// table + release its `MemoryReservation`.
    pub(super) async fn emit_all(
        self: Arc<Self>,
        workers: usize,
        batch_size: usize,
        result_operators: ResultOpsRef,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<Arc<RunMetrics>>,
    ) -> Result<()> {
        if tx.is_closed() {
            self.clear_all();
            return Ok(());
        }
        let num_parts = self.partitions.len();
        let non_empty: usize = self
            .partitions
            .iter()
            .filter(|p| p.lock().is_some())
            .count();
        if non_empty == 0 {
            return Ok(());
        }
        let worker_count = workers.min(non_empty).max(1);
        let next_part = Arc::new(AtomicUsize::new(0));
        let mut tasks: JoinSet<Result<()>> = JoinSet::new();

        for _ in 0..worker_count {
            let shared = Arc::clone(&self);
            let next_part = Arc::clone(&next_part);
            let result_ops = result_operators.clone();
            let tx = tx.clone();
            let measurement = measurement.clone();
            tasks.spawn(async move {
                loop {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let p = next_part.fetch_add(1, Ordering::Relaxed);
                    if p >= num_parts {
                        return Ok(());
                    }
                    let Some(table) = shared.partitions[p].lock().take() else {
                        continue;
                    };
                    if !shared.merger.table_is_empty(&table) {
                        shared
                            .merger
                            .emit_table(
                                table,
                                result_ops.ops(),
                                batch_size,
                                &tx,
                                measurement.as_deref(),
                            )
                            .await?;
                    }
                }
            });
        }

        while let Some(res) = tasks.join_next().await {
            match res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    abort_and_drain(&mut tasks).await;
                    self.clear_all();
                    return Err(err);
                }
                Err(err) if err.is_panic() => {
                    abort_and_drain(&mut tasks).await;
                    self.clear_all();
                    std::panic::resume_unwind(err.into_panic())
                }
                Err(err) => {
                    abort_and_drain(&mut tasks).await;
                    self.clear_all();
                    return Err(exec_datafusion_err!(
                        "Morsel shared radix GROUP BY emit task failed: {err}"
                    ));
                }
            }
        }
        self.clear_all();
        Ok(())
    }

    pub(super) fn clear_all(&self) {
        for slot in &self.partitions {
            let _ = slot.lock().take();
        }
    }
}

#[derive(Clone)]
pub(super) enum ResultOpsRef {
    Pipeline(Arc<super::Pipeline>),
    Empty,
}

impl ResultOpsRef {
    pub(super) fn ops(&self) -> &[Operator] {
        match self {
            Self::Pipeline(pipeline) => match &pipeline.sink {
                super::Sink::Aggregate {
                    result_operators, ..
                }
                | super::Sink::Window {
                    result_operators, ..
                }
                | super::Sink::LimitedAggregate {
                    result_operators, ..
                }
                | super::Sink::GroupCount {
                    result_operators, ..
                } => result_operators.as_slice(),
                _ => &[],
            },
            Self::Empty => &[],
        }
    }
}

pub(super) struct RadixFinalizeConfig<'a> {
    pub(super) workers: usize,
    pub(super) batch_size: usize,
    pub(super) memory_pool: &'a Arc<dyn MemoryPool>,
    pub(super) spill: Option<SpillContext>,
    pub(super) consumer_name: &'static str,
    pub(super) result_operators: ResultOpsRef,
    pub(super) measurement: Option<Arc<RunMetrics>>,
    pub(super) presized_partitions: Option<Arc<AtomicUsize>>,
    pub(super) presized_groups: Option<Arc<AtomicUsize>>,
}

/// Parallelize partition finalization when in-memory, or stream-replay spilled
/// partitions one at a time in bounded memory (with recursive radix splitting
/// and sorted-run skew fallback).
pub(super) async fn finalize_and_emit_radix<M: RadixGroupMerger>(
    merger: Arc<M>,
    mut store: RadixPartitionStore,
    input_reservation: MemoryReservation,
    cfg: RadixFinalizeConfig<'_>,
    tx: mpsc::Sender<RecordBatch>,
) -> Result<()> {
    if tx.is_closed() || store.is_empty() {
        drop(store);
        drop(input_reservation);
        return Ok(());
    }

    let num_parts = store.num_partitions();
    let shift = store.shift;
    let any_spilled = store.spilled;
    let total_mem_bytes = store.total_mem_bytes;

    let mut mem_chunks = std::mem::take(&mut store.mem_chunks);
    let part_non_empty = std::mem::take(&mut store.part_non_empty);
    let mem_part_bytes = std::mem::take(&mut store.mem_part_bytes);
    let part_hll = std::mem::take(&mut store.part_hll);
    let mut spill_files = std::mem::take(&mut store.spill_files);
    drop(store);

    let non_empty: usize = (0..num_parts)
        .filter(|&p| part_non_empty[p] || !spill_files[p].is_empty())
        .count();

    if !any_spilled && non_empty == 0 {
        drop(mem_chunks);
        drop(input_reservation);
        return Ok(());
    }

    // Decide whether we can run parallel in-memory finalize or must run
    // sequential spilled replay.
    let must_spill_sequential = if any_spilled {
        true
    } else if cfg.spill.is_some() {
        // Check if we have enough headroom to hold parallel finalize working
        // sets alongside the in-memory input chunks. If not, spill input
        // partitions up front and replay 1-at-a-time in bounded RAM.
        let parallel_workers = cfg.workers.min(non_empty).max(1);
        let probe_bytes = (total_mem_bytes / non_empty.max(1))
            .saturating_mul(parallel_workers)
            .max(64 * 1024);
        let probe = MemoryConsumer::new(cfg.consumer_name)
            .with_can_spill(true)
            .register(cfg.memory_pool);
        let ok = probe.try_grow(probe_bytes).is_ok();
        drop(probe);
        !ok
    } else {
        false
    };

    if must_spill_sequential {
        let Some(spill_ctx) = cfg.spill else {
            return datafusion_common::internal_err!(
                "Spilled GROUP BY partitions require SpillContext"
            );
        };
        // Flush any remaining in-memory chunks into the stage-shared partition
        // writers and finish them so every partition has at most 1 spill file
        // and 100% of sink memory is freed before replaying partition 0.
        if !mem_chunks.is_empty() {
            let writers =
                spill_ctx.get_or_init_partition_writers(num_parts, "MorselGroupBySpill");
            for (p, &has_mem) in part_non_empty.iter().enumerate() {
                if tx.is_closed() {
                    drop(mem_chunks);
                    drop(input_reservation);
                    return Ok(());
                }
                if has_mem {
                    let batches: Vec<RecordBatch> =
                        mem_chunks.iter().filter_map(|c| c.part_slice(p)).collect();
                    if !batches.is_empty() {
                        writers.append_batches(p, &batches)?;
                    }
                }
            }
            mem_chunks.clear();
        }
        drop(mem_chunks);
        if let Some(finished) = spill_ctx.finish_partition_writers()? {
            for (p, sf_opt) in finished.into_iter().enumerate() {
                if let Some(sf) = sf_opt {
                    spill_files[p].push(sf);
                }
            }
        }
        drop(input_reservation);

        for files in spill_files {
            if tx.is_closed() {
                break;
            }
            if files.is_empty() {
                continue;
            }
            finalize_spilled_partition(
                &merger,
                files,
                shift,
                0,
                cfg.memory_pool,
                &spill_ctx,
                cfg.consumer_name,
                cfg.result_operators.ops(),
                cfg.batch_size,
                &tx,
                cfg.measurement.as_deref(),
            )
            .await?;
        }
        return Ok(());
    }

    // Parallel lock-free in-memory partition finalization across `workers` tasks.
    let mem_chunks = Arc::new(mem_chunks);
    let part_non_empty = Arc::new(part_non_empty);
    let mem_part_bytes = Arc::new(mem_part_bytes);
    let part_hll = Arc::new(part_hll);
    let input_reservation = Arc::new(Mutex::new(input_reservation));
    let next_part = Arc::new(AtomicUsize::new(0));
    let mut worker_count = cfg.workers.min(non_empty).max(1);
    if cfg.spill.is_none()
        && let MemoryLimit::Finite(limit) = cfg.memory_pool.memory_limit()
    {
        let avail = limit.saturating_sub(cfg.memory_pool.reserved());
        let per_part_est = (total_mem_bytes / non_empty.max(1))
            .saturating_mul(2)
            .max(64 * 1024);
        let affordable = (avail / per_part_est).max(1);
        worker_count = worker_count.min(affordable);
    }
    let mut tasks: JoinSet<Result<()>> = JoinSet::new();

    for _ in 0..worker_count {
        let merger = Arc::clone(&merger);
        let mem_chunks = Arc::clone(&mem_chunks);
        let part_non_empty = Arc::clone(&part_non_empty);
        let mem_part_bytes = Arc::clone(&mem_part_bytes);
        let part_hll = Arc::clone(&part_hll);
        let input_res = Arc::clone(&input_reservation);
        let next_part = Arc::clone(&next_part);
        let pool = Arc::clone(cfg.memory_pool);
        let spill = cfg.spill.clone();
        let consumer_name = cfg.consumer_name;
        let result_ops = cfg.result_operators.clone();
        let batch_size = cfg.batch_size;
        let tx = tx.clone();
        let measurement = cfg.measurement.clone();
        let presized_partitions = cfg.presized_partitions.clone();
        let presized_groups = cfg.presized_groups.clone();

        tasks.spawn(async move {
            loop {
                if tx.is_closed() {
                    return Ok(());
                }
                let p = next_part.fetch_add(1, Ordering::Relaxed);
                if p >= num_parts {
                    return Ok(());
                }
                if !part_non_empty[p] {
                    continue;
                }
                let est = mem_part_bytes[p];
                let part_rows: usize =
                    mem_chunks.iter().map(|chunk| chunk.part_range(p).1).sum();
                let est_distinct = if part_hll.len() == num_parts * PART_HLL_M {
                    let regs = &part_hll[p * PART_HLL_M..(p + 1) * PART_HLL_M];
                    estimate_hll_distinct(regs, part_rows)
                } else {
                    part_rows
                };
                let presize_hint =
                    compute_phase2_presize_hint(est_distinct, worker_count, &pool);
                let part_res = MemoryConsumer::new(consumer_name)
                    .with_can_spill(spill.is_some())
                    .register(&pool);
                let (mut table, presized) =
                    merger.new_table_with_capacity(part_res, presize_hint)?;
                if presized {
                    if let Some(counter) = presized_partitions.as_ref() {
                        counter.fetch_add(1, Ordering::Relaxed);
                    }
                    if let Some(counter) = presized_groups.as_ref() {
                        counter.fetch_add(presize_hint, Ordering::Relaxed);
                    }
                }
                let mut merge_err = None;
                for chunk in mem_chunks.iter() {
                    let (off, len) = chunk.part_range(p);
                    if len == 0 {
                        continue;
                    }
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let merge_res = if let Some(slice_hashes) = chunk.part_hashes(p) {
                        merger.merge_partial_slice_with_hashes(
                            &mut table,
                            &chunk.batch,
                            off,
                            len,
                            slice_hashes,
                        )
                    } else {
                        merger.merge_partial_slice(&mut table, &chunk.batch, off, len)
                    };
                    if let Err(err) = merge_res {
                        merge_err = Some(err);
                        break;
                    }
                }
                if let Some(err) = merge_err {
                    drop(table);
                    if matches!(err, DataFusionError::ResourcesExhausted(_))
                        && let Some(spill_ctx) = spill.as_ref()
                    {
                        // Partition overflowed during parallel finalize: spill
                        // this partition's slices and replay via recursive
                        // radix split without duplicating any output rows.
                        let part_batches: Vec<RecordBatch> =
                            mem_chunks.iter().filter_map(|c| c.part_slice(p)).collect();
                        let spilled = if let Some((sf, _)) = spill_batches_async(
                            &spill_ctx.manager,
                            &part_batches,
                            "MorselGroupBySpill",
                            &tx,
                        )
                        .await?
                        {
                            vec![sf]
                        } else {
                            Vec::new()
                        };
                        drop(part_batches);
                        {
                            let guard = input_res.lock();
                            let cur = guard.size();
                            guard.resize(cur.saturating_sub(est));
                        }
                        finalize_spilled_partition(
                            &merger,
                            spilled,
                            shift,
                            0,
                            &pool,
                            spill_ctx,
                            consumer_name,
                            result_ops.ops(),
                            batch_size,
                            &tx,
                            measurement.as_deref(),
                        )
                        .await?;
                        continue;
                    }
                    return Err(err);
                }

                // Shrink static lease for this partition before emit.
                {
                    let guard = input_res.lock();
                    let cur = guard.size();
                    guard.resize(cur.saturating_sub(est));
                }

                if !merger.table_is_empty(&table) {
                    merger
                        .emit_table(
                            table,
                            result_ops.ops(),
                            batch_size,
                            &tx,
                            measurement.as_deref(),
                        )
                        .await?;
                }
            }
        });
    }

    while let Some(res) = tasks.join_next().await {
        match res {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                abort_and_drain(&mut tasks).await;
                return Err(err);
            }
            Err(err) if err.is_panic() => {
                abort_and_drain(&mut tasks).await;
                std::panic::resume_unwind(err.into_panic())
            }
            Err(err) => {
                abort_and_drain(&mut tasks).await;
                return Err(exec_datafusion_err!(
                    "Morsel radix GROUP BY finalize task failed: {err}"
                ));
            }
        }
    }
    Ok(())
}

/// Replay a single spilled partition in bounded memory, recursively splitting
/// on the next disjoint radix window if it overflows, and falling back to
/// sorted-run external merge at `MAX_RADIX_DEPTH` or on hash-collision skew.
#[expect(clippy::too_many_arguments)]
fn finalize_spilled_partition<'a, M: RadixGroupMerger>(
    merger: &'a Arc<M>,
    spill_files: Vec<Arc<dyn SpillFile>>,
    shift: u32,
    depth: usize,
    memory_pool: &'a Arc<dyn MemoryPool>,
    spill: &'a SpillContext,
    consumer_name: &'static str,
    result_operators: &'a [Operator],
    batch_size: usize,
    tx: &'a mpsc::Sender<RecordBatch>,
    measurement: Option<&'a RunMetrics>,
) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
    Box::pin(async move {
        if tx.is_closed() || spill_files.is_empty() {
            return Ok(());
        }

        // Fast attempt: merge all spill files of this partition into one table.
        let part_res = MemoryConsumer::new(consumer_name)
            .with_can_spill(true)
            .register(memory_pool);
        let mut table = merger.new_table(part_res)?;
        let mut overflowed = false;

        'files: for sf in &spill_files {
            if tx.is_closed() {
                return Ok(());
            }
            let mut stream = spill
                .manager
                .read_spill_as_stream_unbuffered(Arc::clone(sf), None)?;
            while let Some(batch_res) = stream.next().await {
                if tx.is_closed() {
                    return Ok(());
                }
                let batch = batch_res?;
                if batch.num_rows() == 0 {
                    continue;
                }
                match merger.merge_partial_batch(&mut table, &batch) {
                    Ok(()) => {}
                    Err(DataFusionError::ResourcesExhausted(_)) => {
                        overflowed = true;
                        break 'files;
                    }
                    Err(err) => return Err(err),
                }
            }
        }

        if !overflowed {
            // Unlink partition spill files immediately before emitting.
            drop(spill_files);
            if !merger.table_is_empty(&table) {
                merger
                    .emit_table(table, result_operators, batch_size, tx, measurement)
                    .await?;
            }
            return Ok(());
        }

        // Drop partial table so 100% of MemoryPool is free for re-partitioning.
        drop(table);

        // Try recursive radix re-partitioning on the next lower disjoint window,
        // reusing one appendable writer per sub-partition (`<= 16` files total).
        if depth < MAX_RADIX_DEPTH
            && let Some(next_shift) = next_level_shift(shift, RECURSIVE_RADIX_BITS)
        {
            let sub_parts = 1usize << RECURSIVE_RADIX_BITS;
            let mut sub_writers: Vec<Option<SyncSpillWriter>> =
                (0..sub_parts).map(|_| None).collect();
            let mut sub_rows = vec![0usize; sub_parts];
            let mut total_rows = 0usize;
            let mut hashes = Vec::new();

            for sf in &spill_files {
                if tx.is_closed() {
                    return Ok(());
                }
                let mut stream = spill
                    .manager
                    .read_spill_as_stream_unbuffered(Arc::clone(sf), None)?;
                while let Some(batch_res) = stream.next().await {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    let batch = batch_res?;
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    merger.hash_partial_batch(&batch, &mut hashes)?;
                    let (perm, ranges) =
                        radix_permute_indices(&hashes, next_shift, RECURSIVE_RADIX_BITS);
                    let permuted = take_record_batch(&batch, &perm)?;
                    drop(batch);
                    for (sp, &(offset, len)) in ranges.iter().enumerate() {
                        if len == 0 {
                            continue;
                        }
                        let slice = permuted.slice(offset, len);
                        if sub_writers[sp].is_none() {
                            sub_writers[sp] = Some(SyncSpillWriter::try_new(
                                &spill.manager,
                                "MorselGroupByRecursiveSpill",
                            )?);
                        }
                        sub_writers[sp].as_mut().unwrap().append_batch(&slice)?;
                        sub_rows[sp] += len;
                        total_rows += len;
                    }
                }
            }

            let mut sub_files: Vec<Vec<Arc<dyn SpillFile>>> = vec![Vec::new(); sub_parts];
            for (sp, writer_opt) in sub_writers.iter_mut().enumerate() {
                if let Some(writer) = writer_opt.as_mut()
                    && let Some((out_sf, _)) = writer.finish()?
                {
                    sub_files[sp].push(out_sf);
                }
            }
            drop(sub_writers);

            // Unlink parent partition files immediately!
            drop(spill_files);

            // Check if radix split actually made progress (not 95%+ in one bucket).
            let max_sub = sub_rows.iter().copied().max().unwrap_or(0);
            if total_rows > 0 && max_sub * 20 < total_rows * 19 {
                for files in sub_files {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    if !files.is_empty() {
                        finalize_spilled_partition(
                            merger,
                            files,
                            next_shift,
                            depth + 1,
                            memory_pool,
                            spill,
                            consumer_name,
                            result_operators,
                            batch_size,
                            tx,
                            measurement,
                        )
                        .await?;
                    }
                }
                return Ok(());
            }

            // Non-progressing hash collision skew: merge all sub-files via sorted fallback.
            let flat: Vec<Arc<dyn SpillFile>> = sub_files.into_iter().flatten().collect();
            return finalize_sorted_spill_fallback(
                merger,
                flat,
                memory_pool,
                spill,
                consumer_name,
                result_operators,
                batch_size,
                tx,
                measurement,
            )
            .await;
        }

        // At MAX_RADIX_DEPTH: fall back to sorted-run spill-merge on group keys.
        finalize_sorted_spill_fallback(
            merger,
            spill_files,
            memory_pool,
            spill,
            consumer_name,
            result_operators,
            batch_size,
            tx,
            measurement,
        )
        .await
    })
}

/// Sorted-run external-merge fallback when a single partition still exceeds
/// `MemoryPool` after `MAX_RADIX_DEPTH` recursive splits (e.g. extreme hash
/// collisions or huge group counts in a tiny pool).
#[expect(clippy::too_many_arguments)]
async fn finalize_sorted_spill_fallback<M: RadixGroupMerger>(
    merger: &Arc<M>,
    spill_files: Vec<Arc<dyn SpillFile>>,
    memory_pool: &Arc<dyn MemoryPool>,
    spill: &SpillContext,
    consumer_name: &'static str,
    result_operators: &[Operator],
    batch_size: usize,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    if tx.is_closed() || spill_files.is_empty() {
        return Ok(());
    }
    let partial_schema = Arc::clone(merger.partial_schema());
    let num_group_cols = merger.num_group_cols();
    let ordering = LexOrdering::new((0..num_group_cols).map(|i| {
        PhysicalSortExpr::new(
            Arc::new(Column::new(partial_schema.field(i).name(), i)),
            SortOptions::default(),
        )
    }))
    .ok_or_else(|| {
        datafusion_common::internal_datafusion_err!(
            "GROUP BY sorted fallback requires at least one group column"
        )
    })?;

    // Coalesce batches into bounded runs (~128 KiB) before sorting & spilling
    // so sorted fallback keeps open file count small instead of 1 file/batch.
    const SORTED_FALLBACK_RUN_BYTES: usize = 128 * 1024;
    let mut sorted_runs = Vec::new();
    let mut run_batches: Vec<RecordBatch> = Vec::new();
    let mut run_bytes = 0usize;

    let flush_sorted_run = async |batches: Vec<RecordBatch>,
                                  sorted_runs: &mut Vec<SortedSpillFile>|
           -> Result<()> {
        if batches.is_empty() {
            return Ok(());
        }
        let merged_batch = if batches.len() == 1 {
            batches.into_iter().next().unwrap()
        } else {
            arrow::compute::concat_batches(&partial_schema, &batches)?
        };
        if merged_batch.num_rows() == 0 {
            return Ok(());
        }
        let sort_cols = ordering
            .iter()
            .map(|e| e.evaluate_to_sort_column(&merged_batch))
            .collect::<Result<Vec<_>>>()?;
        let indices = lexsort_to_indices(&sort_cols, None)?;
        drop(sort_cols);
        let sorted = take_record_batch(&merged_batch, &indices)?;
        drop(merged_batch);
        // Write in `batch_size` slices so `max_record_batch_memory` stays small
        // for `MultiLevelMergeBuilder`'s tight-pool fan-in sizing!
        let chunk_size = batch_size.max(1);
        let mut chunks = Vec::with_capacity(sorted.num_rows().div_ceil(chunk_size));
        let mut off = 0usize;
        while off < sorted.num_rows() {
            let len = (sorted.num_rows() - off).min(chunk_size);
            chunks.push(sorted.slice(off, len));
            off += len;
        }
        if let Some((run_sf, max_mem)) = spill_batches_async(
            &spill.manager,
            &chunks,
            "MorselGroupBySortedFallback",
            tx,
        )
        .await?
        {
            sorted_runs.push(SortedSpillFile {
                file: run_sf,
                max_record_batch_memory: max_mem,
            });
        }
        Ok(())
    };

    for sf in spill_files {
        if tx.is_closed() {
            return Ok(());
        }
        let mut stream = spill.manager.read_spill_as_stream_unbuffered(sf, None)?;
        while let Some(batch_res) = stream.next().await {
            if tx.is_closed() {
                return Ok(());
            }
            let batch = batch_res?;
            if batch.num_rows() == 0 {
                continue;
            }
            let b_bytes = get_record_batch_memory_size(&batch);
            if !run_batches.is_empty()
                && run_bytes.saturating_add(b_bytes) >= SORTED_FALLBACK_RUN_BYTES
            {
                let to_flush = std::mem::take(&mut run_batches);
                run_bytes = 0;
                flush_sorted_run(to_flush, &mut sorted_runs).await?;
            }
            run_bytes = run_bytes.saturating_add(b_bytes);
            run_batches.push(batch);
        }
    }
    if !run_batches.is_empty() {
        flush_sorted_run(run_batches, &mut sorted_runs).await?;
    }
    if tx.is_closed() || sorted_runs.is_empty() {
        return Ok(());
    }

    // Hold dedicated replay headroom across every `merged.next().await` call
    // so `StreamingMergeBuilder` / `MultiLevelMergeBuilder` can never consume
    // the entire pool and starve `cur_table`.
    let headroom_res = MemoryConsumer::new(consumer_name)
        .with_can_spill(false)
        .register(memory_pool);
    let mut headroom_target = 0usize;
    for target in [64 * 1024usize, 32 * 1024] {
        if headroom_res.try_grow(target).is_ok() {
            headroom_target = target;
            break;
        }
    }

    let merge_metrics = ExecutionPlanMetricsSet::new();
    let merge_res = MemoryConsumer::new(consumer_name)
        .with_can_spill(true)
        .register(memory_pool);
    let mut merged = StreamingMergeBuilder::new()
        .with_sorted_spill_files(sorted_runs)
        .with_spill_manager(spill.manager.clone())
        .with_schema(Arc::clone(&partial_schema))
        .with_expressions(&ordering)
        .with_metrics(BaselineMetrics::new(&merge_metrics, 0))
        .with_batch_size(batch_size.max(1))
        .with_reservation(merge_res)
        .build()?;

    // Stream sorted partial rows: because identical group keys are contiguous,
    // we flush and emit whenever a batch boundary transitions to a new key,
    // holding at most one small batch of groups in RAM at a time.
    let mut cur_table = merger.new_table(
        MemoryConsumer::new(consumer_name)
            .with_can_spill(false)
            .register(memory_pool),
    )?;
    let mut last_key_batch: Option<RecordBatch> = None;

    while let Some(batch_res) = merged.next().await {
        // Temporarily release headroom while `cur_table` ingests/emits this
        // batch, then re-acquire before the next `merged.next().await`.
        headroom_res.resize(0);
        if tx.is_closed() {
            return Ok(());
        }
        let batch = batch_res?;
        if batch.num_rows() == 0 {
            let _ = headroom_res.try_resize(headroom_target);
            continue;
        }
        // Find the run boundary at the start of `batch` that matches the last
        // key of the previous batch (if any), so no group is ever split across
        // two emissions.
        let mut split_at = 0usize;
        if let Some(prev_last) = &last_key_batch {
            while split_at < batch.num_rows()
                && rows_equal_on_keys(prev_last, 0, &batch, split_at, num_group_cols)
            {
                split_at += 1;
            }
            if split_at > 0 {
                merger.merge_partial_batch(&mut cur_table, &batch.slice(0, split_at))?;
            }
            if split_at < batch.num_rows() {
                // Previous group(s) are 100% complete — emit and reset!
                let finished = std::mem::replace(
                    &mut cur_table,
                    merger.new_table(
                        MemoryConsumer::new(consumer_name)
                            .with_can_spill(false)
                            .register(memory_pool),
                    )?,
                );
                if !merger.table_is_empty(&finished) {
                    merger
                        .emit_table(
                            finished,
                            result_operators,
                            batch_size,
                            tx,
                            measurement,
                        )
                        .await?;
                }
            }
        }
        if split_at < batch.num_rows() {
            let tail = batch.slice(split_at, batch.num_rows() - split_at);
            let last_row = tail.num_rows() - 1;
            last_key_batch = Some(tail.slice(last_row, 1));
            merger.merge_partial_batch(&mut cur_table, &tail)?;
        }
        let _ = headroom_res.try_resize(headroom_target);
    }
    drop(headroom_res);

    if !tx.is_closed() && !merger.table_is_empty(&cur_table) {
        merger
            .emit_table(cur_table, result_operators, batch_size, tx, measurement)
            .await?;
    }
    Ok(())
}

fn rows_equal_on_keys(
    a: &RecordBatch,
    row_a: usize,
    b: &RecordBatch,
    row_b: usize,
    num_group_cols: usize,
) -> bool {
    for col_idx in 0..num_group_cols {
        let ca = a.column(col_idx);
        let cb = b.column(col_idx);
        let na = ca.is_null(row_a);
        let nb = cb.is_null(row_b);
        if na != nb {
            return false;
        }
        if na {
            continue;
        }
        let sa = ca.slice(row_a, 1);
        let sb = cb.slice(row_b, 1);
        if sa.as_ref() != sb.as_ref() {
            return false;
        }
    }
    true
}

fn compact_emitted_chunk(batch: &RecordBatch) -> Result<RecordBatch> {
    let n = batch.num_rows();
    if n == 0 || batch.num_columns() == 0 {
        return Ok(batch.clone());
    }
    let Ok(n_u32) = u32::try_from(n) else {
        return Ok(batch.clone());
    };
    let indices = UInt32Array::from_iter_values(0..n_u32);
    let taken = take_record_batch(batch, &indices)?;
    super::sort::gc_view_batch(&taken)
}

/// Helper for streaming finalized batches from a partition table through
/// `result_operators` to `tx`.
pub(super) async fn emit_finalized_batch(
    batch: RecordBatch,
    result_operators: &[Operator],
    batch_size: usize,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    let total_rows = batch.num_rows();
    if total_rows == 0 || tx.is_closed() {
        return Ok(());
    }
    let chunk_size = batch_size.max(1);
    if total_rows <= chunk_size {
        let out = apply_operators(result_operators, batch)?;
        if out.num_rows() > 0 {
            let _ = if let Some(run) = measurement {
                metrics::send(run, None, tx, out).await
            } else {
                tx.send(out).await.is_ok()
            };
        }
        return Ok(());
    }
    let mut offset = 0usize;
    while offset < total_rows && !tx.is_closed() {
        let len = (total_rows - offset).min(chunk_size);
        let slice = batch.slice(offset, len);
        let mut out = apply_operators(result_operators, slice)?;
        if out.num_rows() > 0 {
            out = compact_emitted_chunk(&out)?;
            let sent = if let Some(run) = measurement {
                metrics::send(run, None, tx, out).await
            } else {
                tx.send(out).await.is_ok()
            };
            if !sent {
                break;
            }
        }
        offset += len;
        if offset < total_rows {
            tokio::task::yield_now().await;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::Int64Array;
    use arrow_schema::{DataType, Field, Schema};
    use datafusion_execution::memory_pool::{
        MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
    };
    use std::fmt;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[derive(Debug)]
    struct FailFirstTryGrowPool {
        failed_once: AtomicBool,
        reserved: AtomicUsize,
    }

    impl FailFirstTryGrowPool {
        fn new() -> Self {
            Self {
                failed_once: AtomicBool::new(false),
                reserved: AtomicUsize::new(0),
            }
        }
    }

    impl fmt::Display for FailFirstTryGrowPool {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "FailFirstTryGrowPool")
        }
    }

    impl MemoryPool for FailFirstTryGrowPool {
        fn name(&self) -> &str {
            "FailFirstTryGrowPool"
        }

        fn grow(&self, _reservation: &MemoryReservation, additional: usize) {
            self.reserved.fetch_add(additional, Ordering::Relaxed);
        }

        fn shrink(&self, _reservation: &MemoryReservation, shrink: usize) {
            self.reserved.fetch_sub(shrink, Ordering::Relaxed);
        }

        fn try_grow(
            &self,
            _reservation: &MemoryReservation,
            additional: usize,
        ) -> Result<()> {
            if !self.failed_once.swap(true, Ordering::SeqCst) {
                return Err(datafusion_common::resources_datafusion_err!(
                    "injected first try_grow OOM"
                ));
            }
            self.reserved.fetch_add(additional, Ordering::Relaxed);
            Ok(())
        }

        fn reserved(&self) -> usize {
            self.reserved.load(Ordering::Relaxed)
        }

        fn memory_limit(&self) -> MemoryLimit {
            MemoryLimit::Finite(usize::MAX)
        }
    }

    #[test]
    fn push_partial_batch_without_spill_returns_oom_without_panicking_when_retry_would_succeed()
     {
        let pool: Arc<dyn MemoryPool> = Arc::new(FailFirstTryGrowPool::new());
        let reservation = MemoryConsumer::new("TestRadixAgg")
            .with_can_spill(true)
            .register(&pool);
        let schema = Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
        let batch = RecordBatch::try_new(
            schema,
            vec![Arc::new(Int64Array::from(vec![1, 2, 3, 4]))],
        )
        .unwrap();
        let hashes = vec![10u64, 20, 30, 40];
        let (tx, _rx) = mpsc::channel(1);
        let mut store = RadixPartitionStore::new_default();

        let err = store
            .push_partial_batch(batch, &hashes, 0, &reservation, None, &tx)
            .expect_err("expected ResourcesExhausted without panicking");
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "unexpected error: {err:?}"
        );
        assert_eq!(reservation.size(), 0);
        assert_eq!(pool.reserved(), 0);
    }

    struct TestIntSumTable {
        sums: std::collections::HashMap<i64, i64>,
        reservation: MemoryReservation,
    }

    struct TestIntSumMerger {
        schema: SchemaRef,
    }

    impl RadixGroupMerger for TestIntSumMerger {
        type Table = TestIntSumTable;

        fn partial_schema(&self) -> &SchemaRef {
            &self.schema
        }

        fn num_group_cols(&self) -> usize {
            1
        }

        fn new_table(&self, reservation: MemoryReservation) -> Result<Self::Table> {
            Ok(TestIntSumTable {
                sums: std::collections::HashMap::new(),
                reservation,
            })
        }

        fn merge_partial_batch(
            &self,
            table: &mut Self::Table,
            batch: &RecordBatch,
        ) -> Result<()> {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vs = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for (&k, &v) in ks.values().iter().zip(vs.values().iter()) {
                *table.sums.entry(k).or_insert(0) += v;
            }
            let bytes = table.sums.len().saturating_mul(32);
            table.reservation.try_resize(bytes)?;
            Ok(())
        }

        fn hash_partial_batch(
            &self,
            batch: &RecordBatch,
            hashes: &mut Vec<u64>,
        ) -> Result<()> {
            hash_group_columns(&batch.columns()[..1], false, hashes)
        }

        fn table_is_empty(&self, table: &Self::Table) -> bool {
            table.sums.is_empty()
        }

        fn emit_table<'a>(
            &'a self,
            table: Self::Table,
            result_operators: &'a [Operator],
            batch_size: usize,
            tx: &'a mpsc::Sender<RecordBatch>,
            measurement: Option<&'a RunMetrics>,
        ) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
            Box::pin(async move {
                let mut ks = Vec::with_capacity(table.sums.len());
                let mut vs = Vec::with_capacity(table.sums.len());
                for (k, v) in table.sums {
                    ks.push(k);
                    vs.push(v);
                }
                let batch = RecordBatch::try_new(
                    Arc::clone(&self.schema),
                    vec![
                        Arc::new(Int64Array::from(ks)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?;
                let res = table.reservation;
                emit_finalized_batch(
                    batch,
                    result_operators,
                    batch_size,
                    tx,
                    measurement,
                )
                .await?;
                drop(res);
                Ok(())
            })
        }
    }

    #[tokio::test]
    async fn shared_radix_agg_state_deduplicates_emits_cancels_and_ooms_cleanly()
    -> Result<()> {
        use datafusion_execution::memory_pool::GreedyMemoryPool;

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let merger = Arc::new(TestIntSumMerger {
            schema: Arc::clone(&schema),
        });

        // 1. Concurrent deduplication across 8 workers pushing overlapping keys
        //    repeatedly; total deduplicated memory = 2048 * 32 = 64 KiB.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let shared = Arc::new(SharedRadixAggState::new(
            Arc::clone(&merger),
            Arc::clone(&pool),
            "TestSharedRadix",
        ));
        assert!(!shared.is_activated());

        let (tx, mut rx) = mpsc::channel(8);
        let mut push_tasks = JoinSet::new();
        for w in 0..8usize {
            let shared = Arc::clone(&shared);
            let schema = Arc::clone(&schema);
            let tx = tx.clone();
            let wid = shared.next_worker_id();
            assert_eq!(wid, w);
            push_tasks.spawn(async move {
                let mut hashes = Vec::new();
                for _round in 0..10 {
                    let ks: Vec<i64> = (0..2048i64).collect();
                    let vs = vec![1i64; 2048];
                    let batch = RecordBatch::try_new(
                        Arc::clone(&schema),
                        vec![
                            Arc::new(Int64Array::from(ks)),
                            Arc::new(Int64Array::from(vs)),
                        ],
                    )?;
                    hash_group_columns(&batch.columns()[..1], false, &mut hashes)?;
                    shared.push_partial_batch(batch, &hashes, wid, &tx)?;
                }
                Ok::<(), DataFusionError>(())
            });
        }
        while let Some(res) = push_tasks.join_next().await {
            res.unwrap()?;
        }
        assert!(shared.is_activated());
        assert_eq!(pool.reserved(), 2048 * 32);

        let emit_task = tokio::spawn(async move {
            shared.emit_all(4, 128, ResultOpsRef::Empty, tx, None).await
        });
        let mut emitted = std::collections::HashMap::new();
        while let Some(batch) = rx.recv().await {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let vs = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            for (&k, &v) in ks.values().iter().zip(vs.values().iter()) {
                assert!(emitted.insert(k, v).is_none(), "duplicate key {k}");
            }
        }
        emit_task.await.unwrap()?;
        assert_eq!(emitted.len(), 2048);
        assert!(emitted.values().all(|&v| v == 80));
        assert_eq!(pool.reserved(), 0);

        // 2. Early cancel during emit releases 100% of remaining partitions.
        let shared = Arc::new(SharedRadixAggState::new(
            Arc::clone(&merger),
            Arc::clone(&pool),
            "TestSharedRadixCancel",
        ));
        let (tx, mut rx) = mpsc::channel(1);
        let ks: Vec<i64> = (0..2048i64).collect();
        let vs = vec![1i64; 2048];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Int64Array::from(vs)),
            ],
        )?;
        let mut hashes = Vec::new();
        hash_group_columns(&batch.columns()[..1], false, &mut hashes)?;
        shared.push_partial_batch(batch, &hashes, 0, &tx)?;
        assert_eq!(pool.reserved(), 2048 * 32);
        let emit_task = tokio::spawn(async move {
            shared.emit_all(4, 64, ResultOpsRef::Empty, tx, None).await
        });
        // Receive just 1 batch and drop receiver to cancel.
        let _ = rx.recv().await;
        drop(rx);
        emit_task.await.unwrap()?;
        assert_eq!(pool.reserved(), 0);

        // 3. Tight pool OOM returns clean ResourcesExhausted and releases 100% on drop.
        let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4096));
        {
            let shared = Arc::new(SharedRadixAggState::new(
                Arc::clone(&merger),
                Arc::clone(&tiny_pool),
                "TestSharedRadixOom",
            ));
            let (tx, _rx) = mpsc::channel(1);
            let ks: Vec<i64> = (0..2048i64).collect();
            let vs = vec![1i64; 2048];
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?;
            let mut hashes = Vec::new();
            hash_group_columns(&batch.columns()[..1], false, &mut hashes)?;
            let err = shared
                .push_partial_batch(batch, &hashes, 0, &tx)
                .expect_err("expected ResourcesExhausted");
            assert!(matches!(err, DataFusionError::ResourcesExhausted(_)));
        }
        assert_eq!(tiny_pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn shared_radix_drain_store_under_tight_pool_and_pressure_thresholds()
    -> Result<()> {
        use datafusion_execution::memory_pool::{GreedyMemoryPool, UnboundedMemoryPool};

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let merger = Arc::new(TestIntSumMerger {
            schema: Arc::clone(&schema),
        });

        // 1. UnboundedMemoryPool never triggers proactive activation.
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let shared_unbounded = SharedRadixAggState::new(
            Arc::clone(&merger),
            Arc::clone(&unbounded),
            "TestUnbounded",
        );
        assert!(!shared_unbounded.should_activate_for_pressure(usize::MAX / 2));
        assert!(!shared_unbounded.is_activated());

        // 2. Populate RadixPartitionStore with repeated chunks up to ~76% of a
        //    tight GreedyMemoryPool, then transition into SharedRadixAggState
        //    via `drain_radix_store` without spuriously tripping OOM.
        //    Each batch of 2048 Int64 pairs is ~32 KiB; 4 chunks = ~128 KiB raw,
        //    while deduplicated table footprint is 2048 * 32 = 64 KiB.
        //    Pool budget = 168 KiB (cannot hold both 128 KiB mem_chunks AND
        //    64 KiB shared tables simultaneously = 192 KiB!).
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(168 * 1024));
        let shared = Arc::new(SharedRadixAggState::new(
            Arc::clone(&merger),
            Arc::clone(&pool),
            "TestTightDrain",
        ));
        let res = MemoryConsumer::new("WorkerMemChunks").register(&pool);
        let mut store = RadixPartitionStore::new_default();
        let (tx, mut rx) = mpsc::channel(8);
        let mut hashes = Vec::new();
        for _ in 0..4 {
            let ks: Vec<i64> = (0..2048i64).collect();
            let vs = vec![1i64; 2048];
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?;
            hash_group_columns(&batch.columns()[..1], false, &mut hashes)?;
            store.push_partial_batch(batch, &hashes, 0, &res, None, &tx)?;
        }
        assert!(!shared.is_activated());
        let raw_reserved = res.size();
        assert!(
            raw_reserved >= 120 * 1024,
            "expected ~128 KiB raw chunks, got {raw_reserved}"
        );
        // Verify double-counting would exceed the 168 KiB pool:
        assert!(raw_reserved + 2048 * 32 > 168 * 1024);

        // Transitioning via chunk-by-chunk drain MUST succeed cleanly!
        shared.drain_radix_store(store, 0, &res, 0, &tx)?;
        assert!(shared.is_activated());
        assert_eq!(res.size(), 0);
        assert_eq!(pool.reserved(), 2048 * 32);

        // Push a 5th batch via push_partial_batch and verify exact emitted totals.
        let ks: Vec<i64> = (0..2048i64).collect();
        let vs = vec![1i64; 2048];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Int64Array::from(vs)),
            ],
        )?;
        hash_group_columns(&batch.columns()[..1], false, &mut hashes)?;
        shared.push_partial_batch(batch, &hashes, 0, &tx)?;
        assert_eq!(pool.reserved(), 2048 * 32);

        let emit_task = tokio::spawn(async move {
            shared.emit_all(4, 256, ResultOpsRef::Empty, tx, None).await
        });
        let mut emitted = std::collections::HashMap::new();
        while let Some(b) = rx.recv().await {
            let ks = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let vs = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
            for (&k, &v) in ks.values().iter().zip(vs.values().iter()) {
                assert!(emitted.insert(k, v).is_none());
            }
        }
        emit_task.await.unwrap()?;
        assert_eq!(emitted.len(), 2048);
        assert!(emitted.values().all(|&v| v == 5));
        drop(res);
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }
}
