// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Native parallel radix-partitioned `Window` stage (`WindowSink` -> parallel
//! per-partition evaluate -> `FinalizedWindow` source) for the experimental
//! morsel execution engine.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{
    Array, ArrayRef, BinaryViewArray, RecordBatch, StringViewArray, UInt32Array,
};
use arrow::compute::{
    SortColumn, SortOptions, concat, lexsort_to_indices, take as arrow_take,
    take_record_batch,
};
use arrow::datatypes::{DataType, SchemaBuilder, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::evaluate_partition_ranges;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{
    DataFusionError, Result, exec_datafusion_err, internal_err, resources_datafusion_err,
};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion_execution::spill_file::SpillFile;
use datafusion_expr::Expr;
use datafusion_expr::expr::{WindowFunction, WindowFunctionParams};
use datafusion_expr::logical_plan::Window;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::utils::generate_sort_key;
use datafusion_physical_expr::window::WindowExpr;
use datafusion_physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet};
use datafusion_physical_plan::sorts::streaming_merge::{
    SortedSpillFile, StreamingMergeBuilder,
};
use datafusion_session::Session;
use futures::StreamExt;
use parking_lot::Mutex;
use tokio::sync::mpsc;

use super::batch::BatchView;
use super::metrics::{self, RunMetrics};
use super::radix::{
    DEFAULT_RADIX_BITS, MAX_RADIX_DEPTH, RECURSIVE_RADIX_BITS, RadixChunk, level0_shift,
    next_level_shift, radix_permute_indices,
};
use super::radix_agg::{ResultOpsRef, hash_group_columns};
use super::sort::concat_batches_compact_views;
use super::spill::{SpillContext, SyncSpillWriter, spill_batches_async};
use super::{Operator, abort_and_drain, apply_operators, supported_expr};

const SPILLED_FLUSH_CAP_BYTES: usize = 16 * 1024 * 1024;

#[cfg(test)]
pub(super) static TEST_INGEST_SPILL_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_RECURSIVE_SPLIT_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_SORTED_FALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug)]
struct WindowSinkInner {
    input_schema: SchemaRef,
    output_schema: SchemaRef,
    window_exprs: Vec<Arc<dyn WindowExpr>>,
    partition_by: Vec<Arc<dyn PhysicalExpr>>,
    order_by: Vec<PhysicalSortExpr>,
    partition_sort_exprs: Vec<PhysicalSortExpr>,
    full_sort_exprs: Vec<PhysicalSortExpr>,
    filter_exprs: Vec<Arc<dyn PhysicalExpr>>,
    has_float_partition_key: bool,
    radix_bits: u32,
    shift: u32,
}

impl WindowSinkInner {
    fn evaluate_partition_keys(&self, batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
        let num_rows = batch.num_rows();
        self.partition_by
            .iter()
            .map(|expr| expr.evaluate(batch)?.into_array(num_rows))
            .collect()
    }

    fn hash_partition_keys(
        &self,
        batch: &RecordBatch,
        hashes: &mut Vec<u64>,
    ) -> Result<()> {
        let cols = self.evaluate_partition_keys(batch)?;
        hash_group_columns(&cols, self.has_float_partition_key, hashes)
    }
}

/// Native parallel `Window` sink: radix-partitions input rows by `PARTITION BY`
/// keys (or gathers into 1 partition when unpartitioned), then sorts each
/// partition group by `ORDER BY` and evaluates all [`WindowExpr`]s in parallel.
#[derive(Debug)]
pub(super) struct WindowSink {
    inner: Arc<WindowSinkInner>,
    #[cfg(test)]
    pub(super) finalize_gate: Option<super::tests::FinalizeGate>,
}

impl WindowSink {
    pub(super) fn try_new_with_context(
        window: &Window,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<std::result::Result<Self, String>> {
        if window.window_expr.is_empty() {
            return Ok(Err(
                "Window requires at least one window expression".to_owned()
            ));
        }

        let mut expected_sort_keys = None;
        let mut filter_exprs = Vec::new();
        for expr in &window.window_expr {
            let unaliased = expr.clone().unalias_nested().data;
            let Expr::WindowFunction(wf) = unaliased else {
                return Ok(Err(format!("unsupported window expression: {expr}")));
            };
            let WindowFunction {
                params:
                    WindowFunctionParams {
                        args,
                        partition_by,
                        order_by,
                        filter,
                        ..
                    },
                ..
            } = wf.as_ref();

            for arg in args {
                if !supported_expr(arg)? {
                    return Ok(Err(format!("unsupported window argument: {arg}")));
                }
            }
            for p in partition_by {
                if !supported_expr(p)? {
                    return Ok(Err(format!("unsupported window PARTITION BY: {p}")));
                }
            }
            for o in order_by {
                if !supported_expr(&o.expr)? {
                    return Ok(Err(format!("unsupported window ORDER BY: {}", o.expr)));
                }
            }
            if let Some(f) = filter {
                if !supported_expr(f)? {
                    return Ok(Err(format!("unsupported window FILTER: {f}")));
                }
                let phys_filter = datafusion_physical_expr::create_physical_expr(
                    f,
                    &window.schema,
                    session.execution_props(),
                    planning_ctx,
                )?;
                filter_exprs.push(phys_filter);
            }

            let sort_keys = generate_sort_key(partition_by, order_by)?;
            if let Some(ref prev) = expected_sort_keys {
                if prev != &sort_keys {
                    return Ok(Err(
                        "window expressions in a single Window node have mismatched sort keys"
                            .to_owned(),
                    ));
                }
            } else {
                expected_sort_keys = Some(sort_keys);
            }
        }

        let window_exprs = window
            .window_expr
            .iter()
            .map(|e| {
                crate::physical_planner::create_window_expr(
                    e,
                    &window.schema,
                    session.execution_props(),
                    planning_ctx,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let partition_by = window_exprs[0].partition_by().to_vec();
        let order_by = window_exprs
            .iter()
            .max_by_key(|w| w.order_by().len())
            .map(|w| w.order_by().to_vec())
            .unwrap_or_default();

        let partition_sort_exprs: Vec<PhysicalSortExpr> = partition_by
            .iter()
            .map(|expr| PhysicalSortExpr {
                expr: Arc::clone(expr),
                options: SortOptions {
                    descending: false,
                    nulls_first: false,
                },
            })
            .collect();

        let mut full_sort_exprs =
            Vec::with_capacity(partition_sort_exprs.len() + order_by.len());
        full_sort_exprs.extend(partition_sort_exprs.iter().cloned());
        full_sort_exprs.extend(order_by.iter().cloned());

        let mut has_float_partition_key = false;
        for expr in &partition_by {
            if matches!(
                expr.data_type(input_schema)?,
                DataType::Float16 | DataType::Float32 | DataType::Float64
            ) {
                has_float_partition_key = true;
            }
        }

        let mut builder = SchemaBuilder::with_capacity(
            input_schema.fields().len() + window_exprs.len(),
        );
        builder.extend(input_schema.fields().iter().cloned());
        for expr in &window_exprs {
            builder.push(expr.field()?);
        }
        let output_schema = Arc::new(
            builder
                .finish()
                .with_metadata(input_schema.metadata().clone()),
        );

        let radix_bits = if partition_by.is_empty() {
            0
        } else {
            DEFAULT_RADIX_BITS
        };
        let shift = level0_shift(radix_bits);

        Ok(Ok(Self {
            inner: Arc::new(WindowSinkInner {
                input_schema: Arc::clone(input_schema),
                output_schema,
                window_exprs,
                partition_by,
                order_by,
                partition_sort_exprs,
                full_sort_exprs,
                filter_exprs,
                has_float_partition_key,
                radix_bits,
                shift,
            }),
            #[cfg(test)]
            finalize_gate: None,
        }))
    }

    pub(super) fn input_schema(&self) -> &SchemaRef {
        &self.inner.input_schema
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.inner.output_schema
    }

    pub(super) fn new_state_with_spill(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> WindowState {
        let store = WindowPartitionStore::new(self.inner.radix_bits, self.inner.shift);
        WindowState {
            inner: Arc::clone(&self.inner),
            store,
            reservation,
            spill,
            hash_scratch: Vec::new(),
        }
    }

    pub(super) fn finalize(&self, state: WindowState) -> FinalizedWindow {
        FinalizedWindow {
            inner: state.inner,
            store: state.store,
            reservation: state.reservation,
            spill: state.spill,
        }
    }

    pub(super) fn apply_expressions<F>(&self, f: &mut F) -> Result<TreeNodeRecursion>
    where
        F: FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion> + ?Sized,
    {
        for expr in &self.inner.partition_by {
            if f(expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        for sort_expr in &self.inner.order_by {
            if f(&sort_expr.expr)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        for w in &self.inner.window_exprs {
            for arg in w.expressions() {
                if f(&arg)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        for flt in &self.inner.filter_exprs {
            if f(flt)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        Ok(TreeNodeRecursion::Continue)
    }

    pub(super) fn display_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "WindowSink[partition_by={}, order_by={}, exprs=[",
            self.inner.partition_by.len(),
            self.inner.order_by.len(),
        )?;
        for (i, w) in self.inner.window_exprs.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", w.name())?;
        }
        write!(f, "]]")
    }
}

struct WindowPartitionStore {
    radix_bits: u32,
    shift: u32,
    mem_chunks: Vec<RadixChunk>,
    part_non_empty: Vec<bool>,
    mem_part_bytes: Vec<usize>,
    total_mem_bytes: usize,
    spill_files: Vec<Vec<Arc<dyn SpillFile>>>,
    spilled: bool,
}

impl WindowPartitionStore {
    fn new(radix_bits: u32, shift: u32) -> Self {
        let num_parts = 1usize << radix_bits;
        Self {
            radix_bits,
            shift,
            mem_chunks: Vec::new(),
            part_non_empty: vec![false; num_parts],
            mem_part_bytes: vec![0; num_parts],
            total_mem_bytes: 0,
            spill_files: vec![Vec::new(); num_parts],
            spilled: false,
        }
    }

    fn num_partitions(&self) -> usize {
        self.mem_part_bytes.len()
    }

    fn is_empty(&self) -> bool {
        !self.spilled
            && self.mem_chunks.is_empty()
            && self.spill_files.iter().all(Vec::is_empty)
    }

    fn clear_mem_batches(&mut self) {
        self.mem_chunks.clear();
        self.part_non_empty.fill(false);
        self.mem_part_bytes.fill(0);
        self.total_mem_bytes = 0;
    }

    fn push_permuted_batch(
        &mut self,
        permuted: RecordBatch,
        ranges: &[(usize, usize)],
        reservation: &MemoryReservation,
        spill: Option<&SpillContext>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let num_rows = permuted.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let batch_bytes = batch_slice_memory_size(&permuted);
        let target_bytes = self.total_mem_bytes.saturating_add(batch_bytes);

        let in_spill_mode = self.spilled || spill.is_some_and(SpillContext::is_spilled);
        let mut should_spill = in_spill_mode && target_bytes >= SPILLED_FLUSH_CAP_BYTES;
        if !should_spill && let Err(err) = reservation.try_resize(target_bytes) {
            if spill.is_none() {
                return Err(err);
            }
            should_spill = true;
        }

        if should_spill {
            let Some(spill_ctx) = spill else {
                return Err(resources_datafusion_err!(
                    "Morsel Window spill requested without an active SpillContext"
                ));
            };
            self.spilled = true;
            spill_ctx.mark_spilled();
            #[cfg(test)]
            TEST_INGEST_SPILL_COUNT.fetch_add(1, Ordering::Relaxed);
            let num_parts = self.num_partitions();
            let writers =
                spill_ctx.get_or_init_partition_writers(num_parts, "MorselWindowSpill");
            let prev_chunks = std::mem::take(&mut self.mem_chunks);
            for (p, &(offset, len)) in ranges.iter().enumerate() {
                if tx.is_closed() {
                    self.clear_mem_batches();
                    reservation.resize(0);
                    return Ok(());
                }
                let mut batches: Vec<RecordBatch> = if self.part_non_empty[p] {
                    prev_chunks.iter().filter_map(|c| c.part_slice(p)).collect()
                } else {
                    Vec::new()
                };
                if len > 0 {
                    batches.push(permuted.slice(offset, len));
                }
                if !batches.is_empty() {
                    writers.append_batches(p, &batches)?;
                }
                self.part_non_empty[p] = false;
                self.mem_part_bytes[p] = 0;
            }
            drop(prev_chunks);
            drop(permuted);
            self.total_mem_bytes = 0;
            reservation.resize(0);
            return Ok(());
        }

        let avg_row_bytes = (batch_bytes / num_rows).max(1);
        for (p, &(_offset, len)) in ranges.iter().enumerate() {
            if len > 0 {
                self.part_non_empty[p] = true;
                self.mem_part_bytes[p] = self.mem_part_bytes[p]
                    .saturating_add(len.saturating_mul(avg_row_bytes));
            }
        }
        self.mem_chunks
            .push(RadixChunk::from_permuted(permuted, ranges));
        self.total_mem_bytes = self.total_mem_bytes.saturating_add(batch_bytes);
        Ok(())
    }

    fn combine_from(&mut self, mut other: Self) {
        debug_assert_eq!(self.radix_bits, other.radix_bits);
        debug_assert_eq!(self.shift, other.shift);
        self.spilled |= other.spilled;
        self.total_mem_bytes = self.total_mem_bytes.saturating_add(other.total_mem_bytes);
        self.mem_chunks.append(&mut other.mem_chunks);
        for p in 0..self.num_partitions() {
            self.part_non_empty[p] |= other.part_non_empty[p];
            self.mem_part_bytes[p] =
                self.mem_part_bytes[p].saturating_add(other.mem_part_bytes[p]);
            self.spill_files[p].append(&mut other.spill_files[p]);
        }
    }
}

pub(super) struct WindowState {
    inner: Arc<WindowSinkInner>,
    store: WindowPartitionStore,
    reservation: MemoryReservation,
    spill: Option<SpillContext>,
    hash_scratch: Vec<u64>,
}

impl WindowState {
    pub(super) fn add_view_spillable(
        &mut self,
        view: BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if view.is_empty() || tx.is_closed() {
            return Ok(());
        }
        let batch = view.materialize()?;
        self.add_batch_spillable(batch, tx)
    }

    pub(super) fn add_batch_spillable(
        &mut self,
        batch: RecordBatch,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 || tx.is_closed() {
            return Ok(());
        }
        if self.inner.radix_bits == 0 {
            self.store.push_permuted_batch(
                batch,
                &[(0, num_rows)],
                &self.reservation,
                self.spill.as_ref(),
                tx,
            )
        } else {
            self.inner
                .hash_partition_keys(&batch, &mut self.hash_scratch)?;
            let (perm, ranges) = radix_permute_indices(
                &self.hash_scratch,
                self.inner.shift,
                self.inner.radix_bits,
            );
            let permuted = take_record_batch(&batch, &perm)?;
            drop(batch);
            self.store.push_permuted_batch(
                permuted,
                &ranges,
                &self.reservation,
                self.spill.as_ref(),
                tx,
            )
        }
    }

    pub(super) fn merge(
        &mut self,
        other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        if tx.is_closed() {
            return Ok(false);
        }
        let transferred = other.reservation.free();
        self.reservation.grow(transferred);
        self.store.combine_from(other.store);
        Ok(true)
    }
}

pub(super) struct FinalizedWindow {
    inner: Arc<WindowSinkInner>,
    store: WindowPartitionStore,
    reservation: MemoryReservation,
    spill: Option<SpillContext>,
}

impl FinalizedWindow {
    pub(super) fn has_spilled(&self) -> bool {
        self.store.spilled || self.spill.as_ref().is_some_and(SpillContext::is_spilled)
    }

    pub(super) async fn emit(
        self,
        result_ops: ResultOpsRef,
        workers: usize,
        batch_size: usize,
        memory_pool: &Arc<dyn MemoryPool>,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<Arc<RunMetrics>>,
    ) -> Result<()> {
        let FinalizedWindow {
            inner,
            mut store,
            reservation: input_reservation,
            spill,
        } = self;

        if tx.is_closed() || store.is_empty() {
            drop(store);
            drop(input_reservation);
            return Ok(());
        }

        let num_parts = store.num_partitions();
        let shift = store.shift;
        let any_spilled =
            store.spilled || spill.as_ref().is_some_and(SpillContext::is_spilled);

        let mem_chunks = std::mem::take(&mut store.mem_chunks);
        let part_non_empty = std::mem::take(&mut store.part_non_empty);
        let mem_part_bytes = std::mem::take(&mut store.mem_part_bytes);
        let mut spill_files = std::mem::take(&mut store.spill_files);
        drop(store);

        let non_empty_parts: Vec<usize> = (0..num_parts)
            .filter(|&p| part_non_empty[p] || !spill_files[p].is_empty())
            .collect();

        if !any_spilled && non_empty_parts.is_empty() {
            drop(mem_chunks);
            drop(input_reservation);
            return Ok(());
        }

        let max_part_bytes = mem_part_bytes.iter().copied().max().unwrap_or(0);
        let parallel_workers = workers.min(non_empty_parts.len()).max(1);

        let must_spill_sequential = if any_spilled {
            true
        } else if spill.is_some() {
            // Probe with `parallel_workers` simultaneous spillable reservations
            // so `FairSpillPool` evaluates the true per-worker fair share
            // alongside `input_reservation`.
            let per_worker_probe = max_part_bytes.saturating_mul(3).max(64 * 1024);
            let probes: Vec<MemoryReservation> = (0..parallel_workers)
                .map(|_| {
                    MemoryConsumer::new("MorselWindowFinalize")
                        .with_can_spill(true)
                        .register(memory_pool)
                })
                .collect();
            let ok = probes.iter().all(|p| p.try_grow(per_worker_probe).is_ok());
            drop(probes);
            !ok
        } else {
            false
        };

        if must_spill_sequential {
            let Some(spill_ctx) = spill else {
                drop(mem_chunks);
                drop(input_reservation);
                return internal_err!("Spilled Window partitions require SpillContext");
            };
            if !mem_chunks.is_empty() {
                let writers = spill_ctx
                    .get_or_init_partition_writers(num_parts, "MorselWindowSpill");
                for (p, &has_mem) in part_non_empty.iter().enumerate() {
                    if tx.is_closed() {
                        drop(mem_chunks);
                        drop(input_reservation);
                        return Ok(());
                    }
                    if !has_mem {
                        continue;
                    }
                    let batches: Vec<RecordBatch> =
                        mem_chunks.iter().filter_map(|c| c.part_slice(p)).collect();
                    if !batches.is_empty() {
                        writers.append_batches(p, &batches)?;
                    }
                }
            }
            drop(mem_chunks);
            drop(input_reservation);

            if let Some(finished) = spill_ctx.finish_partition_writers()? {
                for (p, file_opt) in finished.into_iter().enumerate() {
                    if let Some(sf) = file_opt {
                        spill_files[p].push(sf);
                    }
                }
            }

            let ops = result_ops.ops();
            for part_files in spill_files {
                if tx.is_closed() {
                    return Ok(());
                }
                if part_files.is_empty() {
                    continue;
                }
                finalize_spilled_partition(
                    &inner,
                    part_files,
                    shift,
                    0,
                    memory_pool,
                    &spill_ctx,
                    ops,
                    batch_size,
                    &tx,
                    measurement.as_deref(),
                )
                .await?;
            }
            return Ok(());
        }

        // Parallel in-memory partition evaluation via JoinSet.
        let mem_chunks = Arc::new(mem_chunks);
        let mem_part_bytes = Arc::new(mem_part_bytes);
        let input_res = Arc::new(Mutex::new(input_reservation));
        let non_empty_parts = Arc::new(non_empty_parts);
        let next_idx = Arc::new(AtomicUsize::new(0));
        let mut join_set: JoinSet<Result<()>> = JoinSet::new();
        let can_spill = spill.is_some();

        for _ in 0..parallel_workers {
            let inner = Arc::clone(&inner);
            let mem_chunks = Arc::clone(&mem_chunks);
            let mem_part_bytes = Arc::clone(&mem_part_bytes);
            let input_res = Arc::clone(&input_res);
            let non_empty_parts = Arc::clone(&non_empty_parts);
            let next_idx = Arc::clone(&next_idx);
            let result_ops = result_ops.clone();
            let pool = Arc::clone(memory_pool);
            let spill = spill.clone();
            let tx = tx.clone();
            let measurement = measurement.clone();
            join_set.spawn(async move {
                let worker_res = MemoryConsumer::new("MorselWindowFinalize")
                    .with_can_spill(can_spill)
                    .register(&pool);
                let ops = result_ops.ops();
                loop {
                    if tx.is_closed() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    let Some(&p) = non_empty_parts.get(idx) else {
                        break;
                    };
                    let est = mem_part_bytes[p];
                    let batches: Vec<RecordBatch> =
                        mem_chunks.iter().filter_map(|c| c.part_slice(p)).collect();
                    if batches.is_empty() {
                        continue;
                    }
                    let res = evaluate_partition_batches(
                        &inner,
                        batches,
                        ops,
                        batch_size,
                        &worker_res,
                        &tx,
                        measurement.as_deref(),
                    )
                    .await;
                    worker_res.resize(0);
                    {
                        let guard = input_res.lock();
                        let cur = guard.size();
                        guard.resize(cur.saturating_sub(est));
                    }
                    if let Err(err) = res {
                        if matches!(err, DataFusionError::ResourcesExhausted(_))
                            && let Some(spill_ctx) = spill.as_ref()
                        {
                            let part_batches: Vec<RecordBatch> = mem_chunks
                                .iter()
                                .filter_map(|c| c.part_slice(p))
                                .collect();
                            let spilled = if let Some((sf, _)) = spill_batches_async(
                                &spill_ctx.manager,
                                &part_batches,
                                "MorselWindowSpill",
                                &tx,
                            )
                            .await?
                            {
                                vec![sf]
                            } else {
                                Vec::new()
                            };
                            drop(part_batches);
                            finalize_spilled_partition(
                                &inner,
                                spilled,
                                shift,
                                0,
                                &pool,
                                spill_ctx,
                                ops,
                                batch_size,
                                &tx,
                                measurement.as_deref(),
                            )
                            .await?;
                            continue;
                        }
                        return Err(err);
                    }
                }
                drop(worker_res);
                Ok(())
            });
        }

        while let Some(res) = join_set.join_next().await {
            match res {
                Ok(Ok(())) => {}
                Ok(Err(err)) => {
                    abort_and_drain(&mut join_set).await;
                    drop(mem_chunks);
                    drop(input_res);
                    return Err(err);
                }
                Err(join_err) if join_err.is_panic() => {
                    abort_and_drain(&mut join_set).await;
                    drop(mem_chunks);
                    drop(input_res);
                    std::panic::resume_unwind(join_err.into_panic());
                }
                Err(join_err) => {
                    abort_and_drain(&mut join_set).await;
                    drop(mem_chunks);
                    drop(input_res);
                    return Err(exec_datafusion_err!(
                        "Morsel window worker failed: {join_err}"
                    ));
                }
            }
        }

        drop(mem_chunks);
        drop(input_res);
        Ok(())
    }
}

async fn emit_processed_batch(
    batch: RecordBatch,
    result_ops: &[Operator],
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<bool> {
    if batch.num_rows() == 0 || tx.is_closed() {
        return Ok(!tx.is_closed());
    }
    let out = if result_ops.is_empty() {
        batch
    } else {
        apply_operators(result_ops, batch)?
    };
    if out.num_rows() == 0 {
        return Ok(!tx.is_closed());
    }
    let sent = if let Some(run) = measurement {
        metrics::send(run, None, tx, out).await
    } else {
        tx.send(out).await.is_ok()
    };
    Ok(sent)
}

/// Estimate the memory footprint of just the sliced rows in `batch`, without
/// charging the full underlying buffer size of a parent `RadixChunk` (whose
/// buffers are shared across all radix partitions and already accounted for in
/// `input_res`).
fn batch_slice_memory_size(batch: &RecordBatch) -> usize {
    batch
        .columns()
        .iter()
        .map(|col| match col.data_type() {
            DataType::Utf8View => {
                let arr = col
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .expect("Utf8View column");
                let views_bytes = arr.len() * size_of::<u128>();
                let null_bytes = arr.nulls().map_or(0, |n| n.len().div_ceil(8));
                let data_bytes: usize = arr
                    .views()
                    .iter()
                    .map(|&v| {
                        let len = (v as u32) as usize;
                        if len > 12 { len } else { 0 }
                    })
                    .sum();
                views_bytes + null_bytes + data_bytes
            }
            DataType::BinaryView => {
                let arr = col
                    .as_any()
                    .downcast_ref::<BinaryViewArray>()
                    .expect("BinaryView column");
                let views_bytes = arr.len() * size_of::<u128>();
                let null_bytes = arr.nulls().map_or(0, |n| n.len().div_ceil(8));
                let data_bytes: usize = arr
                    .views()
                    .iter()
                    .map(|&v| {
                        let len = (v as u32) as usize;
                        if len > 12 { len } else { 0 }
                    })
                    .sum();
                views_bytes + null_bytes + data_bytes
            }
            _ => col
                .to_data()
                .get_slice_memory_size()
                .unwrap_or_else(|_| col.get_array_memory_size()),
        })
        .sum()
}

async fn evaluate_partition_batches(
    inner: &WindowSinkInner,
    mut batches: Vec<RecordBatch>,
    result_ops: &[Operator],
    batch_size: usize,
    reservation: &MemoryReservation,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    if batches.is_empty() || tx.is_closed() {
        return Ok(());
    }

    let batch = if batches.len() == 1 {
        batches.pop().unwrap()
    } else {
        let est_bytes: usize = batches.iter().map(batch_slice_memory_size).sum();
        reservation.try_resize(est_bytes)?;
        concat_batches_compact_views(&inner.input_schema, &batches)?
    };
    drop(batches);
    if batch.num_rows() == 0 {
        return Ok(());
    }

    let batch_bytes = batch_slice_memory_size(&batch);
    let sorted = if inner.full_sort_exprs.is_empty() {
        reservation.try_resize(batch_bytes)?;
        batch
    } else {
        // Reserve working space for input + sorted copy during lexsort/take.
        reservation.try_resize(batch_bytes.saturating_mul(2))?;
        let sort_cols: Vec<SortColumn> = inner
            .full_sort_exprs
            .iter()
            .map(|e| e.evaluate_to_sort_column(&batch))
            .collect::<Result<Vec<_>>>()?;
        let indices = lexsort_to_indices(&sort_cols, None)?;
        let taken = take_record_batch(&batch, &indices)?;
        drop(sort_cols);
        drop(indices);
        drop(batch);
        reservation.resize(batch_slice_memory_size(&taken));
        taken
    };

    let num_rows = sorted.num_rows();
    if num_rows == 0 || tx.is_closed() {
        return Ok(());
    }

    if inner.partition_sort_exprs.is_empty() {
        evaluate_sorted_groups(
            inner,
            &sorted,
            std::slice::from_ref(&(0..num_rows)),
            result_ops,
            batch_size,
            tx,
            measurement,
        )
        .await
    } else {
        let part_cols: Vec<SortColumn> = inner
            .partition_sort_exprs
            .iter()
            .map(|e| e.evaluate_to_sort_column(&sorted))
            .collect::<Result<Vec<_>>>()?;
        let partition_ranges = evaluate_partition_ranges(num_rows, &part_cols)?;
        evaluate_sorted_groups(
            inner,
            &sorted,
            &partition_ranges,
            result_ops,
            batch_size,
            tx,
            measurement,
        )
        .await
    }
}

async fn evaluate_sorted_groups(
    inner: &WindowSinkInner,
    sorted: &RecordBatch,
    partition_ranges: &[std::ops::Range<usize>],
    result_ops: &[Operator],
    batch_size: usize,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    if partition_ranges.is_empty() {
        return Ok(());
    }
    let chunk_size = batch_size.max(1);
    let num_win = inner.window_exprs.len();
    let mut pending_win_cols: Vec<Vec<ArrayRef>> =
        (0..num_win).map(|_| Vec::new()).collect();
    let mut chunk_start: Option<usize> = None;
    let mut chunk_end: usize = 0;

    #[expect(clippy::too_many_arguments)]
    async fn flush_window_chunk(
        inner: &WindowSinkInner,
        sorted: &RecordBatch,
        start: usize,
        end: usize,
        pending_win_cols: &mut [Vec<ArrayRef>],
        chunk_size: usize,
        result_ops: &[Operator],
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<bool> {
        let total_len = end - start;
        if total_len == 0 || tx.is_closed() {
            for col_parts in pending_win_cols.iter_mut() {
                col_parts.clear();
            }
            return Ok(!tx.is_closed());
        }
        let mut combined_win: Vec<ArrayRef> = Vec::with_capacity(pending_win_cols.len());
        for col_parts in pending_win_cols.iter_mut() {
            if col_parts.len() == 1 {
                combined_win.push(col_parts.pop().unwrap());
            } else if matches!(
                col_parts[0].data_type(),
                DataType::Utf8View | DataType::BinaryView
            ) {
                let single_schema = Arc::new(arrow::datatypes::Schema::new(vec![
                    arrow::datatypes::Field::new(
                        "w",
                        col_parts[0].data_type().clone(),
                        true,
                    ),
                ]));
                let batches: Vec<RecordBatch> = col_parts
                    .drain(..)
                    .map(|col| {
                        RecordBatch::try_new(Arc::clone(&single_schema), vec![col])
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                let merged = concat_batches_compact_views(&single_schema, &batches)?;
                combined_win.push(Arc::clone(merged.column(0)));
            } else {
                let refs: Vec<&dyn Array> = col_parts.iter().map(Arc::as_ref).collect();
                let merged = concat(&refs)?;
                col_parts.clear();
                combined_win.push(merged);
            }
        }
        // Compact each emitted chunk into exact-sized arrays so downstream
        // consumers (e.g. `HashJoinBuild`, stacked `WindowSink`) do not charge
        // the full sorted partition's buffer size on every `batch_size` slice.
        fn compact_column_range(
            col: &ArrayRef,
            pos: usize,
            len: usize,
            indices: Option<&UInt32Array>,
        ) -> Result<ArrayRef> {
            let compact_views = |arr_ref: ArrayRef| -> ArrayRef {
                match arr_ref.data_type() {
                    DataType::Utf8View => {
                        let arr = arr_ref
                            .as_any()
                            .downcast_ref::<StringViewArray>()
                            .expect("Utf8View column");
                        let total_buf: usize =
                            arr.data_buffers().iter().map(|b| b.len()).sum();
                        if total_buf > arr.total_buffer_bytes_used() {
                            Arc::new(arr.gc())
                        } else {
                            arr_ref
                        }
                    }
                    DataType::BinaryView => {
                        let arr = arr_ref
                            .as_any()
                            .downcast_ref::<BinaryViewArray>()
                            .expect("BinaryView column");
                        let total_buf: usize =
                            arr.data_buffers().iter().map(|b| b.len()).sum();
                        if total_buf > arr.total_buffer_bytes_used() {
                            Arc::new(arr.gc())
                        } else {
                            arr_ref
                        }
                    }
                    _ => arr_ref,
                }
            };

            let has_buffer_overhang =
                !matches!(col.data_type(), DataType::Utf8View | DataType::BinaryView)
                    && col.get_array_memory_size()
                        > col
                            .to_data()
                            .get_slice_memory_size()
                            .unwrap_or(usize::MAX)
                            .saturating_add(64);
            if pos == 0
                && len == col.len()
                && col.to_data().offset() == 0
                && !has_buffer_overhang
            {
                return Ok(compact_views(Arc::clone(col)));
            }
            let taken = match indices {
                Some(idx) => arrow_take(col.as_ref(), idx, None)?,
                None => {
                    let idx =
                        UInt32Array::from_iter_values((pos as u32)..((pos + len) as u32));
                    arrow_take(col.as_ref(), &idx, None)?
                }
            };
            Ok(compact_views(taken))
        }

        let mut offset = 0;
        while offset < total_len {
            if tx.is_closed() {
                return Ok(false);
            }
            let take_len = (total_len - offset).min(chunk_size);
            let input_pos = start + offset;
            let input_indices =
                (input_pos > 0 || take_len < sorted.num_rows()).then(|| {
                    UInt32Array::from_iter_values(
                        (input_pos as u32)..((input_pos + take_len) as u32),
                    )
                });
            let win_indices = (offset > 0 || take_len < total_len).then(|| {
                UInt32Array::from_iter_values(
                    (offset as u32)..((offset + take_len) as u32),
                )
            });

            let mut out_cols =
                Vec::with_capacity(sorted.num_columns() + combined_win.len());
            for col in sorted.columns() {
                out_cols.push(compact_column_range(
                    col,
                    input_pos,
                    take_len,
                    input_indices.as_ref(),
                )?);
            }
            for wcol in &combined_win {
                out_cols.push(compact_column_range(
                    wcol,
                    offset,
                    take_len,
                    win_indices.as_ref(),
                )?);
            }
            offset += take_len;
            let out_batch =
                RecordBatch::try_new(Arc::clone(&inner.output_schema), out_cols)?;
            if !emit_processed_batch(out_batch, result_ops, tx, measurement).await? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    for range in partition_ranges {
        if tx.is_closed() {
            return Ok(());
        }
        let len = range.end - range.start;
        if len == 0 {
            continue;
        }
        // Flush if ranges are non-contiguous (defensive; evaluate_partition_ranges
        // always yields contiguous ranges covering 0..num_rows).
        if let Some(start) = chunk_start
            && range.start != chunk_end
        {
            if !flush_window_chunk(
                inner,
                sorted,
                start,
                chunk_end,
                &mut pending_win_cols,
                chunk_size,
                result_ops,
                tx,
                measurement,
            )
            .await?
            {
                return Ok(());
            }
            chunk_start = None;
        }

        let part_batch = sorted.slice(range.start, len);
        let win_cols = inner
            .window_exprs
            .iter()
            .map(|expr| expr.evaluate(&part_batch))
            .collect::<Result<Vec<ArrayRef>>>()?;

        if chunk_start.is_none() {
            chunk_start = Some(range.start);
        }
        chunk_end = range.end;
        for (dst, col) in pending_win_cols.iter_mut().zip(win_cols) {
            dst.push(col);
        }

        let start = chunk_start.unwrap();
        if chunk_end - start >= chunk_size {
            if !flush_window_chunk(
                inner,
                sorted,
                start,
                chunk_end,
                &mut pending_win_cols,
                chunk_size,
                result_ops,
                tx,
                measurement,
            )
            .await?
            {
                return Ok(());
            }
            chunk_start = None;
        }
    }

    if let Some(start) = chunk_start
        && !tx.is_closed()
    {
        let _ = flush_window_chunk(
            inner,
            sorted,
            start,
            chunk_end,
            &mut pending_win_cols,
            chunk_size,
            result_ops,
            tx,
            measurement,
        )
        .await?;
    }
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn finalize_spilled_partition<'a>(
    inner: &'a WindowSinkInner,
    spill_files: Vec<Arc<dyn SpillFile>>,
    shift: u32,
    depth: usize,
    memory_pool: &'a Arc<dyn MemoryPool>,
    spill: &'a SpillContext,
    result_ops: &'a [Operator],
    batch_size: usize,
    tx: &'a mpsc::Sender<RecordBatch>,
    measurement: Option<&'a RunMetrics>,
) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
    Box::pin(async move {
        if tx.is_closed() || spill_files.is_empty() {
            return Ok(());
        }

        let part_res = MemoryConsumer::new("MorselWindowSpillReplay")
            .with_can_spill(true)
            .register(memory_pool);
        let mut part_batches: Vec<RecordBatch> = Vec::new();
        let mut loaded_bytes: usize = 0;
        let mut overflowed = false;

        'files: for sf in &spill_files {
            if tx.is_closed() {
                drop(part_batches);
                drop(part_res);
                return Ok(());
            }
            let mut stream = spill
                .manager
                .read_spill_as_stream_unbuffered(Arc::clone(sf), None)?;
            while let Some(batch_res) = stream.next().await {
                if tx.is_closed() {
                    drop(part_batches);
                    drop(part_res);
                    return Ok(());
                }
                let batch = batch_res?;
                if batch.num_rows() == 0 {
                    continue;
                }
                let b_bytes = get_record_batch_memory_size(&batch);
                let next_bytes = loaded_bytes.saturating_add(b_bytes);
                if part_res.try_resize(next_bytes).is_err() {
                    overflowed = true;
                    break 'files;
                }
                loaded_bytes = next_bytes;
                part_batches.push(batch);
            }
        }

        // Verify we also have working room to concat + sort this partition.
        if !overflowed && !part_batches.is_empty() {
            let work_need = if inner.full_sort_exprs.is_empty() {
                loaded_bytes
            } else {
                loaded_bytes.saturating_mul(2)
            };
            if part_res.try_resize(work_need).is_err() {
                overflowed = true;
            }
        }

        if !overflowed {
            // Unlink partition spill files immediately before evaluating.
            drop(spill_files);
            if !part_batches.is_empty() {
                evaluate_partition_batches(
                    inner,
                    part_batches,
                    result_ops,
                    batch_size,
                    &part_res,
                    tx,
                    measurement,
                )
                .await?;
            }
            drop(part_res);
            return Ok(());
        }

        // Release all memory before recursive split or external sort fallback.
        drop(part_batches);
        drop(part_res);

        if !inner.partition_by.is_empty()
            && depth < MAX_RADIX_DEPTH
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
                    inner.hash_partition_keys(&batch, &mut hashes)?;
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
                                "MorselWindowRecursiveSpill",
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
            drop(spill_files);

            let max_sub = sub_rows.iter().copied().max().unwrap_or(0);
            if total_rows > 0 && max_sub * 20 < total_rows * 19 {
                #[cfg(test)]
                TEST_RECURSIVE_SPLIT_COUNT.fetch_add(1, Ordering::Relaxed);
                for files in sub_files {
                    if tx.is_closed() {
                        return Ok(());
                    }
                    if !files.is_empty() {
                        finalize_spilled_partition(
                            inner,
                            files,
                            next_shift,
                            depth + 1,
                            memory_pool,
                            spill,
                            result_ops,
                            batch_size,
                            tx,
                            measurement,
                        )
                        .await?;
                    }
                }
                return Ok(());
            }

            let flat: Vec<Arc<dyn SpillFile>> = sub_files.into_iter().flatten().collect();
            return finalize_sorted_spill_fallback(
                inner,
                flat,
                memory_pool,
                spill,
                result_ops,
                batch_size,
                tx,
                measurement,
            )
            .await;
        }

        if !inner.partition_by.is_empty() {
            return finalize_sorted_spill_fallback(
                inner,
                spill_files,
                memory_pool,
                spill,
                result_ops,
                batch_size,
                tx,
                measurement,
            )
            .await;
        }

        Err(resources_datafusion_err!(
            "Unpartitioned Window partition exceeded available memory pool"
        ))
    })
}

/// External sort-merge fallback when a single partitioned radix bucket still
/// exceeds `MemoryPool` after `MAX_RADIX_DEPTH` recursive splits (e.g. extreme
/// key skew or tiny pool). Produces sorted runs on `(partition_by, order_by)`,
/// merges them via [`StreamingMergeBuilder`], and evaluates one exact
/// `PARTITION BY` group at a time.
#[expect(clippy::too_many_arguments)]
async fn finalize_sorted_spill_fallback(
    inner: &WindowSinkInner,
    spill_files: Vec<Arc<dyn SpillFile>>,
    memory_pool: &Arc<dyn MemoryPool>,
    spill: &SpillContext,
    result_ops: &[Operator],
    batch_size: usize,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    let Some(ordering) = LexOrdering::new(inner.full_sort_exprs.clone()) else {
        return Err(resources_datafusion_err!(
            "Window spill fallback requires non-empty sort keys"
        ));
    };
    #[cfg(test)]
    TEST_SORTED_FALLBACK_COUNT.fetch_add(1, Ordering::Relaxed);

    // Phase 1: Sort each buffered chunk in memory and write sorted spill runs.
    let run_res = MemoryConsumer::new("MorselWindowSortedFallback")
        .with_can_spill(true)
        .register(memory_pool);
    let mut sorted_runs: Vec<SortedSpillFile> = Vec::new();
    let mut buf: Vec<RecordBatch> = Vec::new();
    let mut buf_bytes: usize = 0;

    let flush_sorted_run = |buf: &mut Vec<RecordBatch>,
                            sorted_runs: &mut Vec<SortedSpillFile>|
     -> Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        let combined = if buf.len() == 1 {
            buf.pop().unwrap()
        } else {
            let c = concat_batches_compact_views(&inner.input_schema, buf.as_slice())?;
            buf.clear();
            c
        };
        if combined.num_rows() == 0 {
            return Ok(());
        }
        let sort_cols: Vec<SortColumn> = inner
            .full_sort_exprs
            .iter()
            .map(|e| e.evaluate_to_sort_column(&combined))
            .collect::<Result<Vec<_>>>()?;
        let indices = lexsort_to_indices(&sort_cols, None)?;
        let sorted = take_record_batch(&combined, &indices)?;
        drop(sort_cols);
        drop(indices);
        drop(combined);

        let mut writer =
            SyncSpillWriter::try_new(&spill.manager, "MorselWindowSortedRun")?;
        let mut offset = 0;
        let chunk = batch_size.max(1);
        while offset < sorted.num_rows() {
            let take = (sorted.num_rows() - offset).min(chunk);
            writer.append_batch(&sorted.slice(offset, take))?;
            offset += take;
        }
        if let Some((sf, max_mem)) = writer.finish()? {
            sorted_runs.push(SortedSpillFile {
                file: sf,
                max_record_batch_memory: max_mem,
            });
        }
        Ok(())
    };

    for sf in &spill_files {
        if tx.is_closed() {
            drop(buf);
            drop(run_res);
            return Ok(());
        }
        let mut stream = spill
            .manager
            .read_spill_as_stream_unbuffered(Arc::clone(sf), None)?;
        while let Some(batch_res) = stream.next().await {
            if tx.is_closed() {
                drop(buf);
                drop(run_res);
                return Ok(());
            }
            let batch = batch_res?;
            if batch.num_rows() == 0 {
                continue;
            }
            let b_bytes = get_record_batch_memory_size(&batch);
            let next_bytes = buf_bytes.saturating_add(b_bytes);
            // Leave headroom for sorting the run before flushing.
            if !buf.is_empty()
                && run_res.try_resize(next_bytes.saturating_mul(2)).is_err()
            {
                flush_sorted_run(&mut buf, &mut sorted_runs)?;
                buf_bytes = 0;
                run_res.resize(0);
            }
            buf.push(batch);
            buf_bytes = buf_bytes.saturating_add(b_bytes);
            let _ = run_res.try_resize(buf_bytes);
        }
    }
    flush_sorted_run(&mut buf, &mut sorted_runs)?;
    drop(buf);
    drop(run_res);
    drop(spill_files);

    if sorted_runs.is_empty() || tx.is_closed() {
        return Ok(());
    }

    // Phase 2: K-way merge sorted runs and evaluate one exact PARTITION BY group at a time.
    let merge_metrics_set = ExecutionPlanMetricsSet::new();
    let merge_metrics = BaselineMetrics::new(&merge_metrics_set, 0);
    let merge_res = MemoryConsumer::new("MorselWindowSortedMerge")
        .with_can_spill(true)
        .register(memory_pool);
    let mut merged = StreamingMergeBuilder::new()
        .with_sorted_spill_files(sorted_runs)
        .with_schema(Arc::clone(&inner.input_schema))
        .with_expressions(&ordering)
        .with_metrics(merge_metrics)
        .with_batch_size(batch_size.max(1))
        .with_reservation(merge_res)
        .with_spill_manager(spill.manager.clone())
        .build()?;

    let key_fields: Vec<SortField> = inner
        .partition_sort_exprs
        .iter()
        .map(|s| {
            Ok(SortField::new_with_options(
                s.expr.data_type(&inner.input_schema)?,
                s.options,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let key_converter = RowConverter::new(key_fields)?;

    let mut cur_key: Option<OwnedRow> = None;
    let mut cur_group: Vec<RecordBatch> = Vec::new();
    let mut cur_group_bytes: usize = 0;
    let group_res = MemoryConsumer::new("MorselWindowGroupEval")
        .with_can_spill(false)
        .register(memory_pool);

    while let Some(batch_res) = merged.next().await {
        if tx.is_closed() {
            return Ok(());
        }
        let batch = batch_res?;
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        let part_cols: Vec<SortColumn> = inner
            .partition_sort_exprs
            .iter()
            .map(|e| e.evaluate_to_sort_column(&batch))
            .collect::<Result<Vec<_>>>()?;
        let ranges = evaluate_partition_ranges(n, &part_cols)?;
        let key_arrays: Vec<ArrayRef> =
            part_cols.iter().map(|c| Arc::clone(&c.values)).collect();
        let rows = key_converter.convert_columns(&key_arrays)?;

        for range in ranges {
            if tx.is_closed() {
                return Ok(());
            }
            let slice = batch.slice(range.start, range.end - range.start);
            let row_key = rows.row(range.start);
            let same_as_cur = cur_key.as_ref().is_some_and(|k| k.row() == row_key);
            if !same_as_cur && !cur_group.is_empty() {
                let group_batch = if cur_group.len() == 1 {
                    cur_group.pop().unwrap()
                } else {
                    let c =
                        concat_batches_compact_views(&inner.input_schema, &cur_group)?;
                    cur_group.clear();
                    c
                };
                cur_group_bytes = 0;
                group_res.resize(0);
                let g_len = group_batch.num_rows();
                evaluate_sorted_groups(
                    inner,
                    &group_batch,
                    std::slice::from_ref(&(0..g_len)),
                    result_ops,
                    batch_size,
                    tx,
                    measurement,
                )
                .await?;
            }
            if !same_as_cur {
                cur_key = Some(row_key.owned());
            }
            let s_bytes = batch_slice_memory_size(&slice);
            cur_group_bytes = cur_group_bytes.saturating_add(s_bytes);
            group_res.try_resize(cur_group_bytes)?;
            cur_group.push(slice);
        }
    }

    if !cur_group.is_empty() && !tx.is_closed() {
        let group_batch = if cur_group.len() == 1 {
            cur_group.pop().unwrap()
        } else {
            let c = concat_batches_compact_views(&inner.input_schema, &cur_group)?;
            cur_group.clear();
            c
        };
        group_res.resize(0);
        let g_len = group_batch.num_rows();
        evaluate_sorted_groups(
            inner,
            &group_batch,
            std::slice::from_ref(&(0..g_len)),
            result_ops,
            batch_size,
            tx,
            measurement,
        )
        .await?;
    }
    drop(group_res);
    Ok(())
}
