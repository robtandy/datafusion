// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Multi-stage pipeline DAG representation, validation, and runtime scheduler
//! for the experimental morsel engine.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{ArrayData, RecordBatch};
use arrow::datatypes::{DataType, SchemaRef};
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{
    DataFusionError, Result, ScalarValue, exec_datafusion_err, exec_err, internal_err,
};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::TaskContext;
use datafusion_execution::memory_pool::{
    MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
};
use datafusion_execution::spill_file::SpillFile;
use datafusion_expr::physical_planning_context::{ScalarSubqueryResults, SubqueryIndex};
use datafusion_expr::{Expr, LogicalPlan, Subquery};
use datafusion_physical_plan::metrics::ExecutionPlanMetricsSet;
use datafusion_physical_plan::spill::SpillManager;
use futures::StreamExt;
use indexmap::IndexSet;
use parking_lot::Mutex;
use tokio::sync::mpsc;

use super::join_filter::DynamicJoinFilterData;
use super::metrics::RunMetrics;
use super::planner::EstimatedCardinality;
use super::spill::{SpillContext, SyncSpillWriter};
use super::{BoxFuture, Operator, Pipeline, Source};

/// Identifier of an upstream materialized stage in a morsel DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct StageId(pub(super) usize);

/// Source reading finalized, pool-accounted batches from an upstream stage.
#[derive(Debug)]
pub(super) struct StageSource {
    pub(super) stage_id: StageId,
    pub(super) schema: SchemaRef,
    pub(super) ordered: bool,
}

/// Immutable specification of one intermediate stage in a morsel DAG.
#[derive(Debug)]
pub(super) struct StageSpec {
    pub(super) id: StageId,
    pub(super) label: String,
    pub(super) pipeline: Arc<Pipeline>,
    pub(super) output_schema: SchemaRef,
    pub(super) estimate: EstimatedCardinality,
    /// Per-column upper-bound distinct domain estimates aligned with `output_schema`.
    pub(super) col_domains: Vec<Option<usize>>,
    /// True if `estimate` relies on uncertain heuristics (e.g. grouped
    /// aggregate reduction, heuristic filters, or no-NDV join fallbacks).
    pub(super) is_heuristic_estimate: bool,
    /// Deduplicated direct upstream stages referenced by `pipeline` (including
    /// its nested hash join build pipelines).
    pub(super) dependencies: Vec<StageId>,
    /// Optional per-stage in-memory spill budget for shared Open-join CSE
    /// stages (applied regardless of memory pool type when tmp files are
    /// enabled, so underestimated fan-out spills instead of growing unboundedly).
    pub(super) spill_budget_bytes: Option<usize>,
}

/// Binding between an uncorrelated scalar subquery stage and its result slot.
#[derive(Debug)]
pub(super) struct ScalarSubquerySpec {
    pub(super) stage_id: StageId,
    pub(super) index: SubqueryIndex,
    pub(super) data_type: DataType,
}

/// Shared execution coordinator for uncorrelated scalar subqueries owned by a
/// `MorselExec`. Clears results once all concurrent runs finish so repeated
/// executions always compute fresh values without racing.
#[derive(Debug)]
pub(super) struct ScalarSubqueryState {
    pub(super) specs: Vec<ScalarSubquerySpec>,
    pub(super) results: ScalarSubqueryResults,
    active_runs: Mutex<usize>,
    init_lock: Arc<tokio::sync::Mutex<()>>,
}

impl ScalarSubqueryState {
    pub(super) fn new(
        specs: Vec<ScalarSubquerySpec>,
        results: ScalarSubqueryResults,
    ) -> Self {
        Self {
            specs,
            results,
            active_runs: Mutex::new(0),
            init_lock: Arc::new(tokio::sync::Mutex::new(())),
        }
    }

    pub(super) fn acquire_run(self: &Arc<Self>) -> ScalarSubqueryRunGuard {
        let mut active = self.active_runs.lock();
        *active += 1;
        ScalarSubqueryRunGuard {
            state: Arc::clone(self),
        }
    }

    pub(super) async fn populate(
        &self,
        dag: &mut DagRuntime,
        context: &Arc<TaskContext>,
        plan_metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        cancel_tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        let _guard = self.init_lock.lock().await;
        for spec in &self.specs {
            if cancel_tx.is_closed() {
                return Ok(false);
            }
            if self.results.get(spec.index).is_some() {
                dag.release_consumer(spec.stage_id);
                continue;
            }
            let empty_filters = HashMap::new();
            let Some(stage) = ensure_stage(
                spec.stage_id,
                dag,
                &empty_filters,
                context,
                plan_metrics,
                measurement,
                cancel_tx,
            )
            .await?
            else {
                return Ok(false);
            };
            let value = extract_scalar_value(&stage, &spec.data_type).await?;
            drop(stage);
            dag.release_consumer(spec.stage_id);
            self.results.set(spec.index, value)?;
        }
        Ok(true)
    }
}

pub(super) struct ScalarSubqueryRunGuard {
    state: Arc<ScalarSubqueryState>,
}

impl Drop for ScalarSubqueryRunGuard {
    fn drop(&mut self) {
        let mut active = self.state.active_runs.lock();
        *active = active.saturating_sub(1);
        if *active == 0 {
            self.state.results.clear();
        }
    }
}

async fn extract_scalar_value(
    stage: &MaterializedStage,
    data_type: &DataType,
) -> Result<ScalarValue> {
    let mut value: Option<ScalarValue> = None;
    if !stage.spill_files.is_empty()
        && let Some(mgr) = &stage.spill_manager
    {
        for sf in &stage.spill_files {
            let mut stream = mgr.read_spill_as_stream_unbuffered(Arc::clone(sf), None)?;
            while let Some(batch) = stream.next().await.transpose()? {
                if batch.num_rows() == 0 {
                    continue;
                }
                if value.is_some() || batch.num_rows() > 1 {
                    return exec_err!("Scalar subquery returned more than one row");
                }
                value = Some(ScalarValue::try_from_array(batch.column(0), 0)?);
            }
        }
    } else {
        for batch in &stage.batches {
            if batch.num_rows() == 0 {
                continue;
            }
            if value.is_some() || batch.num_rows() > 1 {
                return exec_err!("Scalar subquery returned more than one row");
            }
            value = Some(ScalarValue::try_from_array(batch.column(0), 0)?);
        }
    }
    match value {
        Some(v) => Ok(v),
        None => ScalarValue::try_from(data_type),
    }
}

/// Collect all pre-existing `MemTable` source buffer addresses across `stages`
/// once at plan construction time. Returns `None` when `stages` is empty or
/// contains no pre-existing `MemTable` buffers.
pub(super) fn collect_stage_seed_buffers(
    stages: &[StageSpec],
) -> Option<Arc<HashSet<usize>>> {
    if stages.is_empty() {
        return None;
    }
    let mut seeds = HashSet::new();
    for stage in stages {
        collect_memory_source_buffers(&stage.pipeline, &mut seeds);
    }
    (!seeds.is_empty()).then(|| Arc::new(seeds))
}

fn collect_memory_source_buffers(pipeline: &Pipeline, out: &mut HashSet<usize>) {
    match &pipeline.source {
        Source::Memory(mem) => {
            for batch in &mem.batches {
                for col in batch.columns() {
                    collect_array_data_buffers(&col.to_data(), out);
                }
            }
        }
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_memory_source_buffers(branch, out);
            }
        }
        _ => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            collect_memory_source_buffers(&probe.build_pipeline, out);
        }
    }
}

fn collect_array_data_buffers(data: &ArrayData, out: &mut HashSet<usize>) {
    if let Some(nulls) = data.nulls() {
        out.insert(nulls.buffer().data_ptr().addr().get());
    }
    for buf in data.buffers() {
        out.insert(buf.data_ptr().addr().get());
    }
    for child in data.child_data() {
        collect_array_data_buffers(child, out);
    }
}

fn visit_batch_buffers(batch: &RecordBatch, f: &mut impl FnMut(usize, usize)) {
    fn visit_data(data: &ArrayData, f: &mut impl FnMut(usize, usize)) {
        if let Some(nulls) = data.nulls() {
            let buf = nulls.buffer();
            if buf.capacity() > 0 {
                f(buf.data_ptr().addr().get(), buf.capacity());
            }
        }
        for buf in data.buffers() {
            if buf.capacity() > 0 {
                f(buf.data_ptr().addr().get(), buf.capacity());
            }
        }
        for child in data.child_data() {
            visit_data(child, f);
        }
    }
    for col in batch.columns() {
        visit_data(&col.to_data(), f);
    }
}

/// Run-wide buffer-deduplicating memory accounting for materialized intermediate
/// stages. Pre-existing `MemTable` source buffers (computed once at planning
/// time) are skipped without charging the pool, and execution-allocated buffers
/// shared across stages are charged once and released when the last referencing
/// stage drops.
#[derive(Debug)]
pub(super) struct SharedStageMemory {
    seed_buffers: Option<Arc<HashSet<usize>>>,
    inner: Mutex<SharedStageMemoryInner>,
}

#[derive(Debug)]
struct SharedStageMemoryInner {
    /// Active execution-allocated buffers: `addr -> (capacity, refcount)`.
    counted_buffers: HashMap<usize, (usize, usize)>,
    reservation: MemoryReservation,
}

impl SharedStageMemory {
    pub(super) fn new(
        seed_buffers: Option<Arc<HashSet<usize>>>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Arc<Self> {
        // Register as non-spillable (`with_can_spill(false)`), matching
        // resident hash_join / radix_agg data so `FairSpillPool` does not cap
        // in-memory stages at a narrow fair share when the pool has headroom;
        // reactive spilling on `ResourcesExhausted` and Open-join proactive
        // spill thresholds do not depend on `can_spill`.
        let reservation = MemoryConsumer::new("MorselStageOutput")
            .with_can_spill(false)
            .register(pool);
        Arc::new(Self {
            seed_buffers,
            inner: Mutex::new(SharedStageMemoryInner {
                counted_buffers: HashMap::new(),
                reservation,
            }),
        })
    }

    fn reserved(&self) -> usize {
        self.inner.lock().reservation.size()
    }

    fn is_seeded(&self, addr: usize) -> bool {
        self.seed_buffers
            .as_ref()
            .is_some_and(|seeds| seeds.contains(&addr))
    }

    fn preview_batch_delta(&self, batch: &RecordBatch) -> usize {
        let inner = self.inner.lock();
        let mut seen = HashSet::new();
        let mut delta = 0usize;
        visit_batch_buffers(batch, &mut |addr, cap| {
            if self.is_seeded(addr)
                || inner.counted_buffers.contains_key(&addr)
                || !seen.insert(addr)
            {
                return;
            }
            delta = delta.saturating_add(cap);
        });
        delta
    }

    fn try_add_batch(&self, batch: &RecordBatch) -> Result<usize> {
        let mut inner = self.inner.lock();
        let mut delta = 0usize;
        visit_batch_buffers(batch, &mut |addr, cap| {
            if self.is_seeded(addr) {
                return;
            }
            let entry = inner.counted_buffers.entry(addr).or_insert((cap, 0));
            if entry.1 == 0 {
                delta = delta.saturating_add(entry.0);
            }
            entry.1 += 1;
        });
        if delta > 0
            && let Err(err) = inner.reservation.try_grow(delta)
        {
            visit_batch_buffers(batch, &mut |addr, _| {
                if self.is_seeded(addr) {
                    return;
                }
                if let Some((_, count)) = inner.counted_buffers.get_mut(&addr) {
                    if *count <= 1 {
                        inner.counted_buffers.remove(&addr);
                    } else {
                        *count -= 1;
                    }
                }
            });
            return Err(err);
        }
        Ok(delta)
    }

    fn release_batches(&self, batches: &[RecordBatch]) {
        let mut inner = self.inner.lock();
        let mut freed = 0usize;
        for batch in batches {
            visit_batch_buffers(batch, &mut |addr, _| {
                if self.is_seeded(addr) {
                    return;
                }
                if let Some((cap, count)) = inner.counted_buffers.get_mut(&addr) {
                    if *count <= 1 {
                        let cap = *cap;
                        inner.counted_buffers.remove(&addr);
                        freed = freed.saturating_add(cap);
                    } else {
                        *count -= 1;
                    }
                }
            });
        }
        if freed > 0 {
            inner.reservation.shrink(freed);
        }
    }
}

/// Target uncompressed batch bytes per rotated spill shard so unordered
/// downstream consumers can read spilled stages across all workers in parallel
/// while keeping at most 1 open write FD during stage materialization.
const STAGE_SPILL_SHARD_BYTES: usize = 2 * 1024 * 1024;

/// Finalized, pool-accounted (or spill-backed) output batches of an
/// intermediate DAG stage.
pub(super) struct MaterializedStage {
    pub(super) batches: Vec<RecordBatch>,
    pub(super) spill_files: Vec<Arc<dyn SpillFile>>,
    pub(super) spill_manager: Option<SpillManager>,
    memory: Arc<SharedStageMemory>,
}

impl std::fmt::Debug for MaterializedStage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MaterializedStage")
            .field("batches", &self.batches.len())
            .field("spill_shards", &self.spill_files.len())
            .finish()
    }
}

impl MaterializedStage {
    fn new(memory: Arc<SharedStageMemory>) -> Self {
        Self {
            batches: Vec::new(),
            spill_files: Vec::new(),
            spill_manager: None,
            memory,
        }
    }

    fn memory_reserved(&self) -> usize {
        self.memory.reserved()
    }

    fn preview_batch_delta(&self, batch: &RecordBatch) -> usize {
        self.memory.preview_batch_delta(batch)
    }

    fn try_reserve_batch(&self, batch: &RecordBatch) -> Result<usize> {
        self.memory.try_add_batch(batch)
    }

    fn push_reserved(&mut self, batch: RecordBatch) {
        self.batches.push(batch);
    }

    fn drain_for_spill(&mut self) -> Vec<RecordBatch> {
        let drained = std::mem::take(&mut self.batches);
        self.memory.release_batches(&drained);
        drained
    }
}

impl Drop for MaterializedStage {
    fn drop(&mut self) {
        self.memory.release_batches(&self.batches);
    }
}

/// Mutable per-run DAG execution state owned exclusively by the run supervisor.
pub(super) struct DagRuntime {
    stages: Arc<Vec<StageSpec>>,
    outputs: Vec<Option<Arc<MaterializedStage>>>,
    executed: Vec<bool>,
    initial_consumer_counts: Vec<usize>,
    remaining_consumers: Vec<usize>,
    memory: Option<Arc<SharedStageMemory>>,
}

impl DagRuntime {
    pub(super) fn new(
        stages: Arc<Vec<StageSpec>>,
        consumer_counts: Vec<usize>,
        seed_buffers: Option<Arc<HashSet<usize>>>,
        pool: &Arc<dyn MemoryPool>,
    ) -> Self {
        let n = stages.len();
        let memory = (n > 0).then(|| SharedStageMemory::new(seed_buffers, pool));
        Self {
            stages,
            outputs: vec![None; n],
            executed: vec![false; n],
            initial_consumer_counts: consumer_counts.clone(),
            remaining_consumers: consumer_counts,
            memory,
        }
    }

    pub(super) fn is_shared_stage(&self, stage_id: StageId) -> bool {
        self.initial_consumer_counts
            .get(stage_id.0)
            .copied()
            .unwrap_or(0)
            > 1
    }

    #[cfg(feature = "parquet")]
    pub(super) fn stages(&self) -> &[StageSpec] {
        &self.stages
    }

    pub(super) fn release_consumer(&mut self, stage_id: StageId) {
        let rem = &mut self.remaining_consumers[stage_id.0];
        *rem = rem.saturating_sub(1);
        if *rem == 0 {
            self.outputs[stage_id.0] = None;
            if !self.executed[stage_id.0] {
                let mut ref_ids = Vec::new();
                collect_pipeline_stage_ref_ids(
                    &self.stages[stage_id.0].pipeline,
                    &mut ref_ids,
                );
                for dep in ref_ids {
                    self.release_consumer(dep);
                }
            }
        }
    }

    pub(super) fn release_source_ref(&mut self, source: &Source) {
        match source {
            Source::Stage(src) => self.release_consumer(src.stage_id),
            Source::Union(union_src) => {
                for branch in &union_src.branches {
                    self.release_pipeline_refs(branch);
                }
            }
            _ => {}
        }
    }

    pub(super) fn release_pipeline_refs(&mut self, pipeline: &Pipeline) {
        let mut ref_ids = Vec::new();
        collect_pipeline_stage_ref_ids(pipeline, &mut ref_ids);
        for dep in ref_ids {
            self.release_consumer(dep);
        }
    }
}

/// Collect all `StageSource` references inside `pipeline` and its nested join
/// build pipelines (preserving duplicates for exact per-reference counting).
pub(super) fn collect_pipeline_stage_refs(
    pipeline: &Pipeline,
    out: &mut Vec<(StageId, SchemaRef)>,
) {
    match &pipeline.source {
        Source::Stage(src) => out.push((src.stage_id, Arc::clone(&src.schema))),
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_pipeline_stage_refs(branch, out);
            }
        }
        _ => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            collect_pipeline_stage_refs(&probe.build_pipeline, out);
        }
    }
}

/// Collect all referenced `StageId`s inside `pipeline` and its nested join
/// build pipelines (preserving duplicates for exact per-reference counting).
pub(super) fn collect_pipeline_stage_ref_ids(
    pipeline: &Pipeline,
    out: &mut Vec<StageId>,
) {
    match &pipeline.source {
        Source::Stage(src) => out.push(src.stage_id),
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_pipeline_stage_ref_ids(branch, out);
            }
        }
        _ => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            collect_pipeline_stage_ref_ids(&probe.build_pipeline, out);
        }
    }
}

/// Collect deduplicated sorted upstream `StageId`s referenced by `pipeline`.
pub(super) fn collect_pipeline_stage_deps(pipeline: &Pipeline) -> Vec<StageId> {
    let mut deps = Vec::new();
    collect_pipeline_stage_ref_ids(pipeline, &mut deps);
    deps.sort_unstable();
    deps.dedup();
    deps
}

/// Count exact (non-deduplicated) `StageSource` and scalar-subquery references
/// per stage across the entire DAG. A count of `1` proves the stage has a single
/// consumer and cannot create a dependency cycle with its consumer's join builds.
#[cfg(feature = "parquet")]
pub(super) fn count_dag_stage_refs(
    stages: &[StageSpec],
    scalar_subqueries: Option<&ScalarSubqueryState>,
    root_pipeline: &Pipeline,
) -> Vec<usize> {
    let mut counts = vec![0usize; stages.len()];
    let mut ids = Vec::new();
    for stage in stages {
        ids.clear();
        collect_pipeline_stage_ref_ids(&stage.pipeline, &mut ids);
        for id in &ids {
            if id.0 < counts.len() {
                counts[id.0] += 1;
            }
        }
    }
    ids.clear();
    collect_pipeline_stage_ref_ids(root_pipeline, &mut ids);
    for id in &ids {
        if id.0 < counts.len() {
            counts[id.0] += 1;
        }
    }
    if let Some(sq_state) = scalar_subqueries {
        for spec in &sq_state.specs {
            if spec.stage_id.0 < counts.len() {
                counts[spec.stage_id.0] += 1;
            }
        }
    }
    counts
}

/// Validate DAG topology (strict topological indices, zero cycles, schema
/// compatibility) and compute per-stage reference counts.
pub(super) fn validate_dag(
    stages: &[StageSpec],
    scalar_subqueries: Option<&ScalarSubqueryState>,
    root_pipeline: &Pipeline,
) -> Result<Vec<usize>> {
    let mut consumer_counts = vec![0usize; stages.len()];

    for (idx, stage) in stages.iter().enumerate() {
        if stage.id != StageId(idx) {
            return internal_err!(
                "Morsel DAG stage id mismatch: expected {:?}, got {:?}",
                StageId(idx),
                stage.id
            );
        }
        let mut refs = Vec::new();
        collect_pipeline_stage_refs(&stage.pipeline, &mut refs);
        for (dep, schema) in &refs {
            if dep.0 >= idx {
                return internal_err!(
                    "Morsel DAG cycle or out-of-order dependency: stage {idx} depends on stage {}",
                    dep.0
                );
            }
            if schema.as_ref() != stages[dep.0].output_schema.as_ref() {
                return internal_err!(
                    "Morsel DAG schema mismatch between stage {} output and stage {idx} input",
                    dep.0
                );
            }
            consumer_counts[dep.0] += 1;
        }
        for dep in &stage.dependencies {
            if dep.0 >= idx {
                return internal_err!(
                    "Morsel DAG invalid dependency {dep:?} on stage {idx}"
                );
            }
        }
    }

    let mut root_refs = Vec::new();
    collect_pipeline_stage_refs(root_pipeline, &mut root_refs);
    for (dep, schema) in &root_refs {
        if dep.0 >= stages.len() {
            return internal_err!(
                "Morsel DAG root references out-of-bounds stage {}",
                dep.0
            );
        }
        if schema.as_ref() != stages[dep.0].output_schema.as_ref() {
            return internal_err!(
                "Morsel DAG schema mismatch between stage {} output and root input",
                dep.0
            );
        }
        consumer_counts[dep.0] += 1;
    }

    if let Some(sq_state) = scalar_subqueries {
        for spec in &sq_state.specs {
            if spec.stage_id.0 >= stages.len() {
                return internal_err!(
                    "Morsel DAG scalar subquery references out-of-bounds stage {}",
                    spec.stage_id.0
                );
            }
            if stages[spec.stage_id.0].output_schema.fields().len() != 1 {
                return internal_err!(
                    "Morsel DAG scalar subquery stage {} must output 1 column, got {}",
                    spec.stage_id.0,
                    stages[spec.stage_id.0].output_schema.fields().len()
                );
            }
            consumer_counts[spec.stage_id.0] += 1;
        }
    }

    #[cfg(feature = "parquet")]
    validate_shared_stage_dynamic_filters(stages, &consumer_counts)?;

    Ok(consumer_counts)
}

#[cfg(feature = "parquet")]
fn collect_pipeline_defined_filter_ids(
    pipeline: &Pipeline,
    stages: &[StageSpec],
    out: &mut HashSet<usize>,
) {
    match &pipeline.source {
        Source::Stage(stage_src) => {
            if let Some(spec) = stages.get(stage_src.stage_id.0) {
                collect_pipeline_defined_filter_ids(&spec.pipeline, stages, out);
            }
        }
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_pipeline_defined_filter_ids(branch, stages, out);
            }
        }
        _ => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            out.insert(probe.filter_id);
            collect_pipeline_defined_filter_ids(&probe.build_pipeline, stages, out);
        }
    }
}

/// Plan-time safety guard: a multi-consumer shared stage must never have an
/// external downstream consumer's dynamic join filter bound onto its scans or
/// upstream stages.
#[cfg(feature = "parquet")]
fn validate_shared_stage_dynamic_filters(
    stages: &[StageSpec],
    consumer_counts: &[usize],
) -> Result<()> {
    for (idx, stage) in stages.iter().enumerate() {
        if consumer_counts[idx] <= 1 {
            continue;
        }
        let mut allowed_ids = HashSet::new();
        collect_pipeline_defined_filter_ids(&stage.pipeline, stages, &mut allowed_ids);
        super::parquet::collect_pipeline_universal_filter_ids(
            &stage.pipeline,
            stages,
            &mut allowed_ids,
        );
        let mut bound_ids = HashSet::new();
        super::parquet::collect_pipeline_bound_filter_ids(
            &stage.pipeline,
            stages,
            &mut bound_ids,
        );
        for fid in bound_ids {
            if !allowed_ids.contains(&fid) {
                return internal_err!(
                    "Morsel DAG multi-consumer stage {idx} ({}) must not receive external dynamic join filter {fid}",
                    stage.label
                );
            }
        }
    }
    Ok(())
}

/// Collect all unique uncorrelated `Expr::ScalarSubquery` subqueries in
/// post-order (nested subqueries before their enclosing subqueries).
#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
pub(super) fn collect_scalar_subqueries_post_order(plan: &LogicalPlan) -> Vec<Subquery> {
    let mut seen: IndexSet<Subquery> = IndexSet::new();
    let mut ordered = Vec::new();
    collect_scalar_subqueries_rec(plan, &mut seen, &mut ordered);
    ordered
}

#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
fn collect_scalar_subqueries_rec(
    plan: &LogicalPlan,
    seen: &mut IndexSet<Subquery>,
    ordered: &mut Vec<Subquery>,
) {
    plan.apply(|node| {
        for expr in node.expressions() {
            expr.apply(|e| {
                if let Expr::ScalarSubquery(sq) = e
                    && sq.outer_ref_columns.is_empty()
                    && !seen.contains(sq)
                {
                    collect_scalar_subqueries_rec(&sq.subquery, seen, ordered);
                    if seen.insert(sq.clone()) {
                        ordered.push(sq.clone());
                    }
                }
                Ok(TreeNodeRecursion::Continue)
            })
            .expect("infallible");
        }
        Ok(TreeNodeRecursion::Continue)
    })
    .expect("infallible");
}

/// Ensure `stage_id` has been executed and materialized into `dag.outputs`,
/// propagating any already-published dynamic join filters from the consumer
/// and tracking materialized batch bytes in the run's `MemoryPool`.
pub(super) fn ensure_stage<'a>(
    stage_id: StageId,
    dag: &'a mut DagRuntime,
    published_filters: &'a HashMap<usize, Arc<DynamicJoinFilterData>>,
    context: &'a Arc<TaskContext>,
    plan_metrics: &'a ExecutionPlanMetricsSet,
    measurement: Option<&'a Arc<RunMetrics>>,
    cancel_tx: &'a mpsc::Sender<RecordBatch>,
) -> BoxFuture<'a, Result<Option<Arc<MaterializedStage>>>> {
    Box::pin(async move {
        if cancel_tx.is_closed() {
            return Ok(None);
        }
        if let Some(existing) = &dag.outputs[stage_id.0] {
            return Ok(Some(Arc::clone(existing)));
        }

        dag.executed[stage_id.0] = true;
        let stage_pipeline = Arc::clone(&dag.stages[stage_id.0].pipeline);
        let stage_label = dag.stages[stage_id.0].label.clone();

        // Phase 1: run any join build pipelines and ensure upstream stage
        // dependencies before spawning the streaming producer task.
        // Shared stages (consumer_count > 1) must never inherit a single
        // consumer's dynamic join filters, EXCEPT filter IDs proven universally
        // valid across every consumer of the shared stage.
        let mut stage_filters = if dag.is_shared_stage(stage_id) {
            #[cfg(feature = "parquet")]
            {
                let mut universal_ids = HashSet::new();
                super::parquet::collect_pipeline_universal_filter_ids(
                    &stage_pipeline,
                    dag.stages(),
                    &mut universal_ids,
                );
                if universal_ids.is_empty() {
                    HashMap::new()
                } else {
                    published_filters
                        .iter()
                        .filter(|(fid, _)| universal_ids.contains(fid))
                        .map(|(&fid, data)| (fid, Arc::clone(data)))
                        .collect()
                }
            }
            #[cfg(not(feature = "parquet"))]
            {
                HashMap::new()
            }
        } else {
            published_filters.clone()
        };
        let Some(prepared) = stage_pipeline
            .prepare_execution(
                Some(&stage_label),
                dag,
                &mut stage_filters,
                context,
                plan_metrics,
                measurement,
                cancel_tx,
            )
            .await?
        else {
            return Ok(None);
        };

        let base_cap = super::result_capacity(stage_pipeline.workers)
            .max(stage_pipeline.sink_capacity)
            .max(4);
        let channel_cap = if matches!(stage_pipeline.source, Source::Union(_))
            || matches!(stage_pipeline.sink, super::Sink::Result)
        {
            stage_pipeline
                .workers
                .get()
                .saturating_mul(4)
                .min(64)
                .max(base_cap)
        } else {
            base_cap
        };
        let (stage_tx, mut stage_rx) = mpsc::channel(channel_cap);

        let mut stage_tasks: JoinSet<Result<()>> = JoinSet::new();
        {
            let ctx = Arc::clone(context);
            let metrics = plan_metrics.clone();
            let meas = measurement.cloned();
            let cancel = cancel_tx.clone();
            stage_tasks.spawn(async move {
                stage_pipeline
                    .run_prepared_to_tx(
                        Some(&stage_label),
                        prepared,
                        &ctx,
                        &metrics,
                        meas.as_ref(),
                        stage_tx,
                        cancel,
                    )
                    .await
            });
        }

        let memory = Arc::clone(
            dag.memory
                .as_ref()
                .expect("SharedStageMemory present when stages are non-empty"),
        );
        let is_shared = dag.is_shared_stage(stage_id);
        let stage_output_schema = Arc::clone(&dag.stages[stage_id.0].output_schema);
        let spill_ctx = SpillContext::try_new(context, plan_metrics, stage_output_schema);
        // Apply proactive spilling ONLY to shared Open-join CSE stages carrying
        // an explicit `spill_budget_bytes` (single-consumer and shared blocking
        // stages keep reactive spill on `ResourcesExhausted` so stages that fit
        // in the pool stay in memory with parallel lock-free readers):
        // 1. Under finite pools, spill Open-join CSE stages at 25% of pool limit
        //    to retain headroom for producer operators and downstream consumers.
        // 2. Under any pool (including unbounded default pools), spill Open-join
        //    CSE stages once buffered bytes exceed their admitted budget.
        let budget_spill_limit = if is_shared && spill_ctx.is_some() {
            dag.stages[stage_id.0].spill_budget_bytes
        } else {
            None
        };
        let pool_spill_limit = if budget_spill_limit.is_some() {
            match context.memory_pool().memory_limit() {
                MemoryLimit::Finite(limit) => Some((limit / 4).max(256 * 1024)),
                MemoryLimit::Infinite | MemoryLimit::Unknown => None,
            }
        } else {
            None
        };
        let mut stage = MaterializedStage::new(memory);
        let mut stage_buffered_bytes = 0usize;
        let mut spill_writer: Option<(SyncSpillWriter, usize)> = None;
        let mut task_done = false;

        let write_spilled_batch =
            |batch: &RecordBatch,
             stage: &mut MaterializedStage,
             spill_writer: &mut Option<(SyncSpillWriter, usize)>,
             sc: &SpillContext|
             -> Result<()> {
                let batch_bytes = get_record_batch_memory_size(batch);
                let rotate = spill_writer.as_ref().is_some_and(|(_, written)| {
                    *written > 0
                        && written.saturating_add(batch_bytes) > STAGE_SPILL_SHARD_BYTES
                });
                if rotate
                    && let Some((mut prev, _)) = spill_writer.take()
                    && let Some((f, _)) = prev.finish()?
                {
                    stage.spill_files.push(f);
                }
                if spill_writer.is_none() {
                    *spill_writer = Some((
                        SyncSpillWriter::try_new(&sc.manager, "morsel_stage_output")?,
                        0,
                    ));
                }
                let (writer, written) = spill_writer.as_mut().unwrap();
                writer.append_batch(batch)?;
                *written = written.saturating_add(batch_bytes);
                Ok(())
            };

        let ingest_batch = |batch: RecordBatch,
                            stage: &mut MaterializedStage,
                            stage_buffered_bytes: &mut usize,
                            spill_writer: &mut Option<(SyncSpillWriter, usize)>|
         -> Result<()> {
            if spill_writer.is_some() {
                let sc = spill_ctx
                    .as_ref()
                    .expect("SpillContext present when spill_writer is active");
                return write_spilled_batch(&batch, stage, spill_writer, sc);
            }
            if pool_spill_limit.is_some() || budget_spill_limit.is_some() {
                let batch_delta = stage.preview_batch_delta(&batch);
                let proactive = pool_spill_limit.is_some_and(|lim| {
                    stage.memory_reserved().saturating_add(batch_delta) > lim
                }) || budget_spill_limit.is_some_and(|lim| {
                    stage_buffered_bytes.saturating_add(batch_delta) > lim
                });
                if proactive && let Some(sc) = spill_ctx.as_ref() {
                    let drained = stage.drain_for_spill();
                    *stage_buffered_bytes = 0;
                    for b in &drained {
                        write_spilled_batch(b, stage, spill_writer, sc)?;
                    }
                    write_spilled_batch(&batch, stage, spill_writer, sc)?;
                    sc.mark_spilled();
                    return Ok(());
                }
            }
            match stage.try_reserve_batch(&batch) {
                Ok(delta) => {
                    *stage_buffered_bytes = stage_buffered_bytes.saturating_add(delta);
                    stage.push_reserved(batch);
                    Ok(())
                }
                Err(DataFusionError::ResourcesExhausted(_)) if spill_ctx.is_some() => {
                    let sc = spill_ctx.as_ref().unwrap();
                    let drained = stage.drain_for_spill();
                    *stage_buffered_bytes = 0;
                    for b in &drained {
                        write_spilled_batch(b, stage, spill_writer, sc)?;
                    }
                    write_spilled_batch(&batch, stage, spill_writer, sc)?;
                    sc.mark_spilled();
                    Ok(())
                }
                Err(err) => Err(err),
            }
        };

        let mut recv_buf: Vec<RecordBatch> = Vec::with_capacity(16);
        loop {
            recv_buf.clear();
            if !task_done {
                tokio::select! {
                    biased;
                    _ = cancel_tx.closed() => {
                        drop(stage_rx);
                        while stage_tasks.join_next().await.is_some() {}
                        drop(spill_writer);
                        drop(stage);
                        return Ok(None);
                    }
                    result = stage_tasks.join_next() => {
                        task_done = true;
                        match result {
                            Some(Ok(Ok(()))) | None => {}
                            Some(Ok(Err(err))) => {
                                drop(stage_rx);
                                drop(spill_writer);
                                drop(stage);
                                return Err(err);
                            }
                            Some(Err(err)) if err.is_panic() => {
                                drop(stage_rx);
                                drop(spill_writer);
                                drop(stage);
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Some(Err(err)) => {
                                drop(stage_rx);
                                drop(spill_writer);
                                drop(stage);
                                return Err(exec_datafusion_err!(
                                    "Morsel stage task failed: {err}"
                                ));
                            }
                        }
                    }
                    count = stage_rx.recv_many(&mut recv_buf, 16) => {
                        if count == 0 {
                            break;
                        }
                        for batch in recv_buf.drain(..) {
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            if let Err(err) = ingest_batch(
                                batch,
                                &mut stage,
                                &mut stage_buffered_bytes,
                                &mut spill_writer,
                            ) {
                                drop(stage_rx);
                                while stage_tasks.join_next().await.is_some() {}
                                drop(spill_writer);
                                drop(stage);
                                return Err(err);
                            }
                        }
                    }
                }
            } else {
                let count = stage_rx.recv_many(&mut recv_buf, 16).await;
                if count == 0 {
                    break;
                }
                for batch in recv_buf.drain(..) {
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    if cancel_tx.is_closed() {
                        drop(stage_rx);
                        drop(spill_writer);
                        drop(stage);
                        return Ok(None);
                    }
                    if let Err(err) = ingest_batch(
                        batch,
                        &mut stage,
                        &mut stage_buffered_bytes,
                        &mut spill_writer,
                    ) {
                        drop(stage_rx);
                        drop(spill_writer);
                        drop(stage);
                        return Err(err);
                    }
                }
            }
        }

        if !task_done {
            while let Some(result) = stage_tasks.join_next().await {
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(err)) => {
                        drop(spill_writer);
                        drop(stage);
                        return Err(err);
                    }
                    Err(err) if err.is_panic() => {
                        drop(spill_writer);
                        drop(stage);
                        std::panic::resume_unwind(err.into_panic())
                    }
                    Err(err) => {
                        drop(spill_writer);
                        drop(stage);
                        return Err(exec_datafusion_err!(
                            "Morsel stage task failed: {err}"
                        ));
                    }
                }
            }
        }

        if cancel_tx.is_closed() {
            drop(spill_writer);
            drop(stage);
            return Ok(None);
        }

        if let Some((mut writer, _)) = spill_writer {
            if let Some((f, _)) = writer.finish()? {
                stage.spill_files.push(f);
            }
            if !stage.spill_files.is_empty() {
                stage.spill_manager = spill_ctx.as_ref().map(|sc| sc.manager.clone());
            }
        }

        let artifact = Arc::new(stage);
        dag.outputs[stage_id.0] = Some(Arc::clone(&artifact));
        Ok(Some(artifact))
    })
}
