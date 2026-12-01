// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Experimental, opt-in morsel execution for in-memory and Parquet queries.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use arrow::array::{BooleanArray, RecordBatch, UInt32Array};
use arrow::compute::{filter_record_batch, take_record_batch};
#[cfg(test)]
use arrow::datatypes::DataType;
use arrow::datatypes::{Schema, SchemaRef};
use async_trait::async_trait;
use datafusion_common::config::MorselMode;
use datafusion_common::instant::Instant;
use datafusion_common::nested_struct::adapt_batch_to_schema;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{Result, exec_datafusion_err, internal_err, plan_err};
use datafusion_common_runtime::{JoinSet, SpawnedTask};
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryLimit, MemoryReservation};
use datafusion_execution::spill_file::SpillFile;
use datafusion_execution::{SendableRecordBatchStream, TaskContext};
use datafusion_expr::{Expr, LogicalPlan};
use datafusion_physical_expr::expressions::Column;
#[cfg(test)]
use datafusion_physical_expr::projection::ProjectionExpr;
use datafusion_physical_expr::projection::{ProjectionExprs, Projector};
use datafusion_physical_expr::{EquivalenceProperties, LexOrdering, PhysicalExpr};
use datafusion_physical_plan::coalesce::LimitedBatchCoalescer;
use datafusion_physical_plan::execution_plan::{
    Boundedness, EmissionType, SchedulingType, apply_expression_roots,
};
use datafusion_physical_plan::metrics::{
    ExecutionPlanMetricsSet, MetricBuilder, MetricsSet,
};
use datafusion_physical_plan::spill::SpillManager;
use datafusion_physical_plan::stream::RecordBatchStreamAdapter;
use datafusion_physical_plan::{
    ChildrenPropertiesMode, DisplayAs, DisplayFormatType, ExecutionPlan, Partitioning,
    PlanProperties, ReplaceChildrenOptions,
};
use datafusion_session::{QueryPlanner, Session};
use futures::stream::{self, Stream, StreamExt};
use parking_lot::Mutex;
use tokio::sync::{Notify, Semaphore, mpsc};

#[cfg(test)]
use crate::datasource::MemTable;
use crate::physical_planner::{DefaultPhysicalPlanner, PhysicalPlanner};

mod adaptive_filter;
mod aggregate;
mod batch;
mod count;
mod cse;
mod dag;
mod fallback;
mod group_count;
mod hash_join;
mod join_filter;
mod metrics;
#[cfg(feature = "parquet")]
mod parquet;
mod planner;
mod radix;
mod radix_agg;
mod radix_join;
mod sort;
mod spill;
mod window;

use adaptive_filter::WorkerFilterState;
#[cfg(feature = "parquet")]
use adaptive_filter::{AdaptiveFilter, CompiledFilter};
use aggregate::{
    AggregateSink, AggregateState, FinalizedAggregate, LimitedAggregateCombiner,
    LimitedAggregateSink, LimitedAggregateWorkerState, LimitedDistinctSink,
    LimitedDistinctWorkerState, SharedFrozenGroups, SharedLimitedDistinct,
};
use batch::{BatchView, Selection, is_pure_column_projection};
use count::{CountSink, CountState, FinalizedCount};
#[cfg(test)]
use dag::StageId;
use dag::{
    DagRuntime, MaterializedStage, ScalarSubqueryState, StageSource, StageSpec,
    collect_stage_seed_buffers, ensure_stage, validate_dag,
};
#[cfg(feature = "parquet")]
use datafusion_datasource_parquet::{RgProbeHandle, capture_rg_handle};
#[cfg(test)]
use group_count::IntKeyType;
use group_count::{FinalizedGroupCounts, GroupCountSink, GroupCountState};
use hash_join::{
    FinalizedHashTable, FinalizedHashTableKind, HashJoinBuildSink, HashJoinBuildState,
    HashJoinProbe, OperatorStep, ProbeCursor, ProbeScratch, RadixBuildMetadata,
    ResidentRadixPartitions, SingleHashTable, build_single_table_from_packed_batches,
    load_spilled_build_partition_sync_or_async,
};
use join_filter::DynamicJoinFilterData;
pub use metrics::MorselMetrics;
use metrics::{RunMetrics, WorkerMetrics};
#[cfg(feature = "parquet")]
use parquet::{BulkFilterPlan, ClaimedWork, ParquetScan, ReadyReaders, ReadyTryClaim};
use planner::EstimatedCardinality;
use radix_agg::ResultOpsRef;
use radix_join::{LocalProbeSpill, ProbeSpillEnv, unpack_build_spill_batch};
use sort::{
    SharedSortMemory, SharedTopNThreshold, SortSink, SortState, SortedRun, TopNSink,
    TopNState,
};
use spill::SpillContext;
use window::{FinalizedWindow, WindowSink, WindowState};
#[cfg(test)]
mod tests;

const BATCHES_PER_MORSEL: usize = 4;
const COUNT_RESULT_CAPACITY: usize = 2;
const GROUP_COUNT_RESULT_CAPACITY: usize = 2;
const AGGREGATE_RESULT_CAPACITY: usize = 2;
const TOPN_RESULT_CAPACITY: usize = 2;
const SORT_RESULT_CAPACITY: usize = 2;
const LIMIT_RESULT_CAPACITY: usize = 2;
const MAX_RESULT_CAPACITY: usize = 32;
const MAX_UNION_RESULT_CAPACITY: usize = 64;
const MAX_UNION_CHANNEL_CAPACITY: usize = 128;
const MAX_CONCURRENT_UNION_PREPARE: usize = 4;

fn result_capacity(workers: NonZeroUsize) -> usize {
    workers.get().saturating_mul(2).min(MAX_RESULT_CAPACITY)
}

fn source_result_capacity(source: &Source, workers: NonZeroUsize) -> usize {
    match source {
        Source::Union(u) => workers
            .get()
            .saturating_mul(u.branches.len().clamp(2, 4))
            .min(MAX_UNION_RESULT_CAPACITY)
            .max(result_capacity(workers)),
        _ => result_capacity(workers),
    }
}

fn union_channel_capacity(
    workers: NonZeroUsize,
    branches: usize,
    sink_capacity: usize,
) -> usize {
    let min_cap = result_capacity(workers).max(sink_capacity).max(4);
    workers
        .get()
        .saturating_mul(branches.max(1))
        .saturating_mul(2)
        .min(MAX_UNION_CHANNEL_CAPACITY)
        .max(min_cap)
}

fn pipeline_uses_stage(pipeline: &Pipeline) -> bool {
    match &pipeline.source {
        Source::Stage(_) => return true,
        Source::Union(union_src)
            if union_src.branches.iter().any(|b| pipeline_uses_stage(b)) =>
        {
            return true;
        }
        _ => {}
    }
    pipeline.operators.iter().any(|op| {
        matches!(op, Operator::HashProbe(p) if pipeline_uses_stage(&p.build_pipeline))
    })
}

fn pipeline_has_build_work(pipeline: &Pipeline) -> bool {
    if pipeline.has_join() {
        return true;
    }
    match &pipeline.source {
        Source::Union(u) => u.branches.iter().any(|b| pipeline_has_build_work(b)),
        _ => false,
    }
}

fn pipeline_builds_are_small(pipeline: &Pipeline) -> bool {
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            let bp = &probe.build_pipeline;
            if bp.has_join() {
                return false;
            }
            let small = match &bp.source {
                Source::Memory(m) => m.batches.len() <= 8,
                Source::MetadataValues(_) => true,
                #[cfg(feature = "parquet")]
                Source::Parquet(s) => s.is_small_single_file_build(),
                _ => false,
            };
            if !small {
                return false;
            }
        }
    }
    match &pipeline.source {
        Source::Union(u) => u.branches.iter().all(|b| pipeline_builds_are_small(b)),
        _ => true,
    }
}

fn sink_result_capacity(sink: &Sink, workers: NonZeroUsize) -> usize {
    match sink {
        Sink::Result => result_capacity(workers),
        Sink::Count { .. } => COUNT_RESULT_CAPACITY,
        Sink::GroupCount { .. } => GROUP_COUNT_RESULT_CAPACITY,
        Sink::Aggregate { .. }
        | Sink::Window { .. }
        | Sink::LimitedDistinct { .. }
        | Sink::LimitedAggregate { .. } => AGGREGATE_RESULT_CAPACITY,
        Sink::TopN { .. } => TOPN_RESULT_CAPACITY,
        Sink::Sort { .. } => SORT_RESULT_CAPACITY,
        Sink::Limit { .. } => LIMIT_RESULT_CAPACITY,
        Sink::HashJoinBuild(_) => 1,
    }
}

/// Opt-in planner for an experimental morsel pipeline over [`MemTable`]
/// and supported Parquet listing scans (with the `parquet` feature).
/// Lowers scans, filters, and projections with synchronous scalar expressions,
/// `INNER`/`OUTER`/`SEMI`/`ANTI` hash joins and `CROSS JOIN` (two-pipeline build sink +
/// lock-free probe operator + optional unmatched/matched build child pipeline),
/// ungrouped or grouped aggregates (`COUNT`, `SUM`, `MIN`, `MAX`, `AVG`),
/// and ordered `TopN` (`ORDER BY ... LIMIT K [OFFSET O]`) or full parallel `Sort`.
/// Installing this planner explicitly opts in even when the session mode is off.
/// Unsupported queries use [`DefaultPhysicalPlanner`] unless the mode is
/// [`MorselMode::Required`], which produces a planning error instead.
/// This experiment does not provide a stable scheduling API.
///
/// ```
/// use std::num::NonZeroUsize;
/// use std::sync::Arc;
/// use datafusion::execution::{SessionStateBuilder, context::SessionContext};
/// use datafusion::morsel::MorselQueryPlanner;
///
/// let state = SessionStateBuilder::new_with_default_features()
///     .with_query_planner(Arc::new(MorselQueryPlanner::new(NonZeroUsize::new(4).unwrap())))
///     .build();
/// let ctx = SessionContext::new_with_state(state);
/// ```
#[derive(Debug)]
pub struct MorselQueryPlanner {
    workers: NonZeroUsize,
}

type BoxFuture<'a, T> = std::pin::Pin<Box<dyn Future<Output = T> + Send + 'a>>;

enum Lowering {
    Native(MorselExec),
    Unsupported(String),
}

impl MorselQueryPlanner {
    /// Set the maximum number of workers per execution of a native pipeline.
    pub fn new(workers: NonZeroUsize) -> Self {
        Self { workers }
    }
}

fn unsupported_provider_reason(table: &datafusion_common::TableReference) -> String {
    format!("unsupported table provider for {table}")
}

async fn drop_finalized_tables_parallel(
    tables: Option<Arc<Vec<Arc<FinalizedHashTable>>>>,
    workers: usize,
) {
    let Some(tables_arc) = tables else {
        return;
    };
    let Ok(tables_vec) = Arc::try_unwrap(tables_arc) else {
        return;
    };
    let total_rows: usize = tables_vec.iter().map(|t| t.num_rows()).sum();
    if workers <= 1 || total_rows < 250_000 {
        drop(tables_vec);
        return;
    }
    let mut units: Vec<SingleHashTable> = Vec::new();
    for table in tables_vec {
        units.extend(table.take_resident_drop_units());
    }
    if units.len() <= 1 {
        drop(units);
        return;
    }
    let num_tasks = workers.min(units.len());
    let chunk_size = units.len().div_ceil(num_tasks);
    let mut tasks = JoinSet::new();
    while !units.is_empty() {
        let split_at = units.len().saturating_sub(chunk_size);
        let chunk = units.split_off(split_at);
        tasks.spawn(async move {
            drop(chunk);
        });
    }
    while tasks.join_next().await.is_some() {}
}

fn assign_join_build_ids(
    operators: &mut [Operator],
    next_filter_id: &mut usize,
) -> Result<()> {
    let mut next_id = 0usize;
    for op in operators {
        if let Operator::HashProbe(probe) = op {
            let Some(p) = Arc::get_mut(probe) else {
                return internal_err!(
                    "Expected unique ownership of HashJoinProbe while assigning build IDs"
                );
            };
            p.build_id = next_id;
            p.filter_id = *next_filter_id;
            next_id += 1;
            *next_filter_id += 1;
        }
    }
    Ok(())
}

fn supported_expr(expr: &Expr) -> Result<bool> {
    use datafusion_functions::core::{
        file_row_index::FileRowIndexFunc, input_file_name::InputFileNameFunc,
    };

    Ok(!expr.exists(|expr| {
        Ok(match expr {
            Expr::ScalarFunction(fun) => {
                fun.func.as_async().is_some()
                    || fun.func.inner().is::<InputFileNameFunc>()
                    || fun.func.inner().is::<FileRowIndexFunc>()
            }
            Expr::ScalarSubquery(sq) => !sq.outer_ref_columns.is_empty(),
            Expr::Exists(_)
            | Expr::InSubquery(_)
            | Expr::SetComparison(_)
            | Expr::OuterReferenceColumn(..)
            | Expr::AggregateFunction(_)
            | Expr::WindowFunction(_)
            | Expr::GroupingSet(_)
            | Expr::Placeholder(_)
            | Expr::Unnest(_)
            | Expr::HigherOrderFunction(_)
            | Expr::Lambda(_)
            | Expr::LambdaVariable(_) => true,
            _ => false,
        })
    })?)
}

#[async_trait]
impl QueryPlanner for MorselQueryPlanner {
    async fn create_physical_plan(
        &self,
        logical_plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        let query = match logical_plan {
            LogicalPlan::Show(_) => {
                return DefaultPhysicalPlanner::default()
                    .create_physical_plan(logical_plan, session)
                    .await;
            }
            LogicalPlan::Explain(explain) if !explain.logical_optimization_succeeded => {
                return DefaultPhysicalPlanner::default()
                    .handle_explain(explain, session, None)
                    .await;
            }
            LogicalPlan::Explain(explain) => &explain.plan,
            LogicalPlan::Analyze(analyze) => &analyze.input,
            _ => logical_plan,
        };
        let exec: Arc<dyn ExecutionPlan> = match self.try_lower(query, session).await? {
            Lowering::Native(exec) => Arc::new(exec),
            Lowering::Unsupported(reason) => {
                if session.config_options().execution.morsel_mode == MorselMode::Required
                {
                    return plan_err!("morsel_mode=required: {reason}");
                }
                return fallback::create_physical_plan(logical_plan, session).await;
            }
        };
        match logical_plan {
            LogicalPlan::Explain(explain) => {
                DefaultPhysicalPlanner::default()
                    .handle_explain(explain, session, Some(&exec))
                    .await
            }
            LogicalPlan::Analyze(analyze) => Ok(DefaultPhysicalPlanner::build_analyze(
                analyze, session, exec,
            )),
            _ => Ok(exec),
        }
    }
}

#[derive(Debug)]
enum Operator {
    Filter {
        predicate: Arc<dyn PhysicalExpr>,
        projection: Option<Vec<usize>>,
    },
    Projection(Projector),
    HashProbe(Arc<HashJoinProbe>),
}

#[derive(Debug)]
enum Source {
    Memory(MemorySource),
    #[cfg_attr(not(feature = "parquet"), expect(dead_code))]
    MetadataValues(MetadataValuesSource),
    #[cfg(feature = "parquet")]
    Parquet(ParquetScan),
    Stage(StageSource),
    Union(UnionSource),
}

impl Source {
    fn schema(&self) -> &SchemaRef {
        match self {
            Self::Memory(source) => &source.schema,
            Self::MetadataValues(source) => &source.schema,
            #[cfg(feature = "parquet")]
            Self::Parquet(source) => &source.schema,
            Self::Stage(source) => &source.schema,
            Self::Union(source) => &source.schema,
        }
    }

    fn has_pushed_filter(&self) -> bool {
        match self {
            Self::Memory(_) | Self::MetadataValues(_) | Self::Stage(_) => false,
            #[cfg(feature = "parquet")]
            Self::Parquet(source) => source.pushed_predicate().is_some(),
            Self::Union(source) => {
                !source.branches.is_empty()
                    && source.branches.iter().all(|b| b.source.has_pushed_filter())
            }
        }
    }
}

#[derive(Debug)]
struct UnionSource {
    branches: Vec<Arc<Pipeline>>,
    branch_schemas: Vec<SchemaRef>,
    branch_estimates: Vec<EstimatedCardinality>,
    branch_col_domains: Vec<Vec<Option<usize>>>,
    schema: SchemaRef,
}

fn adapt_union_batch(
    batch: RecordBatch,
    target_schema: &SchemaRef,
) -> Result<RecordBatch> {
    if batch.schema().as_ref() == target_schema.as_ref() {
        return Ok(batch);
    }
    let options =
        arrow::array::RecordBatchOptions::new().with_row_count(Some(batch.num_rows()));
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(target_schema),
        batch.columns().to_vec(),
        &options,
    )?)
}

fn adapt_union_view(view: BatchView, target_schema: &SchemaRef) -> Result<BatchView> {
    if view.batch().schema().as_ref() == target_schema.as_ref() {
        return Ok(view);
    }
    let (batch, selection) = view.into_parts();
    let adapted = adapt_union_batch(batch, target_schema)?;
    BatchView::try_new(adapted, selection)
}

#[derive(Debug)]
struct MetadataValuesSource {
    table: String,
    batch: RecordBatch,
    schema: SchemaRef,
}

#[derive(Debug)]
struct MemorySource {
    table: String,
    batches: Vec<RecordBatch>,
    projection: Option<Vec<usize>>,
    schema: SchemaRef,
}

impl MemorySource {
    fn read(&self, batch: &RecordBatch) -> Result<RecordBatch> {
        let batch = match &self.projection {
            Some(columns) => batch.project(columns)?,
            None => batch.clone(),
        };
        if batch.schema().as_ref() != self.schema.as_ref() {
            adapt_batch_to_schema(batch, &self.schema)
        } else {
            Ok(batch)
        }
    }
}

fn prune_filter_input(operators: &mut [Operator], schema: &Schema) {
    let [
        Operator::Filter { projection, .. },
        Operator::Projection(projector),
    ] = operators
    else {
        return;
    };
    let columns = projector.projection().column_indices();
    if columns.len() == schema.fields().len() {
        return;
    }
    // The predicate still reads the full input; only the selected rows are
    // materialized in the narrowed schema.
    let input_projection = ProjectionExprs::from_indices(&columns, schema);
    let remap = || {
        projector
            .projection()
            .clone()
            .try_map_exprs(|expr| input_projection.project_expr(&expr))?
            .make_projector_with_schema_metadata(
                &schema.project(&columns)?,
                projector.output_schema(),
            )
    };
    if let Ok(remapped) = remap()
        && remapped.output_schema() == projector.output_schema()
    {
        *projection = Some(columns);
        *projector = remapped;
    }
}

fn filter_batch(
    batch: &RecordBatch,
    mask: &BooleanArray,
    projection: Option<&[usize]>,
) -> Result<RecordBatch> {
    if batch.num_columns() == 0 {
        count::validate_mask_length(batch, mask)?;
    }
    if mask.len() == batch.num_rows() {
        let selected = mask.true_count();
        if selected == batch.num_rows() {
            return match projection {
                Some(columns) => Ok(batch.project(columns)?),
                None => Ok(batch.clone()),
            };
        }
        if selected == 0 {
            let schema = match projection {
                Some(columns) => Arc::new(batch.schema().project(columns)?),
                None => batch.schema(),
            };
            return Ok(RecordBatch::new_empty(schema));
        }
    }
    match projection {
        Some(columns) if mask.len() == batch.num_rows() => {
            Ok(filter_record_batch(&batch.project(columns)?, mask)?)
        }
        // Validate mismatched masks on the original batch, even if no columns are kept.
        Some(columns) => Ok(filter_record_batch(batch, mask)?.project(columns)?),
        None => Ok(filter_record_batch(batch, mask)?),
    }
}

fn apply_operators_view(operators: &[Operator], view: BatchView) -> Result<BatchView> {
    let mut filters = WorkerFilterState::default();
    apply_operators_view_with_filters(operators, view, &mut filters)
}

fn apply_operators_view_with_filters(
    operators: &[Operator],
    mut view: BatchView,
    filters: &mut WorkerFilterState,
) -> Result<BatchView> {
    for (idx, operator) in operators.iter().enumerate() {
        view = match operator {
            Operator::Filter {
                predicate,
                projection,
            } => {
                let filtered = filters.evaluate_view(idx, predicate, view)?;
                match projection {
                    Some(columns) => filtered.project_columns(columns)?,
                    None => filtered,
                }
            }
            Operator::Projection(projector) => view.apply_projection(projector)?,
            Operator::HashProbe(_) => {
                return internal_err!(
                    "HashProbe must execute through join continuation driver"
                );
            }
        };
        if view.is_empty() {
            break;
        }
    }
    Ok(view)
}

fn apply_operators(operators: &[Operator], batch: RecordBatch) -> Result<RecordBatch> {
    apply_operators_view(operators, BatchView::all(batch))?.materialize()
}

fn push_view_into_coalescer(
    coalescer: &mut LimitedBatchCoalescer,
    view: BatchView,
) -> Result<()> {
    if view.is_empty() {
        return Ok(());
    }
    match view.into_parts() {
        (batch, Selection::All) => {
            coalescer.push_batch(batch)?;
        }
        (batch, Selection::Mask { bits, .. }) => {
            let mask = BooleanArray::new(bits, None);
            coalescer.push_batch_with_filter(batch, &mask)?;
        }
        (batch, selection @ Selection::Indices(_)) => {
            let materialized = BatchView::try_new(batch, selection)?.materialize()?;
            coalescer.push_batch(materialized)?;
        }
    }
    Ok(())
}

enum NarrowProjectorCache {
    Uninitialized,
    Identity,
    Narrowed {
        columns: Vec<usize>,
        schema: SchemaRef,
        projector: Projector,
    },
}

struct ResultBuffer {
    batch_size: usize,
    coalesce_source: bool,
    source_coalescer: Option<LimitedBatchCoalescer>,
    source_finished: bool,
    /// Slot `i < operators.len()` coalesces filtered input just before a non-pure
    /// `Operator::Projection` at index `i`. Slot `operators.len()` is the terminal
    /// coalescer for filtered batches reaching the `Result` sink.
    coalescers: Vec<Option<LimitedBatchCoalescer>>,
    is_pure_projection: Vec<bool>,
    filter_schemas: Vec<Option<SchemaRef>>,
    narrow_projectors: Vec<NarrowProjectorCache>,
    filters: WorkerFilterState,
    output: Option<RecordBatch>,
    next_to_finish: usize,
}

impl ResultBuffer {
    fn new(operators: &[Operator], batch_size: usize, coalesce_source: bool) -> Self {
        let has_filter = operators
            .iter()
            .any(|op| matches!(op, Operator::Filter { .. }));
        let slot_count = if has_filter { operators.len() + 1 } else { 0 };
        let op_cache_len = if has_filter { operators.len() } else { 0 };
        let is_pure_projection = if has_filter {
            operators
                .iter()
                .map(|op| {
                    matches!(op, Operator::Projection(p) if is_pure_column_projection(p))
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            batch_size,
            coalesce_source,
            source_coalescer: None,
            source_finished: !coalesce_source,
            coalescers: std::iter::repeat_with(|| None).take(slot_count).collect(),
            is_pure_projection,
            filter_schemas: std::iter::repeat_with(|| None).take(op_cache_len).collect(),
            narrow_projectors: std::iter::repeat_with(|| {
                NarrowProjectorCache::Uninitialized
            })
            .take(op_cache_len)
            .collect(),
            filters: WorkerFilterState::default(),
            output: None,
            next_to_finish: 0,
        }
    }

    fn push_input(&mut self, operators: &[Operator], batch: RecordBatch) -> Result<()> {
        if !self.coalesce_source {
            return self.push_from(operators, 0, batch);
        }
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let coalescer = self.source_coalescer.get_or_insert_with(|| {
            LimitedBatchCoalescer::new(batch.schema(), self.batch_size, None)
        });
        coalescer.push_batch(batch)?;
        Ok(())
    }

    fn push_view(&mut self, operators: &[Operator], view: BatchView) -> Result<()> {
        if view.is_empty() {
            return Ok(());
        }
        if !self.coalesce_source {
            let saw_filter = !view.is_all();
            return self.push_view_from(operators, 0, view, saw_filter);
        }
        let schema = view.schema();
        let coalescer = self.source_coalescer.get_or_insert_with(|| {
            LimitedBatchCoalescer::new(schema, self.batch_size, None)
        });
        push_view_into_coalescer(coalescer, view)
    }

    fn push_from(
        &mut self,
        operators: &[Operator],
        start: usize,
        mut batch: RecordBatch,
    ) -> Result<()> {
        if self.coalescers.is_empty() {
            for op in operators.iter().skip(start) {
                match op {
                    Operator::Projection(projector) => {
                        batch = projector.project_batch(&batch)?;
                    }
                    Operator::Filter { .. } => unreachable!(),
                    Operator::HashProbe(_) => {
                        return internal_err!(
                            "HashProbe must execute through join continuation driver"
                        );
                    }
                }
                if batch.num_rows() == 0 {
                    return Ok(());
                }
            }
            if batch.num_rows() != 0 {
                debug_assert!(self.output.is_none());
                self.output = Some(batch);
            }
            return Ok(());
        }
        self.push_view_from(operators, start, BatchView::all(batch), false)
    }

    fn ensure_narrow_projector(
        cache: &mut NarrowProjectorCache,
        projector: &Projector,
        input_schema: &Schema,
    ) {
        if !matches!(cache, NarrowProjectorCache::Uninitialized) {
            return;
        }
        let needed = projector.projection().column_indices();
        if needed.len() < input_schema.fields().len() {
            let remap = || -> Result<(SchemaRef, Projector)> {
                let narrow = ProjectionExprs::from_indices(&needed, input_schema);
                let narrow_schema = Arc::new(input_schema.project(&needed)?);
                let remapped = projector
                    .projection()
                    .clone()
                    .try_map_exprs(|expr| narrow.project_expr(&expr))?
                    .make_projector_with_schema_metadata(
                        &narrow_schema,
                        projector.output_schema(),
                    )?;
                Ok((narrow_schema, remapped))
            };
            if let Ok((schema, remapped)) = remap()
                && remapped.output_schema() == projector.output_schema()
            {
                *cache = NarrowProjectorCache::Narrowed {
                    columns: needed,
                    schema,
                    projector: remapped,
                };
                return;
            }
        }
        *cache = NarrowProjectorCache::Identity;
    }

    fn push_view_from(
        &mut self,
        operators: &[Operator],
        start: usize,
        mut view: BatchView,
        mut saw_filter: bool,
    ) -> Result<()> {
        for (index, op) in operators.iter().enumerate().skip(start) {
            match op {
                Operator::Filter {
                    predicate,
                    projection,
                } => {
                    view = self.filters.evaluate_view(index, predicate, view)?;
                    if let Some(columns) = projection {
                        let schema = match &self.filter_schemas[index] {
                            Some(s) => Arc::clone(s),
                            None => {
                                let s = Arc::new(view.batch().schema().project(columns)?);
                                self.filter_schemas[index] = Some(Arc::clone(&s));
                                s
                            }
                        };
                        view = view.project_columns_with_schema(columns, schema)?;
                    }
                    saw_filter = true;
                }
                Operator::Projection(projector) => {
                    if self.is_pure_projection.get(index).copied().unwrap_or(false) {
                        view = view.apply_projection(projector)?;
                    } else if !self.coalescers.is_empty()
                        && (saw_filter || self.coalescers[index].is_some())
                    {
                        // Narrow away filter-only columns zero-copy before coalescing,
                        // then evaluate expressions on full coalesced batches.
                        Self::ensure_narrow_projector(
                            &mut self.narrow_projectors[index],
                            projector,
                            view.batch().schema().as_ref(),
                        );
                        if let NarrowProjectorCache::Narrowed {
                            columns, schema, ..
                        } = &self.narrow_projectors[index]
                        {
                            view = view.project_columns_with_schema(
                                columns,
                                Arc::clone(schema),
                            )?;
                        }
                        if view.is_empty() {
                            return Ok(());
                        }
                        let schema = view.schema();
                        let coalescer = self.coalescers[index].get_or_insert_with(|| {
                            LimitedBatchCoalescer::new(schema, self.batch_size, None)
                        });
                        push_view_into_coalescer(coalescer, view)?;
                        return Ok(());
                    } else {
                        view = view.apply_projection(projector)?;
                    }
                }
                Operator::HashProbe(_) => {
                    return internal_err!(
                        "HashProbe must execute through join continuation driver"
                    );
                }
            }
            if view.is_empty() {
                return Ok(());
            }
        }

        if view.is_empty() {
            return Ok(());
        }
        let terminal = operators.len();
        if (saw_filter || !view.is_all()) && terminal < self.coalescers.len() {
            let schema = view.schema();
            let coalescer = self.coalescers[terminal].get_or_insert_with(|| {
                LimitedBatchCoalescer::new(schema, self.batch_size, None)
            });
            push_view_into_coalescer(coalescer, view)?;
            return Ok(());
        }
        let batch = view.materialize()?;
        if batch.num_rows() != 0 {
            debug_assert!(self.output.is_none());
            self.output = Some(batch);
        }
        Ok(())
    }

    fn next(&mut self, operators: &[Operator], eof: bool) -> Result<Option<RecordBatch>> {
        loop {
            if let Some(batch) = self.output.take() {
                return Ok(Some(batch));
            }
            // Drain downstream before feeding it again, so completed batches cannot pile up
            // behind a blocked send. At EOF finish upstream first to feed downstream tails.
            let completed =
                self.coalescers
                    .iter_mut()
                    .enumerate()
                    .rev()
                    .find_map(|(index, slot)| {
                        Some((index, slot.as_mut()?.next_completed_batch()?))
                    });
            if let Some((index, batch)) = completed {
                if index == operators.len() {
                    return Ok(Some(batch));
                }
                let projected = match &self.narrow_projectors[index] {
                    NarrowProjectorCache::Narrowed { projector, .. } => {
                        projector.project_batch(&batch)?
                    }
                    NarrowProjectorCache::Identity
                    | NarrowProjectorCache::Uninitialized => {
                        let Operator::Projection(projector) = &operators[index] else {
                            unreachable!()
                        };
                        projector.project_batch(&batch)?
                    }
                };
                if index + 1 == operators.len() {
                    if projected.num_rows() != 0 {
                        return Ok(Some(projected));
                    }
                } else {
                    self.push_view_from(
                        operators,
                        index + 1,
                        BatchView::all(projected),
                        false,
                    )?;
                }
            } else if let Some(batch) = self
                .source_coalescer
                .as_mut()
                .and_then(LimitedBatchCoalescer::next_completed_batch)
            {
                self.push_from(operators, 0, batch)?;
            } else if eof && !self.source_finished {
                if let Some(coalescer) = &mut self.source_coalescer {
                    coalescer.finish()?;
                }
                self.source_finished = true;
            } else if eof && self.next_to_finish < self.coalescers.len() {
                if let Some(coalescer) = &mut self.coalescers[self.next_to_finish] {
                    coalescer.finish()?;
                }
                self.next_to_finish += 1;
            } else {
                return Ok(None);
            }
        }
    }
}

#[derive(Debug)]
enum PostSort {
    TopN {
        sink: TopNSink,
        result_operators: Vec<Operator>,
    },
    Sort {
        sink: SortSink,
        result_operators: Vec<Operator>,
    },
}

impl PostSort {
    fn ordering_and_result_ops(&self) -> (&SchemaRef, &LexOrdering, &[Operator]) {
        match self {
            Self::TopN {
                sink,
                result_operators,
            } => (sink.input_schema(), sink.ordering(), result_operators),
            Self::Sort {
                sink,
                result_operators,
            } => (sink.input_schema(), sink.ordering(), result_operators),
        }
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let (sink_status, result_ops) = match self {
            Self::TopN {
                sink,
                result_operators,
            } => (sink.apply_expressions(f)?, result_operators.as_slice()),
            Self::Sort {
                sink,
                result_operators,
            } => (sink.apply_expressions(f)?, result_operators.as_slice()),
        };
        if sink_status == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
        apply_operator_expressions(result_ops, f)
    }

    fn display_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TopN {
                sink,
                result_operators,
            } => {
                write!(f, " -> ")?;
                sink.display_summary(f)?;
                write!(f, "; FinalizedTopNSource")?;
                display_operators(result_operators, f)
            }
            Self::Sort {
                sink,
                result_operators,
            } => {
                write!(f, " -> ")?;
                sink.display_summary(f)?;
                write!(f, "; FinalizedSortSource")?;
                display_operators(result_operators, f)
            }
        }
    }
}

#[derive(Debug)]
enum Sink {
    Result,
    Count {
        sink: CountSink,
        result_operators: Vec<Operator>,
        post_sort: Option<PostSort>,
    },
    GroupCount {
        sink: GroupCountSink,
        result_operators: Vec<Operator>,
        post_sort: Option<PostSort>,
    },
    Aggregate {
        sink: AggregateSink,
        result_operators: Vec<Operator>,
        post_sort: Option<PostSort>,
    },
    Window {
        sink: WindowSink,
        result_operators: Vec<Operator>,
        post_sort: Option<PostSort>,
    },
    LimitedDistinct {
        sink: LimitedDistinctSink,
        result_operators: Vec<Operator>,
    },
    LimitedAggregate {
        sink: LimitedAggregateSink,
        result_operators: Vec<Operator>,
    },
    TopN {
        sink: TopNSink,
        result_operators: Vec<Operator>,
    },
    Sort {
        sink: SortSink,
        result_operators: Vec<Operator>,
    },
    Limit {
        skip: usize,
        fetch: Option<usize>,
        result_operators: Vec<Operator>,
    },
    HashJoinBuild(Arc<HashJoinBuildSink>),
}

impl Sink {
    fn is_zero_fetch(&self) -> bool {
        match self {
            Self::Limit { fetch: Some(0), .. } => true,
            Self::LimitedDistinct { sink, .. } => sink.fetch() == 0,
            Self::LimitedAggregate { sink, .. } => sink.fetch() == 0,
            _ => false,
        }
    }

    fn can_attach_post_sort(&self) -> bool {
        matches!(
            self,
            Self::Count {
                post_sort: None,
                ..
            } | Self::GroupCount {
                post_sort: None,
                ..
            } | Self::Aggregate {
                post_sort: None,
                ..
            } | Self::Window {
                post_sort: None,
                ..
            }
        )
    }

    fn attach_post_sort(&mut self, ps: PostSort) {
        match self {
            Self::Count { post_sort, .. }
            | Self::GroupCount { post_sort, .. }
            | Self::Aggregate { post_sort, .. }
            | Self::Window { post_sort, .. } => {
                *post_sort = Some(ps);
            }
            _ => unreachable!("can_attach_post_sort checked before attach_post_sort"),
        }
    }

    fn extend_result_operators(&mut self, ops: Vec<Operator>) -> Result<()> {
        match self {
            Self::Count {
                result_operators,
                post_sort,
                ..
            }
            | Self::GroupCount {
                result_operators,
                post_sort,
                ..
            }
            | Self::Aggregate {
                result_operators,
                post_sort,
                ..
            }
            | Self::Window {
                result_operators,
                post_sort,
                ..
            } => {
                if let Some(ps) = post_sort {
                    match ps {
                        PostSort::TopN {
                            result_operators: ps_ops,
                            ..
                        }
                        | PostSort::Sort {
                            result_operators: ps_ops,
                            ..
                        } => ps_ops.extend(ops),
                    }
                } else {
                    result_operators.extend(ops);
                }
                Ok(())
            }
            Self::TopN {
                result_operators, ..
            }
            | Self::Sort {
                result_operators, ..
            }
            | Self::Limit {
                result_operators, ..
            }
            | Self::LimitedDistinct {
                result_operators, ..
            }
            | Self::LimitedAggregate {
                result_operators, ..
            } => {
                result_operators.extend(ops);
                Ok(())
            }
            Self::Result | Self::HashJoinBuild(_) => {
                internal_err!("Cannot attach result operators to non-blocking sink")
            }
        }
    }

    fn root_sort_ordering(&self) -> Option<(&SchemaRef, &LexOrdering, &[Operator])> {
        match self {
            Self::TopN {
                sink,
                result_operators,
            } => Some((sink.input_schema(), sink.ordering(), result_operators)),
            Self::Sort {
                sink,
                result_operators,
            } => Some((sink.input_schema(), sink.ordering(), result_operators)),
            Self::Count {
                post_sort: Some(ps),
                ..
            }
            | Self::GroupCount {
                post_sort: Some(ps),
                ..
            }
            | Self::Aggregate {
                post_sort: Some(ps),
                ..
            }
            | Self::Window {
                post_sort: Some(ps),
                ..
            } => Some(ps.ordering_and_result_ops()),
            Self::Result
            | Self::Count {
                post_sort: None, ..
            }
            | Self::GroupCount {
                post_sort: None, ..
            }
            | Self::Aggregate {
                post_sort: None, ..
            }
            | Self::Window {
                post_sort: None, ..
            }
            | Self::Limit { .. }
            | Self::LimitedDistinct { .. }
            | Self::LimitedAggregate { .. }
            | Self::HashJoinBuild(_) => None,
        }
    }
}

enum WorkerSinkMemory {
    Reservation(MemoryReservation),
    SpillableReservation(MemoryReservation, Option<SpillContext>),
    LimitedDistinct(Arc<SharedLimitedDistinct>, MemoryReservation),
    LimitedAggregate(
        Arc<SharedFrozenGroups>,
        MemoryReservation,
        Option<SpillContext>,
    ),
    TopN(
        MemoryReservation,
        Option<SpillContext>,
        Option<Arc<SharedTopNThreshold>>,
    ),
    HashJoinBuild(
        MemoryReservation,
        Option<SpillContext>,
        Option<SpillContext>,
    ),
    SharedSort(Arc<SharedSortMemory>, Option<SpillContext>),
}

impl WorkerSinkMemory {
    fn into_spillable_reservation(self) -> (MemoryReservation, Option<SpillContext>) {
        match self {
            Self::SpillableReservation(r, spill) => (r, spill),
            Self::Reservation(r) => (r, None),
            Self::LimitedDistinct(..)
            | Self::LimitedAggregate(..)
            | Self::TopN(..)
            | Self::HashJoinBuild(..)
            | Self::SharedSort(..) => {
                panic!("expected MemoryReservation")
            }
        }
    }

    fn into_limited_distinct(self) -> (Arc<SharedLimitedDistinct>, MemoryReservation) {
        match self {
            Self::LimitedDistinct(shared, r) => (shared, r),
            _ => panic!("expected LimitedDistinct memory"),
        }
    }

    fn into_limited_aggregate(
        self,
    ) -> (
        Arc<SharedFrozenGroups>,
        MemoryReservation,
        Option<SpillContext>,
    ) {
        match self {
            Self::LimitedAggregate(shared, r, spill) => (shared, r, spill),
            _ => panic!("expected LimitedAggregate memory"),
        }
    }

    fn into_topn(
        self,
    ) -> (
        MemoryReservation,
        Option<SpillContext>,
        Option<Arc<SharedTopNThreshold>>,
    ) {
        match self {
            Self::TopN(r, spill, threshold) => (r, spill, threshold),
            Self::SpillableReservation(r, spill) => (r, spill, None),
            Self::Reservation(r) => (r, None, None),
            Self::LimitedDistinct(..)
            | Self::LimitedAggregate(..)
            | Self::HashJoinBuild(..)
            | Self::SharedSort(..) => {
                panic!("expected TopN reservation")
            }
        }
    }

    fn into_hash_join_build(
        self,
    ) -> (
        MemoryReservation,
        Option<SpillContext>,
        Option<SpillContext>,
    ) {
        match self {
            Self::HashJoinBuild(r, bs, nks) => (r, bs, nks),
            Self::Reservation(r) => (r, None, None),
            Self::SpillableReservation(..)
            | Self::LimitedDistinct(..)
            | Self::LimitedAggregate(..)
            | Self::TopN(..)
            | Self::SharedSort(..) => {
                panic!("expected HashJoinBuild reservation")
            }
        }
    }

    fn into_shared_sort(self) -> (Arc<SharedSortMemory>, Option<SpillContext>) {
        match self {
            Self::SharedSort(s, spill) => (s, spill),
            Self::Reservation(_)
            | Self::SpillableReservation(..)
            | Self::LimitedDistinct(..)
            | Self::LimitedAggregate(..)
            | Self::TopN(..)
            | Self::HashJoinBuild(..) => {
                panic!("expected SharedSortMemory")
            }
        }
    }
}

enum WorkerSink {
    Result(Box<ResultBuffer>),
    Count(CountState),
    GroupCount(Box<GroupCountState>),
    Aggregate(Box<AggregateState>),
    Window(Box<WindowState>),
    LimitedDistinct(Box<LimitedDistinctWorkerState>),
    LimitedAggregate(Box<LimitedAggregateWorkerState>),
    TopN(Box<TopNState>),
    Sort(Box<SortState>),
    HashJoinBuild(Box<HashJoinBuildState>),
}

impl WorkerSink {
    fn is_early_stopped(&self) -> bool {
        match self {
            Self::LimitedDistinct(local) => local.is_stopped(),
            _ => false,
        }
    }
}

enum WorkerState {
    None,
    Count(CountState),
    GroupCount(Box<GroupCountState>),
    Aggregate(Box<AggregateState>),
    Window(Box<WindowState>),
    LimitedAggregate(Box<LimitedAggregateWorkerState>),
    SortedRuns(Vec<SortedRun>),
    HashJoinBuild(Box<HashJoinBuildState>),
}

struct JoinWorkerState {
    tables: Arc<Vec<Arc<FinalizedHashTable>>>,
    resident_tables: Vec<Option<Arc<ResidentRadixPartitions>>>,
    local_probe_spills: Vec<Option<LocalProbeSpill>>,
    probe_spill_env: Option<ProbeSpillEnv>,
    scratch: ProbeScratch,
    probe_reservation: MemoryReservation,
    filters: WorkerFilterState,
}

impl JoinWorkerState {
    fn new(
        tables: Arc<Vec<Arc<FinalizedHashTable>>>,
        probe_reservation: MemoryReservation,
        probe_spill_env: Option<ProbeSpillEnv>,
    ) -> Self {
        let resident_tables = tables.iter().map(|t| t.clone_resident()).collect();
        let local_probe_spills = tables
            .iter()
            .map(|t| {
                t.has_spilled_partitions()
                    .then(|| LocalProbeSpill::new(t.num_radix_partitions()))
            })
            .collect();
        Self {
            tables,
            resident_tables,
            local_probe_spills,
            probe_spill_env,
            scratch: ProbeScratch::default(),
            probe_reservation,
            filters: WorkerFilterState::default(),
        }
    }

    fn finish_probe_spills(&mut self) -> Result<()> {
        for lps_opt in &mut self.local_probe_spills {
            if let Some(lps) = lps_opt.take() {
                lps.finish_into(&self.probe_reservation)?;
            }
        }
        self.resident_tables.clear();
        Ok(())
    }
}

struct JoinContext {
    tables: Arc<Vec<Arc<FinalizedHashTable>>>,
    probe_reservation: MemoryReservation,
    probe_spill_env: Option<ProbeSpillEnv>,
}

enum BuildRunOutcome {
    Ready {
        tables: Arc<Vec<Arc<FinalizedHashTable>>>,
        short_circuit_op: Option<usize>,
    },
    ShortCircuitAll,
    Cancelled,
}

struct BuildEmissionTargets<'a> {
    combined_count: Option<&'a mut CountState>,
    combined_group: Option<&'a mut Option<GroupCountState>>,
    combined_agg: Option<&'a mut Option<AggregateState>>,
    combined_window: Option<&'a mut Option<WindowState>>,
    combined_limited_agg: Option<&'a mut Option<LimitedAggregateCombiner>>,
    shared_limited_distinct: Option<&'a Arc<SharedLimitedDistinct>>,
    shared_frozen_groups: Option<&'a Arc<SharedFrozenGroups>>,
    sorted_runs: Option<&'a mut Vec<SortedRun>>,
    combined_build: Option<&'a mut HashJoinBuildState>,
    sink_reservation: Option<&'a MemoryReservation>,
    sink_spill: Option<&'a SpillContext>,
    build_spill: Option<&'a SpillContext>,
    null_key_spill: Option<&'a SpillContext>,
    shared_sort_memory: Option<&'a Arc<SharedSortMemory>>,
    sort_spill: Option<&'a SpillContext>,
}

type WorkerTail = (Vec<RecordBatch>, WorkerMetrics);

#[derive(Clone)]
struct WorkerOutput {
    tx: mpsc::Sender<RecordBatch>,
    batch_size: usize,
    tails: Arc<Mutex<Vec<WorkerTail>>>,
}

#[derive(Debug)]
enum CountStrategy<'a> {
    DirectRows,
    DirectMask(&'a Arc<dyn PhysicalExpr>),
    General,
}

#[derive(Debug)]
enum GroupCountStrategy<'a> {
    DirectColumn(usize),
    DirectMask {
        predicate: &'a Arc<dyn PhysicalExpr>,
        key_index: usize,
    },
    General(usize),
}

fn plain_column_index(projector: &Projector, output_index: usize) -> Option<usize> {
    let exprs = projector.projection().as_ref();
    if exprs.iter().all(|p| p.expr.is::<Column>()) {
        exprs
            .get(output_index)?
            .expr
            .downcast_ref::<Column>()
            .map(Column::index)
    } else {
        None
    }
}

fn apply_operator_expressions(
    operators: &[Operator],
    f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
) -> Result<TreeNodeRecursion> {
    for operator in operators {
        let status = match operator {
            Operator::Filter { predicate, .. } => {
                apply_expression_roots(std::iter::once(predicate), f)?
            }
            Operator::Projection(projector) => {
                apply_expression_roots(projector.projection().iter().map(|e| &e.expr), f)?
            }
            Operator::HashProbe(probe) => probe.apply_expressions(f)?,
        };
        if status == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
    }
    Ok(TreeNodeRecursion::Continue)
}

async fn abort_and_drain<T: 'static>(tasks: &mut JoinSet<T>) {
    tasks.abort_all();
    while tasks.join_next().await.is_some() {}
}

#[derive(Debug)]
struct UnionBatchQueueInner {
    batches: VecDeque<RecordBatch>,
    closed: bool,
    cancelled: bool,
}

enum UnionChannelPop {
    Batch(RecordBatch),
    Pending,
    Closed,
}

struct UnionBatchQueue {
    inner: Mutex<UnionBatchQueueInner>,
    slots: Semaphore,
    wake: Arc<Notify>,
    cancel_notify: Notify,
    cancelled: AtomicBool,
}

impl UnionBatchQueue {
    fn new(capacity: usize, wake: Arc<Notify>) -> Arc<Self> {
        let cap = capacity.max(1);
        Arc::new(Self {
            inner: Mutex::new(UnionBatchQueueInner {
                batches: VecDeque::with_capacity(cap),
                closed: false,
                cancelled: false,
            }),
            slots: Semaphore::new(cap),
            wake,
            cancel_notify: Notify::new(),
            cancelled: AtomicBool::new(false),
        })
    }

    async fn send(&self, batch: RecordBatch) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return false;
        }
        let Ok(permit) = self.slots.acquire().await else {
            return false;
        };
        let mut inner = self.inner.lock();
        if inner.cancelled {
            return false;
        }
        inner.batches.push_back(batch);
        permit.forget();
        self.wake.notify_one();
        true
    }

    fn try_pop(&self) -> UnionChannelPop {
        let mut inner = self.inner.lock();
        if inner.cancelled {
            return UnionChannelPop::Closed;
        }
        if let Some(batch) = inner.batches.pop_front() {
            drop(inner);
            self.slots.add_permits(1);
            UnionChannelPop::Batch(batch)
        } else if inner.closed {
            UnionChannelPop::Closed
        } else {
            UnionChannelPop::Pending
        }
    }

    fn finish_producers(&self) {
        let mut inner = self.inner.lock();
        inner.closed = true;
        self.wake.notify_waiters();
    }

    fn cancel(&self) {
        let mut inner = self.inner.lock();
        if inner.cancelled {
            return;
        }
        inner.cancelled = true;
        inner.closed = true;
        self.cancelled.store(true, Ordering::Release);
        inner.batches.clear();
        self.slots.close();
        self.cancel_notify.notify_waiters();
        self.wake.notify_waiters();
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

struct UnionRunner {
    branch_tasks: JoinSet<Result<()>>,
    branch_cancel_rx: Option<mpsc::Receiver<RecordBatch>>,
    forwarder: Option<SpawnedTask<()>>,
    queue: Option<Arc<UnionBatchQueue>>,
}

impl UnionRunner {
    fn start_into_queue(
        branches: Vec<(usize, Arc<Pipeline>, PreparedPipeline)>,
        label_prefix: Option<&str>,
        context: &Arc<TaskContext>,
        metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        channel_cap: usize,
        wake: Arc<Notify>,
    ) -> (Self, Arc<UnionBatchQueue>) {
        let mpsc_cap = (channel_cap / 2).max(4);
        let queue_cap = (channel_cap - mpsc_cap).max(4);
        let (union_tx, mut union_rx) = mpsc::channel(mpsc_cap);
        let (branch_cancel_tx, branch_cancel_rx) = mpsc::channel(1);
        let queue = UnionBatchQueue::new(queue_cap, wake);
        let mut branch_tasks: JoinSet<Result<()>> = JoinSet::new();
        for (idx, branch, branch_prepared) in branches {
            let branch_label = match label_prefix {
                Some(prefix) => format!("{prefix}.union_{idx}"),
                None => format!("union_{idx}"),
            };
            let ctx = Arc::clone(context);
            let metrics = metrics.clone();
            let meas = measurement.cloned();
            let branch_tx = union_tx.clone();
            let local_cancel = branch_cancel_tx.clone();
            branch_tasks.spawn(async move {
                branch
                    .run_prepared_to_tx(
                        Some(&branch_label),
                        branch_prepared,
                        &ctx,
                        &metrics,
                        meas.as_ref(),
                        branch_tx,
                        local_cancel,
                    )
                    .await
            });
        }
        drop(union_tx);
        let q = Arc::clone(&queue);
        let forwarder = SpawnedTask::spawn(async move {
            loop {
                let cancelled = q.cancel_notify.notified();
                tokio::pin!(cancelled);
                cancelled.as_mut().enable();
                if q.is_cancelled() {
                    break;
                }
                let maybe_batch = tokio::select! {
                    biased;
                    _ = cancelled => break,
                    item = union_rx.recv() => item,
                };
                let Some(batch) = maybe_batch else {
                    break;
                };
                if batch.num_rows() == 0 {
                    continue;
                }
                if !q.send(batch).await {
                    break;
                }
            }
            drop(union_rx);
            q.finish_producers();
        });
        (
            Self {
                branch_tasks,
                branch_cancel_rx: Some(branch_cancel_rx),
                forwarder: Some(forwarder),
                queue: Some(Arc::clone(&queue)),
            },
            queue,
        )
    }

    fn start_direct_to_tx(
        branches: Vec<(usize, Arc<Pipeline>, PreparedPipeline)>,
        label_prefix: Option<&str>,
        context: &Arc<TaskContext>,
        metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        out_tx: &mpsc::Sender<RecordBatch>,
    ) -> Self {
        let (branch_cancel_tx, branch_cancel_rx) = mpsc::channel(1);
        let mut branch_tasks: JoinSet<Result<()>> = JoinSet::new();
        for (idx, branch, branch_prepared) in branches {
            let branch_label = match label_prefix {
                Some(prefix) => format!("{prefix}.union_{idx}"),
                None => format!("union_{idx}"),
            };
            let ctx = Arc::clone(context);
            let metrics = metrics.clone();
            let meas = measurement.cloned();
            let branch_tx = out_tx.clone();
            let local_cancel = branch_cancel_tx.clone();
            branch_tasks.spawn(async move {
                branch
                    .run_prepared_to_tx(
                        Some(&branch_label),
                        branch_prepared,
                        &ctx,
                        &metrics,
                        meas.as_ref(),
                        branch_tx,
                        local_cancel,
                    )
                    .await
            });
        }
        Self {
            branch_tasks,
            branch_cancel_rx: Some(branch_cancel_rx),
            forwarder: None,
            queue: None,
        }
    }

    async fn finish_forwarder(&mut self) {
        if let Some(fwd) = self.forwarder.take() {
            let _ = fwd.join().await;
        }
    }

    async fn cancel_and_drain(&mut self) {
        if let Some(q) = &self.queue {
            q.cancel();
        }
        drop(self.branch_cancel_rx.take());
        drop(self.forwarder.take());
        while self.branch_tasks.join_next().await.is_some() {}
    }
}

impl Drop for UnionRunner {
    fn drop(&mut self) {
        if let Some(q) = &self.queue {
            q.cancel();
        }
        drop(self.forwarder.take());
    }
}

fn is_direct_stealable_union_branch(
    branch: &Pipeline,
    prepared: &PreparedPipeline,
) -> bool {
    if !matches!(branch.sink, Sink::Result)
        || matches!(branch.source, Source::Union(_))
        || prepared.skip_all
        || prepared.short_circuit_op.is_some()
    {
        return false;
    }
    if let Some(tables) = &prepared.finalized_tables {
        for op in &branch.operators {
            if let Operator::HashProbe(probe) = op {
                #[cfg(test)]
                if probe.build_emit_gate.is_some() {
                    return false;
                }
                let table = &tables[probe.build_id];
                if !table.is_empty()
                    && (probe.needs_build_emission() || table.has_spilled_partitions())
                {
                    return false;
                }
            }
        }
    }
    true
}

enum DirectUnionSource {
    Memory {
        next: AtomicUsize,
    },
    MetadataValues {
        claimed: AtomicBool,
    },
    StageInMemory {
        stage: Arc<MaterializedStage>,
        next: AtomicUsize,
        sequential: bool,
    },
    StageSpilled {
        stage: Arc<MaterializedStage>,
        spill_manager: SpillManager,
        next: AtomicUsize,
        sequential: bool,
    },
    #[cfg(feature = "parquet")]
    Parquet {
        ready: ReadyReaders,
        bulk_plan: Option<Arc<BulkFilterPlan>>,
    },
}

enum DirectBranchClaim {
    Memory {
        start: usize,
        end: usize,
    },
    MetadataValues,
    StageInMemory {
        start: usize,
        end: usize,
    },
    StageSpilled {
        start: usize,
        end: usize,
    },
    #[cfg(feature = "parquet")]
    Parquet(ClaimedWork),
}

enum DirectTryClaim {
    Work(DirectBranchClaim),
    #[cfg(feature = "parquet")]
    Pending,
    Exhausted,
}

struct DirectUnionBranch {
    pipeline: Arc<Pipeline>,
    label: String,
    finalized_tables: Option<Arc<Vec<Arc<FinalizedHashTable>>>>,
    source: DirectUnionSource,
}

impl DirectUnionBranch {
    fn try_claim(&self) -> DirectTryClaim {
        match &self.source {
            DirectUnionSource::Memory { next } => {
                let Source::Memory(source) = &self.pipeline.source else {
                    unreachable!()
                };
                let start = next.fetch_add(BATCHES_PER_MORSEL, Ordering::Relaxed);
                if start >= source.batches.len() {
                    DirectTryClaim::Exhausted
                } else {
                    let end = (start + BATCHES_PER_MORSEL).min(source.batches.len());
                    DirectTryClaim::Work(DirectBranchClaim::Memory { start, end })
                }
            }
            DirectUnionSource::MetadataValues { claimed } => {
                if claimed.swap(true, Ordering::Relaxed) {
                    DirectTryClaim::Exhausted
                } else {
                    DirectTryClaim::Work(DirectBranchClaim::MetadataValues)
                }
            }
            DirectUnionSource::StageInMemory {
                stage,
                next,
                sequential,
            } => {
                if stage.batches.is_empty() {
                    return DirectTryClaim::Exhausted;
                }
                let stride = if *sequential {
                    stage.batches.len().max(1)
                } else {
                    BATCHES_PER_MORSEL
                };
                let start = next.fetch_add(stride, Ordering::Relaxed);
                if start >= stage.batches.len() {
                    DirectTryClaim::Exhausted
                } else {
                    let end = (start + stride).min(stage.batches.len());
                    DirectTryClaim::Work(DirectBranchClaim::StageInMemory { start, end })
                }
            }
            DirectUnionSource::StageSpilled {
                stage,
                next,
                sequential,
                ..
            } => {
                if stage.spill_files.is_empty() {
                    return DirectTryClaim::Exhausted;
                }
                let stride = if *sequential {
                    stage.spill_files.len().max(1)
                } else {
                    1
                };
                let start = next.fetch_add(stride, Ordering::Relaxed);
                if start >= stage.spill_files.len() {
                    DirectTryClaim::Exhausted
                } else {
                    let end = (start + stride).min(stage.spill_files.len());
                    DirectTryClaim::Work(DirectBranchClaim::StageSpilled { start, end })
                }
            }
            #[cfg(feature = "parquet")]
            DirectUnionSource::Parquet { ready, .. } => match ready.try_claim() {
                ReadyTryClaim::Work(w) => {
                    DirectTryClaim::Work(DirectBranchClaim::Parquet(w))
                }
                ReadyTryClaim::Pending => DirectTryClaim::Pending,
                ReadyTryClaim::Exhausted => DirectTryClaim::Exhausted,
            },
        }
    }

    fn cancel(&self) {
        #[cfg(feature = "parquet")]
        if let DirectUnionSource::Parquet { ready, .. } = &self.source {
            ready.cancel();
        }
    }
}

struct SharedUnionWorkPool {
    direct_branches: Vec<DirectUnionBranch>,
    channel_queue: Option<Arc<UnionBatchQueue>>,
    target_schema: SchemaRef,
    rr_cursor: AtomicUsize,
    wake: Arc<Notify>,
    cancelled: AtomicBool,
}

impl SharedUnionWorkPool {
    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn cancel_all(&self) {
        if self.cancelled.swap(true, Ordering::AcqRel) {
            return;
        }
        for branch in &self.direct_branches {
            branch.cancel();
        }
        if let Some(q) = &self.channel_queue {
            q.cancel();
        }
        self.wake.notify_waiters();
    }

    #[expect(clippy::too_many_arguments)]
    fn start(
        union_src: &UnionSource,
        prepared_branches: Vec<PreparedPipeline>,
        parent_workers: NonZeroUsize,
        parent_sink_capacity: usize,
        allow_direct_passthrough: bool,
        label_prefix: Option<&str>,
        context: &Arc<TaskContext>,
        metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        out_tx: &mpsc::Sender<RecordBatch>,
        tasks: &mut JoinSet<Result<WorkerState>>,
    ) -> Result<(Arc<Self>, Option<UnionRunner>, bool)> {
        #[cfg(not(feature = "parquet"))]
        let _ = tasks;
        let wake = Arc::new(Notify::new());
        let mut direct_raw: Vec<(usize, Arc<Pipeline>, PreparedPipeline)> = Vec::new();
        let mut channel_raw: Vec<(usize, Arc<Pipeline>, PreparedPipeline)> = Vec::new();

        for (idx, (branch, prepared)) in
            union_src.branches.iter().zip(prepared_branches).enumerate()
        {
            if prepared.skip_all
                && (matches!(branch.sink, Sink::Result | Sink::Limit { .. })
                    || branch.sink.is_zero_fetch())
            {
                continue;
            }
            if is_direct_stealable_union_branch(branch, &prepared) {
                direct_raw.push((idx, Arc::clone(branch), prepared));
            } else {
                channel_raw.push((idx, Arc::clone(branch), prepared));
            }
        }

        // Pure pass-through optimization: when all active branches are blocking/
        // channel branches feeding an operator-free ResultSink and every active
        // branch schema already matches the union output schema, let branches
        // write directly into `out_tx` with zero intermediate union channel.
        if allow_direct_passthrough
            && direct_raw.is_empty()
            && !channel_raw.is_empty()
            && channel_raw.iter().all(|(idx, _, _)| {
                union_src.branch_schemas[*idx].as_ref() == union_src.schema.as_ref()
            })
        {
            let runner = UnionRunner::start_direct_to_tx(
                channel_raw,
                label_prefix,
                context,
                metrics,
                measurement,
                out_tx,
            );
            let pool = Arc::new(Self {
                direct_branches: Vec::new(),
                channel_queue: None,
                target_schema: Arc::clone(&union_src.schema),
                rr_cursor: AtomicUsize::new(0),
                wake,
                cancelled: AtomicBool::new(false),
            });
            return Ok((pool, Some(runner), true));
        }

        #[cfg(feature = "parquet")]
        let num_parquet_branches = direct_raw
            .iter()
            .filter(|(_, b, _)| matches!(b.source, Source::Parquet(_)))
            .count();
        #[cfg(feature = "parquet")]
        let per_branch_pq_workers = if num_parquet_branches <= 1 {
            parent_workers
        } else {
            let scaled = (parent_workers.get().saturating_mul(2) / num_parquet_branches)
                .max(2)
                .min(parent_workers.get());
            NonZeroUsize::new(scaled).unwrap_or(NonZeroUsize::MIN)
        };

        let mut direct_branches = Vec::with_capacity(direct_raw.len());
        for (idx, branch, prepared) in direct_raw {
            let base_label = match label_prefix {
                Some(prefix) => format!("{prefix}.union_{idx}"),
                None => format!("union_{idx}"),
            };
            let label = if branch.has_join() {
                format!("{base_label}_probe")
            } else {
                base_label
            };
            let source = match &branch.source {
                Source::Memory(_) => DirectUnionSource::Memory {
                    next: AtomicUsize::new(0),
                },
                Source::MetadataValues(_) => DirectUnionSource::MetadataValues {
                    claimed: AtomicBool::new(false),
                },
                Source::Stage(stage_src) => {
                    let stage = prepared
                        .probe_stage_input
                        .expect("bound upstream stage artifact for union branch");
                    let sequential = stage_src.ordered;
                    if !stage.spill_files.is_empty()
                        && let Some(spill_manager) = stage.spill_manager.clone()
                    {
                        DirectUnionSource::StageSpilled {
                            stage,
                            spill_manager,
                            next: AtomicUsize::new(0),
                            sequential,
                        }
                    } else {
                        DirectUnionSource::StageInMemory {
                            stage,
                            next: AtomicUsize::new(0),
                            sequential,
                        }
                    }
                }
                #[cfg(feature = "parquet")]
                Source::Parquet(pq_src) => {
                    let ready = pq_src.start(
                        context,
                        tasks,
                        per_branch_pq_workers,
                        measurement,
                        &prepared.published_filters,
                        !branch.has_join(),
                        None,
                        None,
                        None,
                    )?;
                    let bulk_plan = ready.bulk_filter().cloned();
                    ready.attach_wake(&wake);
                    DirectUnionSource::Parquet { ready, bulk_plan }
                }
                Source::Union(_) => unreachable!("nested Union routed to channel path"),
            };
            direct_branches.push(DirectUnionBranch {
                pipeline: branch,
                label,
                finalized_tables: prepared.finalized_tables,
                source,
            });
        }

        let (runner, channel_queue) = if channel_raw.is_empty() {
            (None, None)
        } else {
            let cap = union_channel_capacity(
                parent_workers,
                channel_raw.len(),
                parent_sink_capacity,
            );
            let (runner, queue) = UnionRunner::start_into_queue(
                channel_raw,
                label_prefix,
                context,
                metrics,
                measurement,
                cap,
                Arc::clone(&wake),
            );
            (Some(runner), Some(queue))
        };

        let pool = Arc::new(Self {
            direct_branches,
            channel_queue,
            target_schema: Arc::clone(&union_src.schema),
            rr_cursor: AtomicUsize::new(0),
            wake,
            cancelled: AtomicBool::new(false),
        });
        Ok((pool, runner, false))
    }
}

struct DirectBranchWorkerState {
    filters: WorkerFilterState,
    join_state: Option<JoinWorkerState>,
    #[cfg(feature = "parquet")]
    bulk_adaptive: Option<AdaptiveFilter>,
    metrics: WorkerMetrics,
}

async fn next_union_branch_result(
    runner: &mut Option<UnionRunner>,
) -> std::result::Result<Result<()>, tokio::task::JoinError> {
    if let Some(r) = runner.as_mut()
        && let Some(res) = r.branch_tasks.join_next().await
    {
        return res;
    }
    std::future::pending().await
}

async fn cancel_union_runner(runner: &mut Option<UnionRunner>) {
    if let Some(r) = runner.as_mut() {
        r.cancel_and_drain().await;
    }
}

#[expect(clippy::too_many_arguments)]
async fn prepare_union_branches(
    union_src: &UnionSource,
    label_prefix: Option<&str>,
    dag: &mut DagRuntime,
    published_filters: &HashMap<usize, Arc<DynamicJoinFilterData>>,
    context: &Arc<TaskContext>,
    metrics: &ExecutionPlanMetricsSet,
    measurement: Option<&Arc<RunMetrics>>,
    cancel_tx: &mpsc::Sender<RecordBatch>,
) -> Result<Option<Vec<PreparedPipeline>>> {
    let n = union_src.branches.len();
    let mut slots: Vec<Option<PreparedPipeline>> = (0..n).map(|_| None).collect();
    let mut stage_free_with_builds: Vec<usize> = Vec::new();
    let mut stage_using: Vec<usize> = Vec::new();

    for (idx, branch) in union_src.branches.iter().enumerate() {
        if pipeline_uses_stage(branch) {
            stage_using.push(idx);
        } else if branch.sink.is_zero_fetch() {
            slots[idx] = Some(PreparedPipeline {
                finalized_tables: None,
                short_circuit_op: None,
                skip_all: true,
                probe_stage_input: None,
                union_branch_inputs: None,
                published_filters: HashMap::new(),
            });
        } else if pipeline_has_build_work(branch)
            || matches!(branch.source, Source::Union(_))
        {
            stage_free_with_builds.push(idx);
        } else {
            slots[idx] = Some(PreparedPipeline {
                finalized_tables: None,
                short_circuit_op: None,
                skip_all: false,
                probe_stage_input: None,
                union_branch_inputs: None,
                published_filters: published_filters.clone(),
            });
        }
    }

    let release_stage_using = |dag: &mut DagRuntime, indices: &[usize]| {
        for &idx in indices {
            dag.release_pipeline_refs(&union_src.branches[idx]);
        }
    };

    if cancel_tx.is_closed() {
        release_stage_using(dag, &stage_using);
        return Ok(None);
    }

    let allow_concurrent_prepare = stage_free_with_builds.len() >= 2
        && (matches!(
            context.memory_pool().memory_limit(),
            MemoryLimit::Infinite | MemoryLimit::Unknown
        ) || stage_free_with_builds
            .iter()
            .all(|&idx| pipeline_builds_are_small(&union_src.branches[idx])));

    if allow_concurrent_prepare {
        let mut pending_iter = stage_free_with_builds.into_iter();
        let mut prep_tasks: JoinSet<Result<(usize, Option<PreparedPipeline>)>> =
            JoinSet::new();
        let spawn_one = |idx: usize,
                         prep_tasks: &mut JoinSet<
            Result<(usize, Option<PreparedPipeline>)>,
        >| {
            let branch = Arc::clone(&union_src.branches[idx]);
            let branch_label = match label_prefix {
                Some(prefix) => format!("{prefix}.union_{idx}"),
                None => format!("union_{idx}"),
            };
            let mut branch_filters = published_filters.clone();
            let ctx = Arc::clone(context);
            let metrics = metrics.clone();
            let meas = measurement.cloned();
            let cancel = cancel_tx.clone();
            prep_tasks.spawn(async move {
                let mut empty_dag = DagRuntime::new(
                    Arc::new(Vec::new()),
                    Vec::new(),
                    None,
                    ctx.memory_pool(),
                );
                let res = branch
                    .prepare_execution(
                        Some(&branch_label),
                        &mut empty_dag,
                        &mut branch_filters,
                        &ctx,
                        &metrics,
                        meas.as_ref(),
                        &cancel,
                    )
                    .await?;
                Ok((idx, res))
            });
        };

        for _ in 0..MAX_CONCURRENT_UNION_PREPARE {
            if let Some(idx) = pending_iter.next() {
                spawn_one(idx, &mut prep_tasks);
            }
        }

        while !prep_tasks.is_empty() {
            let task_res = tokio::select! {
                biased;
                _ = cancel_tx.closed() => {
                    abort_and_drain(&mut prep_tasks).await;
                    release_stage_using(dag, &stage_using);
                    return Ok(None);
                }
                res = prep_tasks.join_next() => res,
            };
            let Some(res) = task_res else {
                break;
            };
            match res {
                Ok(Ok((idx, Some(bp)))) => {
                    slots[idx] = Some(bp);
                    if let Some(next_idx) = pending_iter.next() {
                        spawn_one(next_idx, &mut prep_tasks);
                    }
                }
                Ok(Ok((_, None))) => {
                    abort_and_drain(&mut prep_tasks).await;
                    release_stage_using(dag, &stage_using);
                    return Ok(None);
                }
                Ok(Err(err)) => {
                    abort_and_drain(&mut prep_tasks).await;
                    release_stage_using(dag, &stage_using);
                    return Err(err);
                }
                Err(err) if err.is_panic() => {
                    abort_and_drain(&mut prep_tasks).await;
                    release_stage_using(dag, &stage_using);
                    std::panic::resume_unwind(err.into_panic())
                }
                Err(err) => {
                    abort_and_drain(&mut prep_tasks).await;
                    release_stage_using(dag, &stage_using);
                    return Err(exec_datafusion_err!(
                        "Morsel union branch prepare task failed: {err}"
                    ));
                }
            }
        }
    } else {
        for idx in stage_free_with_builds {
            let branch = &union_src.branches[idx];
            let branch_label = match label_prefix {
                Some(prefix) => format!("{prefix}.union_{idx}"),
                None => format!("union_{idx}"),
            };
            let mut branch_filters = published_filters.clone();
            match branch
                .prepare_execution(
                    Some(&branch_label),
                    dag,
                    &mut branch_filters,
                    context,
                    metrics,
                    measurement,
                    cancel_tx,
                )
                .await
            {
                Ok(Some(bp)) => slots[idx] = Some(bp),
                Ok(None) => {
                    release_stage_using(dag, &stage_using);
                    return Ok(None);
                }
                Err(err) => {
                    release_stage_using(dag, &stage_using);
                    return Err(err);
                }
            }
        }
    }

    for (pos, &idx) in stage_using.iter().enumerate() {
        let branch = &union_src.branches[idx];
        let branch_label = match label_prefix {
            Some(prefix) => format!("{prefix}.union_{idx}"),
            None => format!("union_{idx}"),
        };
        let mut branch_filters = published_filters.clone();
        match branch
            .prepare_execution(
                Some(&branch_label),
                dag,
                &mut branch_filters,
                context,
                metrics,
                measurement,
                cancel_tx,
            )
            .await
        {
            Ok(Some(bp)) => slots[idx] = Some(bp),
            Ok(None) => {
                release_stage_using(dag, &stage_using[pos + 1..]);
                return Ok(None);
            }
            Err(err) => {
                release_stage_using(dag, &stage_using[pos + 1..]);
                return Err(err);
            }
        }
    }

    let prepared = slots
        .into_iter()
        .map(|s| s.expect("every union branch prepared"))
        .collect();
    Ok(Some(prepared))
}

#[derive(Debug)]
struct Pipeline {
    source: Source,
    operators: Vec<Operator>,
    workers: NonZeroUsize,
    sink: Sink,
    sink_capacity: usize,
}

impl Pipeline {
    fn has_join(&self) -> bool {
        self.operators
            .iter()
            .any(|op| matches!(op, Operator::HashProbe(_)))
    }

    fn is_inline_memory_stream(&self) -> bool {
        self.workers == NonZeroUsize::MIN
            && matches!(self.source, Source::Memory(_))
            && matches!(self.sink, Sink::Result)
            && !self.has_join()
    }

    #[cfg(feature = "parquet")]
    fn collect_build_parquet_metrics<'a>(
        &'a self,
        out: &mut Vec<&'a ExecutionPlanMetricsSet>,
    ) {
        if let Source::Union(union_src) = &self.source {
            for branch in &union_src.branches {
                if let Source::Parquet(source) = &branch.source {
                    out.push(&source.metrics);
                }
                branch.collect_build_parquet_metrics(out);
            }
        }
        for op in &self.operators {
            if let Operator::HashProbe(probe) = op {
                if let Source::Parquet(source) = &probe.build_pipeline.source {
                    out.push(&source.metrics);
                }
                probe.build_pipeline.collect_build_parquet_metrics(out);
            }
        }
    }

    pub(super) fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        #[cfg(feature = "parquet")]
        if let Source::Parquet(source) = &self.source
            && source.apply_expressions(f)? == TreeNodeRecursion::Stop
        {
            return Ok(TreeNodeRecursion::Stop);
        }
        if let Source::Union(union_src) = &self.source {
            for branch in &union_src.branches {
                if branch.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
        }
        match &self.sink {
            Sink::Aggregate { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::Window { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::LimitedDistinct { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::LimitedAggregate { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::TopN { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::Sort { sink, .. } => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::HashJoinBuild(sink) => {
                if sink.apply_expressions(f)? == TreeNodeRecursion::Stop {
                    return Ok(TreeNodeRecursion::Stop);
                }
            }
            Sink::Result
            | Sink::Count { .. }
            | Sink::GroupCount { .. }
            | Sink::Limit { .. } => {}
        }
        let (result_operators, post_sort) = match &self.sink {
            Sink::Result | Sink::HashJoinBuild(_) => (&[][..], None),
            Sink::Count {
                result_operators,
                post_sort,
                ..
            }
            | Sink::GroupCount {
                result_operators,
                post_sort,
                ..
            }
            | Sink::Aggregate {
                result_operators,
                post_sort,
                ..
            }
            | Sink::Window {
                result_operators,
                post_sort,
                ..
            } => (result_operators.as_slice(), post_sort.as_ref()),
            Sink::TopN {
                result_operators, ..
            }
            | Sink::Sort {
                result_operators, ..
            }
            | Sink::Limit {
                result_operators, ..
            }
            | Sink::LimitedDistinct {
                result_operators, ..
            }
            | Sink::LimitedAggregate {
                result_operators, ..
            } => (result_operators.as_slice(), None),
        };
        if apply_operator_expressions(&self.operators, f)? == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
        if apply_operator_expressions(result_operators, f)? == TreeNodeRecursion::Stop {
            return Ok(TreeNodeRecursion::Stop);
        }
        if let Some(post_sort) = post_sort
            && post_sort.apply_expressions(f)? == TreeNodeRecursion::Stop
        {
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    }

    fn inline_memory_stream(
        self: Arc<Self>,
        batch_size: usize,
        worker: WorkerMetrics,
    ) -> impl Stream<Item = Result<RecordBatch>> {
        let buffer = Box::new(ResultBuffer::new(&self.operators, batch_size, false));
        stream::try_unfold(
            (self, 0usize, worker, buffer),
            |(pipeline, mut next, mut worker, mut buffer)| async move {
                let source = match &pipeline.source {
                    Source::Memory(source) => source,
                    Source::MetadataValues(_) => unreachable!(),
                    #[cfg(feature = "parquet")]
                    Source::Parquet(_) => unreachable!(),
                    Source::Stage(_) | Source::Union(_) => unreachable!(),
                };
                loop {
                    let output = worker.process(|| {
                        buffer.next(&pipeline.operators, next == source.batches.len())
                    })?;
                    if let Some(batch) = output {
                        return Ok(Some((batch, (pipeline, next, worker, buffer))));
                    }
                    let Some(input) = source.batches.get(next) else {
                        return Ok(None);
                    };
                    // A drain can immediately poll again, and a filter can consume
                    // input without emitting anything. Budget by input, not output.
                    if next != 0 && next.is_multiple_of(BATCHES_PER_MORSEL) {
                        tokio::task::yield_now().await;
                    }
                    if next.is_multiple_of(BATCHES_PER_MORSEL) {
                        worker.claim();
                    }
                    next += 1;
                    worker.process(|| {
                        buffer.push_from(&pipeline.operators, 0, source.read(input)?)
                    })?;
                    if next.is_multiple_of(BATCHES_PER_MORSEL)
                        || next == source.batches.len()
                    {
                        worker.complete();
                    }
                }
            },
        )
    }

    fn count_strategy(&self) -> CountStrategy<'_> {
        match self.operators.as_slice() {
            [] => CountStrategy::DirectRows,
            [Operator::Projection(projector)]
                if projector.projection().as_ref().is_empty() =>
            {
                CountStrategy::DirectRows
            }
            [
                Operator::Filter {
                    predicate,
                    projection: None,
                },
            ] => CountStrategy::DirectMask(predicate),
            [
                Operator::Filter {
                    predicate,
                    projection: None,
                },
                Operator::Projection(projector),
            ] if projector.projection().as_ref().is_empty() => {
                CountStrategy::DirectMask(predicate)
            }
            _ => CountStrategy::General,
        }
    }

    #[cfg(test)]
    fn memory_count_filter(&self) -> Option<&Arc<dyn PhysicalExpr>> {
        match self.count_strategy() {
            CountStrategy::DirectMask(predicate) => Some(predicate),
            CountStrategy::DirectRows | CountStrategy::General => None,
        }
    }

    fn group_count_strategy(&self, key_index: usize) -> GroupCountStrategy<'_> {
        match self.operators.as_slice() {
            [] => GroupCountStrategy::DirectColumn(key_index),
            [Operator::Projection(projector)] => plain_column_index(projector, key_index)
                .map_or(
                    GroupCountStrategy::General(key_index),
                    GroupCountStrategy::DirectColumn,
                ),
            [
                Operator::Filter {
                    predicate,
                    projection: None,
                },
            ] => GroupCountStrategy::DirectMask {
                predicate,
                key_index,
            },
            [
                Operator::Filter {
                    predicate,
                    projection: None,
                },
                Operator::Projection(projector),
            ] => plain_column_index(projector, key_index).map_or(
                GroupCountStrategy::General(key_index),
                |source_key| GroupCountStrategy::DirectMask {
                    predicate,
                    key_index: source_key,
                },
            ),
            _ => GroupCountStrategy::General(key_index),
        }
    }

    fn worker_sink(
        &self,
        batch_size: usize,
        sink_memory: Option<WorkerSinkMemory>,
    ) -> Result<WorkerSink> {
        Ok(match &self.sink {
            Sink::Result | Sink::Limit { .. } => {
                if self.has_join() {
                    WorkerSink::Result(Box::new(ResultBuffer::new(&[], batch_size, true)))
                } else {
                    WorkerSink::Result(Box::new(ResultBuffer::new(
                        &self.operators,
                        batch_size,
                        self.source.has_pushed_filter(),
                    )))
                }
            }
            Sink::Count { .. } => WorkerSink::Count(CountState::default()),
            Sink::GroupCount { sink, .. } => {
                let (res, spill) = sink_memory
                    .expect("group count reservation")
                    .into_spillable_reservation();
                WorkerSink::GroupCount(Box::new(sink.new_state_with_spill(res, spill)))
            }
            Sink::Aggregate { sink, .. } => {
                let (res, spill) = sink_memory
                    .expect("aggregate reservation")
                    .into_spillable_reservation();
                WorkerSink::Aggregate(Box::new(sink.new_state_with_spill(res, spill)?))
            }
            Sink::Window { sink, .. } => {
                let (res, spill) = sink_memory
                    .expect("window reservation")
                    .into_spillable_reservation();
                WorkerSink::Window(Box::new(sink.new_state_with_spill(res, spill)))
            }
            Sink::LimitedDistinct { sink, .. } => {
                let (shared, res) = sink_memory
                    .expect("limited distinct memory")
                    .into_limited_distinct();
                WorkerSink::LimitedDistinct(Box::new(sink.new_worker_state(shared, res)?))
            }
            Sink::LimitedAggregate { sink, .. } => {
                let (shared, res, spill) = sink_memory
                    .expect("limited aggregate memory")
                    .into_limited_aggregate();
                WorkerSink::LimitedAggregate(Box::new(
                    sink.new_worker_state(shared, res, spill)?,
                ))
            }
            Sink::TopN { sink, .. } => {
                let (res, spill, threshold) =
                    sink_memory.expect("topn reservation").into_topn();
                WorkerSink::TopN(Box::new(sink.new_state_with_spill_and_threshold(
                    res, spill, batch_size, threshold,
                )?))
            }
            Sink::Sort { sink, .. } => {
                let (shared, spill) =
                    sink_memory.expect("sort shared memory").into_shared_sort();
                WorkerSink::Sort(Box::new(
                    sink.new_state_with_spill(shared, spill, batch_size),
                ))
            }
            Sink::HashJoinBuild(sink) => {
                let (res, bs, nks) = sink_memory
                    .expect("hash join build reservation")
                    .into_hash_join_build();
                WorkerSink::HashJoinBuild(Box::new(
                    sink.new_state_with_spill(res, bs, nks),
                ))
            }
        })
    }

    async fn run_metadata_values_worker(
        &self,
        source: &MetadataValuesSource,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let tx = &output.tx;
        if !tx.is_closed() && !sink.is_early_stopped() {
            worker.claim();
            let batch = source.batch.clone();
            let cont = if let Some(js) = join_state.as_mut() {
                self.consume_with_joins(
                    batch,
                    tx,
                    output.batch_size,
                    &mut sink,
                    js,
                    &mut worker,
                )
                .await?
            } else {
                self.consume_view(
                    BatchView::all(batch),
                    tx,
                    &mut sink,
                    &mut filters,
                    &mut worker,
                )
                .await?
            };
            if !cont {
                return Ok(WorkerState::None);
            }
            worker.complete();
        }
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    async fn run_memory_worker(
        &self,
        source: &MemorySource,
        next: &AtomicUsize,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let tx = &output.tx;
        while !tx.is_closed() && !sink.is_early_stopped() {
            let start = next.fetch_add(BATCHES_PER_MORSEL, Ordering::Relaxed);
            if start >= source.batches.len() {
                break;
            }
            worker.claim();
            let end = (start + BATCHES_PER_MORSEL).min(source.batches.len());
            for (index, input) in (start..end).zip(&source.batches[start..end]) {
                if tx.is_closed() || sink.is_early_stopped() {
                    return Ok(WorkerState::None);
                }
                let batch = worker.process(|| source.read(input))?;
                let cont = if let Some(js) = join_state.as_mut() {
                    self.consume_with_joins(
                        batch,
                        tx,
                        output.batch_size,
                        &mut sink,
                        js,
                        &mut worker,
                    )
                    .await?
                } else {
                    self.consume_view(
                        BatchView::all(batch),
                        tx,
                        &mut sink,
                        &mut filters,
                        &mut worker,
                    )
                    .await?
                };
                if !cont {
                    return Ok(WorkerState::None);
                }
                if index + 1 == end {
                    worker.complete();
                }
                tokio::task::yield_now().await;
            }
        }
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    #[expect(clippy::too_many_arguments)]
    async fn deliver_union_branch_view(
        &self,
        branch: &Pipeline,
        view: BatchView,
        branch_state: &mut DirectBranchWorkerState,
        target_schema: &SchemaRef,
        output: &WorkerOutput,
        sink: &mut WorkerSink,
        parent_join_state: &mut Option<JoinWorkerState>,
        parent_filters: &mut WorkerFilterState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        let tx = &output.tx;
        if let Some(bjs) = branch_state.join_state.as_mut() {
            let mut frames: Vec<(usize, ProbeCursor)> = Vec::new();
            let mut produced = branch_state.metrics.process(|| {
                branch.advance_join_chain(0, view, bjs, &mut frames, output.batch_size)
            })?;
            loop {
                if let Some(out) = produced {
                    let adapted = adapt_union_view(out, target_schema)?;
                    let cont = if let Some(pjs) = parent_join_state.as_mut() {
                        self.consume_view_with_joins_from(
                            0,
                            adapted,
                            tx,
                            output.batch_size,
                            sink,
                            pjs,
                            worker,
                        )
                        .await?
                    } else {
                        self.consume_view(adapted, tx, sink, parent_filters, worker)
                            .await?
                    };
                    if !cont || tx.is_closed() || sink.is_early_stopped() {
                        return Ok(false);
                    }
                }
                let Some((op_idx, mut cursor)) = frames.pop() else {
                    return Ok(true);
                };
                if tx.is_closed() || sink.is_early_stopped() {
                    return Ok(false);
                }
                tokio::task::yield_now().await;
                produced = branch_state.metrics.process(|| {
                    let Operator::HashProbe(probe) = &branch.operators[op_idx] else {
                        unreachable!()
                    };
                    let table = &bjs.tables[probe.build_id];
                    match probe.next_chunk(
                        &mut cursor,
                        table,
                        output.batch_size,
                        &mut bjs.scratch,
                    )? {
                        OperatorStep::NeedMoreInput(None) => Ok(None),
                        OperatorStep::NeedMoreInput(Some(chunk)) => branch
                            .advance_join_chain(
                                op_idx + 1,
                                BatchView::all(chunk),
                                bjs,
                                &mut frames,
                                output.batch_size,
                            ),
                        OperatorStep::HaveMoreOutput(chunk) => {
                            frames.push((op_idx, cursor));
                            branch.advance_join_chain(
                                op_idx + 1,
                                BatchView::all(chunk),
                                bjs,
                                &mut frames,
                                output.batch_size,
                            )
                        }
                    }
                })?;
            }
        } else {
            let view = if branch.operators.is_empty() {
                view
            } else {
                branch_state.metrics.process(|| {
                    apply_operators_view_with_filters(
                        &branch.operators,
                        view,
                        &mut branch_state.filters,
                    )
                })?
            };
            if view.is_empty() {
                return Ok(true);
            }
            let adapted = adapt_union_view(view, target_schema)?;
            if let Some(pjs) = parent_join_state.as_mut() {
                self.consume_view_with_joins_from(
                    0,
                    adapted,
                    tx,
                    output.batch_size,
                    sink,
                    pjs,
                    worker,
                )
                .await
            } else {
                self.consume_view(adapted, tx, sink, parent_filters, worker)
                    .await
            }
        }
    }

    async fn run_union_pool_worker(
        &self,
        pool: Arc<SharedUnionWorkPool>,
        context: Arc<TaskContext>,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let mut branch_states: Vec<Option<DirectBranchWorkerState>> =
            (0..pool.direct_branches.len()).map(|_| None).collect();
        let run_metrics = worker.run_metrics();
        let worker_id = worker.worker_id();
        let tx = &output.tx;

        loop {
            if tx.is_closed() || sink.is_early_stopped() || pool.is_cancelled() {
                pool.cancel_all();
                drop(branch_states);
                drop(join_state);
                return Ok(WorkerState::None);
            }

            // Register wake before scanning so no publication or close between
            // try_claim and awaiting can be missed.
            let notified = pool.wake.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();

            #[cfg(feature = "parquet")]
            let mut direct_pending = false;
            #[cfg(not(feature = "parquet"))]
            let direct_pending = false;
            let mut claimed_direct: Option<(usize, DirectBranchClaim)> = None;
            let n = pool.direct_branches.len();
            if n > 0 {
                let start = pool.rr_cursor.fetch_add(1, Ordering::Relaxed);
                for offset in 0..n {
                    let idx = (start + offset) % n;
                    match pool.direct_branches[idx].try_claim() {
                        DirectTryClaim::Work(work) => {
                            claimed_direct = Some((idx, work));
                            break;
                        }
                        #[cfg(feature = "parquet")]
                        DirectTryClaim::Pending => {
                            direct_pending = true;
                        }
                        DirectTryClaim::Exhausted => {}
                    }
                }
            }

            if let Some((branch_idx, claim)) = claimed_direct {
                let branch = &pool.direct_branches[branch_idx];
                let branch_state = branch_states[branch_idx].get_or_insert_with(|| {
                    let b_join_state = branch.finalized_tables.as_ref().map(|tables| {
                        let res = MemoryConsumer::new("MorselHashJoinProbe")
                            .register(context.memory_pool());
                        JoinWorkerState::new(Arc::clone(tables), res, None)
                    });
                    #[cfg(feature = "parquet")]
                    let bulk_adaptive = match &branch.source {
                        DirectUnionSource::Parquet { bulk_plan, .. } => {
                            bulk_plan.as_ref().and_then(|plan| {
                                plan.compiled_filter
                                    .as_ref()
                                    .map(CompiledFilter::new_worker_state)
                            })
                        }
                        _ => None,
                    };
                    DirectBranchWorkerState {
                        filters: WorkerFilterState::default(),
                        join_state: b_join_state,
                        #[cfg(feature = "parquet")]
                        bulk_adaptive,
                        metrics: WorkerMetrics::for_pipeline(
                            run_metrics.clone(),
                            worker_id,
                            branch.label.clone(),
                        ),
                    }
                });

                match claim {
                    DirectBranchClaim::Memory { start, end } => {
                        let Source::Memory(source) = &branch.pipeline.source else {
                            unreachable!()
                        };
                        branch_state.metrics.claim();
                        for (index, input) in
                            (start..end).zip(&source.batches[start..end])
                        {
                            if tx.is_closed()
                                || sink.is_early_stopped()
                                || pool.is_cancelled()
                            {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                            let batch =
                                branch_state.metrics.process(|| source.read(input))?;
                            if batch.num_rows() > 0 {
                                let cont = self
                                    .deliver_union_branch_view(
                                        &branch.pipeline,
                                        BatchView::all(batch),
                                        branch_state,
                                        &pool.target_schema,
                                        &output,
                                        &mut sink,
                                        &mut join_state,
                                        &mut filters,
                                        &mut worker,
                                    )
                                    .await?;
                                if !cont {
                                    pool.cancel_all();
                                    drop(branch_states);
                                    drop(join_state);
                                    return Ok(WorkerState::None);
                                }
                            }
                            if index + 1 == end {
                                branch_state.metrics.complete();
                            }
                            tokio::task::yield_now().await;
                        }
                    }
                    DirectBranchClaim::MetadataValues => {
                        let Source::MetadataValues(source) = &branch.pipeline.source
                        else {
                            unreachable!()
                        };
                        branch_state.metrics.claim();
                        if source.batch.num_rows() > 0 {
                            let cont = self
                                .deliver_union_branch_view(
                                    &branch.pipeline,
                                    BatchView::all(source.batch.clone()),
                                    branch_state,
                                    &pool.target_schema,
                                    &output,
                                    &mut sink,
                                    &mut join_state,
                                    &mut filters,
                                    &mut worker,
                                )
                                .await?;
                            if !cont {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                        }
                        branch_state.metrics.complete();
                    }
                    DirectBranchClaim::StageInMemory { start, end } => {
                        let DirectUnionSource::StageInMemory { stage, .. } =
                            &branch.source
                        else {
                            unreachable!()
                        };
                        branch_state.metrics.claim();
                        for (index, input) in (start..end).zip(&stage.batches[start..end])
                        {
                            if tx.is_closed()
                                || sink.is_early_stopped()
                                || pool.is_cancelled()
                            {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                            if input.num_rows() > 0 {
                                let cont = self
                                    .deliver_union_branch_view(
                                        &branch.pipeline,
                                        BatchView::all(input.clone()),
                                        branch_state,
                                        &pool.target_schema,
                                        &output,
                                        &mut sink,
                                        &mut join_state,
                                        &mut filters,
                                        &mut worker,
                                    )
                                    .await?;
                                if !cont {
                                    pool.cancel_all();
                                    drop(branch_states);
                                    drop(join_state);
                                    return Ok(WorkerState::None);
                                }
                            }
                            if index + 1 == end {
                                branch_state.metrics.complete();
                            }
                            tokio::task::yield_now().await;
                        }
                    }
                    DirectBranchClaim::StageSpilled { start, end } => {
                        let DirectUnionSource::StageSpilled {
                            stage,
                            spill_manager,
                            ..
                        } = &branch.source
                        else {
                            unreachable!()
                        };
                        for spill_file in &stage.spill_files[start..end] {
                            if tx.is_closed()
                                || sink.is_early_stopped()
                                || pool.is_cancelled()
                            {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                            let mut stream = spill_manager
                                .read_spill_as_stream_unbuffered(
                                    Arc::clone(spill_file),
                                    None,
                                )?;
                            while let Some(batch_res) = stream.next().await {
                                if tx.is_closed()
                                    || sink.is_early_stopped()
                                    || pool.is_cancelled()
                                {
                                    pool.cancel_all();
                                    drop(branch_states);
                                    drop(join_state);
                                    return Ok(WorkerState::None);
                                }
                                let batch = batch_res?;
                                if batch.num_rows() == 0 {
                                    continue;
                                }
                                branch_state.metrics.claim();
                                let cont = self
                                    .deliver_union_branch_view(
                                        &branch.pipeline,
                                        BatchView::all(batch),
                                        branch_state,
                                        &pool.target_schema,
                                        &output,
                                        &mut sink,
                                        &mut join_state,
                                        &mut filters,
                                        &mut worker,
                                    )
                                    .await?;
                                if !cont {
                                    pool.cancel_all();
                                    drop(branch_states);
                                    drop(join_state);
                                    return Ok(WorkerState::None);
                                }
                                branch_state.metrics.complete();
                                tokio::task::yield_now().await;
                            }
                        }
                    }
                    #[cfg(feature = "parquet")]
                    DirectBranchClaim::Parquet(claimed) => {
                        let DirectUnionSource::Parquet { ready, bulk_plan } =
                            &branch.source
                        else {
                            unreachable!()
                        };
                        let morsel = match claimed {
                            ClaimedWork::Morsel {
                                morsel,
                                count_claim,
                            } => {
                                if count_claim {
                                    branch_state.metrics.claim();
                                }
                                morsel
                            }
                            ClaimedWork::FilterStep {
                                planner,
                                permit,
                                filter_guard,
                                count_claim,
                            } => {
                                if count_claim {
                                    branch_state.metrics.claim();
                                }
                                let step =
                                    branch_state.metrics.decode(|| planner.plan())?;
                                let Some(mut plan) = step else {
                                    drop(permit);
                                    drop(filter_guard);
                                    branch_state.metrics.complete();
                                    if let WorkerSink::TopN(local) = &sink {
                                        local.on_parquet_rg_completed();
                                    } else if let WorkerSink::LimitedDistinct(local) =
                                        &sink
                                    {
                                        local.on_parquet_rg_completed();
                                    }
                                    tokio::task::yield_now().await;
                                    continue;
                                };
                                if let Some(morsel) = plan.take_morsels().pop() {
                                    drop(permit);
                                    drop(filter_guard);
                                    morsel
                                } else if let Some(io) = plan.take_pending_planner() {
                                    ready.submit_phase2(io, permit, filter_guard);
                                    tokio::task::yield_now().await;
                                    continue;
                                } else {
                                    return internal_err!(
                                        "Expected decode morsel or Phase-2 I/O from Parquet RowFilter step"
                                    );
                                }
                            }
                        };
                        let (mut reader, rg_handle) = branch_state
                            .metrics
                            .decode(|| capture_rg_handle(|| morsel.into_stream()));
                        let is_bulk =
                            rg_handle.as_ref().is_some_and(RgProbeHandle::is_bulk);
                        if is_bulk && bulk_plan.is_none() {
                            return internal_err!(
                                "BulkDecode Parquet morsel received without a BulkFilterPlan"
                            );
                        }
                        let track_cpu = rg_handle
                            .as_ref()
                            .is_some_and(RgProbeHandle::needs_worker_timing);
                        let mut rg_cpu_ns: u64 = 0;
                        while let Some(batch) = {
                            let dec_start = track_cpu.then(Instant::now);
                            let next =
                                metrics::decode(&mut branch_state.metrics, reader.next())
                                    .await;
                            if let Some(t0) = dec_start {
                                rg_cpu_ns = rg_cpu_ns
                                    .saturating_add(t0.elapsed().as_nanos() as u64);
                            }
                            next
                        } {
                            if tx.is_closed()
                                || sink.is_early_stopped()
                                || pool.is_cancelled()
                            {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                            let batch = batch?;
                            let proc_start = track_cpu.then(Instant::now);
                            let view = if is_bulk {
                                let Some(plan) = bulk_plan else {
                                    return internal_err!(
                                        "BulkDecode Parquet morsel received without a BulkFilterPlan"
                                    );
                                };
                                branch_state.metrics.process(
                                    || -> Result<BatchView> {
                                        let mut view = BatchView::all(batch);
                                        if let (Some(compiled), Some(adaptive)) = (
                                            &plan.compiled_filter,
                                            branch_state.bulk_adaptive.as_mut(),
                                        ) {
                                            view =
                                                compiled.evaluate_view(view, adaptive)?;
                                        }
                                        if let Some(cols) = &plan.bulk_to_output {
                                            view = view.project_columns_with_schema(
                                                cols,
                                                Arc::clone(&plan.output_schema),
                                            )?;
                                        }
                                        Ok(view)
                                    },
                                )?
                            } else {
                                BatchView::all(batch)
                            };
                            if view.is_empty() {
                                if let Some(t0) = proc_start {
                                    rg_cpu_ns = rg_cpu_ns
                                        .saturating_add(t0.elapsed().as_nanos() as u64);
                                }
                                tokio::task::yield_now().await;
                                continue;
                            }
                            let cont = self
                                .deliver_union_branch_view(
                                    &branch.pipeline,
                                    view,
                                    branch_state,
                                    &pool.target_schema,
                                    &output,
                                    &mut sink,
                                    &mut join_state,
                                    &mut filters,
                                    &mut worker,
                                )
                                .await?;
                            if let Some(t0) = proc_start {
                                rg_cpu_ns = rg_cpu_ns
                                    .saturating_add(t0.elapsed().as_nanos() as u64);
                            }
                            if !cont {
                                pool.cancel_all();
                                drop(branch_states);
                                drop(join_state);
                                return Ok(WorkerState::None);
                            }
                            tokio::task::yield_now().await;
                        }
                        if let Some(handle) = rg_handle {
                            handle.finish(rg_cpu_ns);
                        }
                        branch_state.metrics.complete();
                        if let WorkerSink::TopN(local) = &sink {
                            local.on_parquet_rg_completed();
                        } else if let WorkerSink::LimitedDistinct(local) = &sink {
                            local.on_parquet_rg_completed();
                        }
                        tokio::task::yield_now().await;
                    }
                }
                continue;
            }

            let mut channel_pending = false;
            if let Some(q) = &pool.channel_queue {
                match q.try_pop() {
                    UnionChannelPop::Batch(batch) => {
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        if tx.is_closed()
                            || sink.is_early_stopped()
                            || pool.is_cancelled()
                        {
                            pool.cancel_all();
                            drop(branch_states);
                            drop(join_state);
                            return Ok(WorkerState::None);
                        }
                        worker.claim();
                        let batch = adapt_union_batch(batch, &pool.target_schema)?;
                        let cont = if let Some(js) = join_state.as_mut() {
                            self.consume_with_joins(
                                batch,
                                tx,
                                output.batch_size,
                                &mut sink,
                                js,
                                &mut worker,
                            )
                            .await?
                        } else {
                            self.consume_view(
                                BatchView::all(batch),
                                tx,
                                &mut sink,
                                &mut filters,
                                &mut worker,
                            )
                            .await?
                        };
                        if !cont {
                            if sink.is_early_stopped() {
                                pool.cancel_all();
                            }
                            drop(branch_states);
                            drop(join_state);
                            return Ok(WorkerState::None);
                        }
                        worker.complete();
                        tokio::task::yield_now().await;
                        continue;
                    }
                    UnionChannelPop::Pending => {
                        channel_pending = true;
                    }
                    UnionChannelPop::Closed => {}
                }
            }

            if !direct_pending && !channel_pending {
                break;
            }

            if direct_pending {
                worker
                    .ready(async {
                        tokio::select! {
                            biased;
                            _ = tx.closed() => {}
                            _ = notified => {}
                        }
                    })
                    .await;
            } else {
                tokio::select! {
                    biased;
                    _ = tx.closed() => {}
                    _ = notified => {}
                }
            }
        }

        if sink.is_early_stopped() {
            pool.cancel_all();
        }
        drop(branch_states);
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_stage_worker(
        &self,
        batches: &[RecordBatch],
        next: &AtomicUsize,
        sequential: bool,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let tx = &output.tx;
        let stride = if sequential {
            batches.len().max(1)
        } else {
            BATCHES_PER_MORSEL
        };
        while !tx.is_closed() && !sink.is_early_stopped() {
            let start = next.fetch_add(stride, Ordering::Relaxed);
            if start >= batches.len() {
                break;
            }
            worker.claim();
            let end = (start + stride).min(batches.len());
            for (index, input) in (start..end).zip(&batches[start..end]) {
                if tx.is_closed() || sink.is_early_stopped() {
                    return Ok(WorkerState::None);
                }
                let batch = input.clone();
                let cont = if let Some(js) = join_state.as_mut() {
                    self.consume_with_joins(
                        batch,
                        tx,
                        output.batch_size,
                        &mut sink,
                        js,
                        &mut worker,
                    )
                    .await?
                } else {
                    self.consume_view(
                        BatchView::all(batch),
                        tx,
                        &mut sink,
                        &mut filters,
                        &mut worker,
                    )
                    .await?
                };
                if !cont {
                    return Ok(WorkerState::None);
                }
                if index + 1 == end {
                    worker.complete();
                }
                tokio::task::yield_now().await;
            }
        }
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_spilled_stage_worker(
        &self,
        spill_manager: SpillManager,
        spill_files: &[Arc<dyn SpillFile>],
        next: &AtomicUsize,
        sequential: bool,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let tx = &output.tx;
        let stride = if sequential {
            spill_files.len().max(1)
        } else {
            1
        };
        while !tx.is_closed() && !sink.is_early_stopped() {
            let start = next.fetch_add(stride, Ordering::Relaxed);
            if start >= spill_files.len() {
                break;
            }
            let end = (start + stride).min(spill_files.len());
            for spill_file in &spill_files[start..end] {
                if tx.is_closed() || sink.is_early_stopped() {
                    return Ok(WorkerState::None);
                }
                let mut stream = spill_manager
                    .read_spill_as_stream_unbuffered(Arc::clone(spill_file), None)?;
                while let Some(batch_res) = stream.next().await {
                    if tx.is_closed() || sink.is_early_stopped() {
                        return Ok(WorkerState::None);
                    }
                    let batch = batch_res?;
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    worker.claim();
                    let cont = if let Some(js) = join_state.as_mut() {
                        self.consume_with_joins(
                            batch,
                            tx,
                            output.batch_size,
                            &mut sink,
                            js,
                            &mut worker,
                        )
                        .await?
                    } else {
                        self.consume_view(
                            BatchView::all(batch),
                            tx,
                            &mut sink,
                            &mut filters,
                            &mut worker,
                        )
                        .await?
                    };
                    if !cont {
                        return Ok(WorkerState::None);
                    }
                    worker.complete();
                    tokio::task::yield_now().await;
                }
            }
        }
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    #[cfg(feature = "parquet")]
    async fn run_parquet_worker(
        &self,
        ready: ReadyReaders,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        join_context: Option<JoinContext>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state = join_context.map(|jc| {
            JoinWorkerState::new(jc.tables, jc.probe_reservation, jc.probe_spill_env)
        });
        let mut filters = WorkerFilterState::default();
        let bulk_plan = ready.bulk_filter().cloned();
        let mut bulk_adaptive = bulk_plan.as_ref().and_then(|plan| {
            plan.compiled_filter
                .as_ref()
                .map(CompiledFilter::new_worker_state)
        });
        let tx = &output.tx;
        while !sink.is_early_stopped()
            && let Some(claimed) = worker.ready(ready.claim()).await
        {
            if tx.is_closed() || sink.is_early_stopped() {
                ready.cancel();
                return Ok(WorkerState::None);
            }
            let morsel = match claimed {
                ClaimedWork::Morsel {
                    morsel,
                    count_claim,
                } => {
                    if count_claim {
                        worker.claim();
                    }
                    morsel
                }
                ClaimedWork::FilterStep {
                    planner,
                    permit,
                    filter_guard,
                    count_claim,
                } => {
                    if count_claim {
                        worker.claim();
                    }
                    let step = worker.decode(|| planner.plan())?;
                    let Some(mut plan) = step else {
                        drop(permit);
                        drop(filter_guard);
                        worker.complete();
                        if let WorkerSink::TopN(local) = &sink {
                            local.on_parquet_rg_completed();
                        } else if let WorkerSink::LimitedDistinct(local) = &sink {
                            local.on_parquet_rg_completed();
                        }
                        tokio::task::yield_now().await;
                        continue;
                    };
                    if let Some(morsel) = plan.take_morsels().pop() {
                        drop(permit);
                        drop(filter_guard);
                        morsel
                    } else if let Some(io) = plan.take_pending_planner() {
                        ready.submit_phase2(io, permit, filter_guard);
                        tokio::task::yield_now().await;
                        continue;
                    } else {
                        return internal_err!(
                            "Expected decode morsel or Phase-2 I/O from Parquet RowFilter step"
                        );
                    }
                }
            };
            let (mut reader, rg_handle) =
                worker.decode(|| capture_rg_handle(|| morsel.into_stream()));
            let is_bulk = rg_handle.as_ref().is_some_and(RgProbeHandle::is_bulk);
            if is_bulk && bulk_plan.is_none() {
                return internal_err!(
                    "BulkDecode Parquet morsel received without a BulkFilterPlan"
                );
            }
            let track_cpu = rg_handle
                .as_ref()
                .is_some_and(RgProbeHandle::needs_worker_timing);
            let mut rg_cpu_ns: u64 = 0;
            while let Some(batch) = {
                let dec_start = track_cpu.then(Instant::now);
                let next = metrics::decode(&mut worker, reader.next()).await;
                if let Some(t0) = dec_start {
                    rg_cpu_ns = rg_cpu_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }
                next
            } {
                if tx.is_closed() || sink.is_early_stopped() {
                    ready.cancel();
                    return Ok(WorkerState::None);
                }
                let batch = batch?;
                let proc_start = track_cpu.then(Instant::now);
                let view = if is_bulk {
                    let Some(plan) = &bulk_plan else {
                        return internal_err!(
                            "BulkDecode Parquet morsel received without a BulkFilterPlan"
                        );
                    };
                    worker.process(|| -> Result<BatchView> {
                        let mut view = BatchView::all(batch);
                        if let (Some(compiled), Some(adaptive)) =
                            (&plan.compiled_filter, bulk_adaptive.as_mut())
                        {
                            view = compiled.evaluate_view(view, adaptive)?;
                        }
                        if let Some(cols) = &plan.bulk_to_output {
                            view = view.project_columns_with_schema(
                                cols,
                                Arc::clone(&plan.output_schema),
                            )?;
                        }
                        Ok(view)
                    })?
                } else {
                    BatchView::all(batch)
                };
                if view.is_empty() {
                    if let Some(t0) = proc_start {
                        rg_cpu_ns =
                            rg_cpu_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    }
                    tokio::task::yield_now().await;
                    continue;
                }
                let cont = if let Some(js) = join_state.as_mut() {
                    self.consume_view_with_joins_from(
                        0,
                        view,
                        tx,
                        output.batch_size,
                        &mut sink,
                        js,
                        &mut worker,
                    )
                    .await?
                } else {
                    self.consume_view(view, tx, &mut sink, &mut filters, &mut worker)
                        .await?
                };
                if let Some(t0) = proc_start {
                    rg_cpu_ns = rg_cpu_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                }
                if !cont {
                    ready.cancel();
                    return Ok(WorkerState::None);
                }
                tokio::task::yield_now().await;
            }
            if let Some(handle) = rg_handle {
                handle.finish(rg_cpu_ns);
            }
            worker.complete();
            if let WorkerSink::TopN(local) = &sink {
                local.on_parquet_rg_completed();
            } else if let WorkerSink::LimitedDistinct(local) = &sink {
                local.on_parquet_rg_completed();
            }
            tokio::task::yield_now().await;
        }
        if let Some(js) = join_state.as_mut() {
            js.finish_probe_spills()?;
        }
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    fn advance_join_chain(
        &self,
        start_op: usize,
        mut view: BatchView,
        join_state: &mut JoinWorkerState,
        frames: &mut Vec<(usize, ProbeCursor)>,
        batch_size: usize,
    ) -> Result<Option<BatchView>> {
        for (idx, operator) in self.operators.iter().enumerate().skip(start_op) {
            match operator {
                Operator::Filter {
                    predicate,
                    projection,
                } => {
                    view = join_state.filters.evaluate_view(idx, predicate, view)?;
                    if let Some(columns) = projection {
                        view = view.project_columns(columns)?;
                    }
                    if view.is_empty() {
                        return Ok(None);
                    }
                }
                Operator::Projection(projector) => {
                    view = view.apply_projection(projector)?;
                    if view.is_empty() {
                        return Ok(None);
                    }
                }
                Operator::HashProbe(probe) => {
                    let bid = probe.build_id;
                    let table = &join_state.tables[bid];
                    let resident = join_state.resident_tables[bid].as_ref();
                    let lps = join_state.local_probe_spills[bid].as_mut();
                    let env = join_state.probe_spill_env.as_ref();
                    let Some(mut cursor) = probe.start_probe_view_with_spill(
                        view,
                        table,
                        resident,
                        lps,
                        env,
                        &join_state.probe_reservation,
                    )?
                    else {
                        return Ok(None);
                    };
                    match probe.next_chunk(
                        &mut cursor,
                        table,
                        batch_size,
                        &mut join_state.scratch,
                    )? {
                        OperatorStep::NeedMoreInput(None) => return Ok(None),
                        OperatorStep::NeedMoreInput(Some(out)) => {
                            view = BatchView::all(out);
                        }
                        OperatorStep::HaveMoreOutput(out) => {
                            frames.push((idx, cursor));
                            view = BatchView::all(out);
                        }
                    }
                }
            }
        }
        if view.is_empty() {
            Ok(None)
        } else {
            Ok(Some(view))
        }
    }

    async fn deliver_join_output(
        &self,
        view: BatchView,
        tx: &mpsc::Sender<RecordBatch>,
        sink: &mut WorkerSink,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        match sink {
            WorkerSink::Count(local) => worker.process(|| {
                local.add_rows(view.num_rows())?;
                Ok(true)
            }),
            WorkerSink::GroupCount(local) => {
                let Sink::GroupCount { sink, .. } = &self.sink else {
                    unreachable!()
                };
                worker.process(|| {
                    local.add_view_spillable(&view, sink.key_index, tx)?;
                    Ok(true)
                })
            }
            WorkerSink::Aggregate(local) => worker.process(|| {
                local.add_view_spillable(&view, tx)?;
                Ok(true)
            }),
            WorkerSink::Window(local) => worker.process(|| {
                local.add_view_spillable(view, tx)?;
                Ok(true)
            }),
            WorkerSink::LimitedDistinct(local) => {
                worker.process(|| local.add_view(&view, tx))
            }
            WorkerSink::LimitedAggregate(local) => worker.process(|| {
                local.add_view_spillable(&view, tx)?;
                Ok(true)
            }),
            WorkerSink::TopN(local) => {
                worker
                    .process_async(local.add_view_async(&view, tx))
                    .await?;
                Ok(true)
            }
            WorkerSink::Sort(local) => {
                worker.process_async(local.add_view_async(view, tx)).await?;
                Ok(true)
            }
            WorkerSink::HashJoinBuild(local) => worker.process(|| {
                local.add_view_spillable(&view, tx)?;
                Ok(true)
            }),
            WorkerSink::Result(buffer) => {
                // Avoid copying already-large dense join output batches through the
                // coalescer; only coalesce sparse/small or filtered batches.
                if view.is_all() && view.num_rows() >= (buffer.batch_size / 2).max(1) {
                    return Ok(worker.send(tx, view.into_parts().0).await);
                }
                let mut output = worker.process(|| {
                    buffer.push_view(&[], view)?;
                    buffer.next(&[], false)
                })?;
                while let Some(out) = output {
                    if !worker.send(tx, out).await {
                        return Ok(false);
                    }
                    output = worker.process(|| buffer.next(&[], false))?;
                }
                Ok(true)
            }
        }
    }

    async fn consume_with_joins(
        &self,
        batch: RecordBatch,
        tx: &mpsc::Sender<RecordBatch>,
        batch_size: usize,
        sink: &mut WorkerSink,
        join_state: &mut JoinWorkerState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        self.consume_with_joins_from(0, batch, tx, batch_size, sink, join_state, worker)
            .await
    }

    #[expect(clippy::too_many_arguments)]
    async fn consume_with_joins_from(
        &self,
        start_op: usize,
        batch: RecordBatch,
        tx: &mpsc::Sender<RecordBatch>,
        batch_size: usize,
        sink: &mut WorkerSink,
        join_state: &mut JoinWorkerState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        self.consume_view_with_joins_from(
            start_op,
            BatchView::all(batch),
            tx,
            batch_size,
            sink,
            join_state,
            worker,
        )
        .await
    }

    #[expect(clippy::too_many_arguments)]
    async fn consume_view_with_joins_from(
        &self,
        start_op: usize,
        view: BatchView,
        tx: &mpsc::Sender<RecordBatch>,
        batch_size: usize,
        sink: &mut WorkerSink,
        join_state: &mut JoinWorkerState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        let mut frames: Vec<(usize, ProbeCursor)> = Vec::new();
        let mut produced = worker.process(|| {
            self.advance_join_chain(start_op, view, join_state, &mut frames, batch_size)
        })?;
        loop {
            if let Some(out) = produced
                && !self.deliver_join_output(out, tx, sink, worker).await?
            {
                return Ok(false);
            }
            let Some((op_idx, mut cursor)) = frames.pop() else {
                return Ok(true);
            };
            if tx.is_closed() {
                return Ok(false);
            }
            tokio::task::yield_now().await;
            produced = worker.process(|| {
                let Operator::HashProbe(probe) = &self.operators[op_idx] else {
                    unreachable!()
                };
                let table = &join_state.tables[probe.build_id];
                match probe.next_chunk(
                    &mut cursor,
                    table,
                    batch_size,
                    &mut join_state.scratch,
                )? {
                    OperatorStep::NeedMoreInput(None) => Ok(None),
                    OperatorStep::NeedMoreInput(Some(chunk)) => self.advance_join_chain(
                        op_idx + 1,
                        BatchView::all(chunk),
                        join_state,
                        &mut frames,
                        batch_size,
                    ),
                    OperatorStep::HaveMoreOutput(chunk) => {
                        frames.push((op_idx, cursor));
                        self.advance_join_chain(
                            op_idx + 1,
                            BatchView::all(chunk),
                            join_state,
                            &mut frames,
                            batch_size,
                        )
                    }
                }
            })?;
        }
    }

    async fn consume_view(
        &self,
        view: BatchView,
        tx: &mpsc::Sender<RecordBatch>,
        sink: &mut WorkerSink,
        filters: &mut WorkerFilterState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        match sink {
            WorkerSink::Count(local) => worker.process(|| {
                let rows = match self.count_strategy() {
                    CountStrategy::DirectRows => view.num_rows(),
                    CountStrategy::DirectMask(predicate) => {
                        if view.is_all() {
                            filters.count_filtered_rows(0, predicate, view.batch())?
                        } else {
                            filters.evaluate_view(0, predicate, view)?.num_rows()
                        }
                    }
                    CountStrategy::General => {
                        apply_operators_view_with_filters(&self.operators, view, filters)?
                            .num_rows()
                    }
                };
                local.add_rows(rows)?;
                Ok(true)
            }),
            WorkerSink::GroupCount(local) => {
                let Sink::GroupCount { sink, .. } = &self.sink else {
                    unreachable!()
                };
                worker.process(|| {
                    match self.group_count_strategy(sink.key_index) {
                        GroupCountStrategy::DirectColumn(col_index) => {
                            if view.is_all() {
                                local.add_column_spillable(
                                    view.batch().column(col_index),
                                    tx,
                                )?;
                            } else if !view.is_empty() {
                                local.add_view_spillable(&view, col_index, tx)?;
                            }
                        }
                        GroupCountStrategy::DirectMask {
                            predicate,
                            key_index,
                        } => {
                            if view.is_all()
                                && !filters.is_multi_conjunct(
                                    0,
                                    predicate,
                                    view.batch().schema().as_ref(),
                                )?
                            {
                                local.add_filtered_batch_spillable(
                                    view.batch(),
                                    predicate,
                                    key_index,
                                    tx,
                                )?;
                            } else {
                                let filtered =
                                    filters.evaluate_view(0, predicate, view)?;
                                if !filtered.is_empty() {
                                    local.add_view_spillable(&filtered, key_index, tx)?;
                                }
                            }
                        }
                        GroupCountStrategy::General(col_index) => {
                            let view = apply_operators_view_with_filters(
                                &self.operators,
                                view,
                                filters,
                            )?;
                            if !view.is_empty() {
                                local.add_view_spillable(&view, col_index, tx)?;
                            }
                        }
                    }
                    Ok(true)
                })
            }
            WorkerSink::Aggregate(local) => worker.process(|| {
                let view =
                    apply_operators_view_with_filters(&self.operators, view, filters)?;
                if !view.is_empty() {
                    local.add_view_spillable(&view, tx)?;
                }
                Ok(true)
            }),
            WorkerSink::Window(local) => worker.process(|| {
                let view =
                    apply_operators_view_with_filters(&self.operators, view, filters)?;
                if !view.is_empty() {
                    local.add_view_spillable(view, tx)?;
                }
                Ok(true)
            }),
            WorkerSink::LimitedDistinct(local) => worker.process(|| {
                let view =
                    apply_operators_view_with_filters(&self.operators, view, filters)?;
                if view.is_empty() {
                    return Ok(!local.is_stopped());
                }
                local.add_view(&view, tx)
            }),
            WorkerSink::LimitedAggregate(local) => worker.process(|| {
                let view =
                    apply_operators_view_with_filters(&self.operators, view, filters)?;
                if !view.is_empty() {
                    local.add_view_spillable(&view, tx)?;
                }
                Ok(true)
            }),
            WorkerSink::TopN(local) => {
                let view = worker.process(|| {
                    apply_operators_view_with_filters(&self.operators, view, filters)
                })?;
                if !view.is_empty() {
                    worker
                        .process_async(local.add_view_async(&view, tx))
                        .await?;
                }
                Ok(true)
            }
            WorkerSink::Sort(local) => {
                let view = worker.process(|| {
                    apply_operators_view_with_filters(&self.operators, view, filters)
                })?;
                if !view.is_empty() {
                    worker.process_async(local.add_view_async(view, tx)).await?;
                }
                Ok(true)
            }
            WorkerSink::HashJoinBuild(local) => worker.process(|| {
                let view =
                    apply_operators_view_with_filters(&self.operators, view, filters)?;
                if !view.is_empty() {
                    local.add_view_spillable(&view, tx)?;
                }
                Ok(true)
            }),
            WorkerSink::Result(buffer) => {
                let mut output = worker.process(|| {
                    if view.is_all() {
                        buffer.push_input(&self.operators, view.into_parts().0)?;
                    } else {
                        buffer.push_view(&self.operators, view)?;
                    }
                    buffer.next(&self.operators, false)
                })?;
                while let Some(batch) = output {
                    if !worker.send(tx, batch).await {
                        return Ok(false);
                    }
                    output = worker.process(|| buffer.next(&self.operators, false))?;
                }
                Ok(true)
            }
        }
    }

    async fn finish_worker(
        &self,
        sink: WorkerSink,
        output: &WorkerOutput,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut buffer = match sink {
            WorkerSink::Count(local) => return Ok(WorkerState::Count(local)),
            WorkerSink::GroupCount(local) => return Ok(WorkerState::GroupCount(local)),
            WorkerSink::Aggregate(local) => return Ok(WorkerState::Aggregate(local)),
            WorkerSink::Window(local) => return Ok(WorkerState::Window(local)),
            WorkerSink::LimitedDistinct(_) => return Ok(WorkerState::None),
            WorkerSink::LimitedAggregate(local) => {
                return Ok(WorkerState::LimitedAggregate(local));
            }
            WorkerSink::TopN(local) => {
                if output.tx.is_closed() {
                    return Ok(WorkerState::None);
                }
                let runs = worker
                    .process_async(local.finish_async(output.batch_size, &output.tx))
                    .await?;
                return Ok(WorkerState::SortedRuns(runs));
            }
            WorkerSink::Sort(local) => {
                if output.tx.is_closed() {
                    return Ok(WorkerState::None);
                }
                let runs = worker.process_async(local.finish_async(&output.tx)).await?;
                return Ok(WorkerState::SortedRuns(runs));
            }
            WorkerSink::HashJoinBuild(local) => {
                return Ok(WorkerState::HashJoinBuild(local));
            }
            WorkerSink::Result(buffer) => buffer,
        };
        let tail_ops = if self.has_join() {
            &[][..]
        } else {
            self.operators.as_slice()
        };
        let mut tail = Vec::new();
        while !output.tx.is_closed() {
            let Some(batch) = worker.process(|| buffer.next(tail_ops, true))? else {
                if !tail.is_empty() {
                    output.tails.lock().push((tail, worker));
                }
                break;
            };
            tail.push(batch);
        }
        Ok(WorkerState::None)
    }

    #[expect(clippy::too_many_arguments)]
    fn run_build_pipelines<'a>(
        &'a self,
        label_prefix: Option<&'a str>,
        dag: &'a mut DagRuntime,
        published_filters: &'a mut HashMap<usize, Arc<DynamicJoinFilterData>>,
        context: &'a Arc<TaskContext>,
        plan_metrics: &'a ExecutionPlanMetricsSet,
        measurement: Option<&'a Arc<RunMetrics>>,
        tx: &'a mpsc::Sender<RecordBatch>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<BuildRunOutcome>> + Send + 'a>>
    {
        Box::pin(async move {
            let probes: Vec<(usize, &Arc<HashJoinProbe>)> = self
                .operators
                .iter()
                .enumerate()
                .filter_map(|(op_idx, op)| match op {
                    Operator::HashProbe(probe) => Some((op_idx, probe)),
                    _ => None,
                })
                .collect();
            if probes.is_empty() {
                return Ok(BuildRunOutcome::Ready {
                    tables: Arc::new(Vec::new()),
                    short_circuit_op: None,
                });
            }
            let multi = probes.len() > 1;
            let mut slots: Vec<Option<Arc<FinalizedHashTable>>> =
                vec![None; probes.len()];
            let mut short_circuit_op: Option<usize> = None;

            // Group builds into topological waves of dynamic-filter
            // dependencies, breaking ties in reverse probe order (`probes[N-1]`
            // down to `probes[0]`) so both downstream filters and forward
            // sibling filters (e.g. `part -> partsupp` in TPC-H Q9) publish
            // before consumers open scans.
            let build_waves: Vec<Vec<usize>> = {
                #[cfg(feature = "parquet")]
                {
                    let n = probes.len();
                    let mut filter_id_to_idx: HashMap<usize, usize> =
                        HashMap::with_capacity(n);
                    for (idx, &(_, probe)) in probes.iter().enumerate() {
                        filter_id_to_idx.insert(probe.filter_id, idx);
                    }
                    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
                    let mut indegree: Vec<usize> = vec![0; n];
                    let mut bound_ids = HashSet::new();
                    for (dst, &(_, probe)) in probes.iter().enumerate() {
                        bound_ids.clear();
                        parquet::collect_pipeline_bound_filter_ids(
                            &probe.build_pipeline,
                            dag.stages(),
                            &mut bound_ids,
                        );
                        for fid in &bound_ids {
                            if let Some(&src) = filter_id_to_idx.get(fid)
                                && src != dst
                            {
                                adj[src].push(dst);
                                indegree[dst] += 1;
                            }
                        }
                    }
                    let mut ready: Vec<usize> =
                        (0..n).rev().filter(|&idx| indegree[idx] == 0).collect();
                    let mut scheduled = vec![false; n];
                    let mut waves: Vec<Vec<usize>> = Vec::new();
                    while !ready.is_empty() {
                        let wave = std::mem::take(&mut ready);
                        let mut next_ready = Vec::new();
                        for &u in &wave {
                            scheduled[u] = true;
                            for &v in &adj[u] {
                                indegree[v] -= 1;
                                if indegree[v] == 0 {
                                    next_ready.push(v);
                                }
                            }
                        }
                        next_ready.sort_unstable_by(|a, b| b.cmp(a));
                        ready = next_ready;
                        waves.push(wave);
                    }
                    let remaining: Vec<usize> =
                        (0..n).rev().filter(|&idx| !scheduled[idx]).collect();
                    if !remaining.is_empty() {
                        // Defensive fallback if an unexpected cycle ever occurred.
                        for idx in remaining {
                            waves.push(vec![idx]);
                        }
                    }
                    waves
                }
                #[cfg(not(feature = "parquet"))]
                {
                    (0..probes.len()).rev().map(|idx| vec![idx]).collect()
                }
            };

            let mut unstarted = vec![true; probes.len()];
            let release_unstarted =
                |dag: &mut DagRuntime,
                 unstarted: &[bool],
                 probes: &[(usize, &Arc<HashJoinProbe>)]| {
                    for (idx, &still_pending) in unstarted.iter().enumerate() {
                        if still_pending {
                            dag.release_pipeline_refs(&probes[idx].1.build_pipeline);
                        }
                    }
                };
            let build_label_for = |idx: usize| match (label_prefix, multi) {
                (None, false) => "build".to_owned(),
                (None, true) => format!("build_{idx}"),
                (Some(prefix), false) => format!("{prefix}_build"),
                (Some(prefix), true) => format!("{prefix}_build_{idx}"),
            };

            for wave in build_waves {
                if tx.is_closed() {
                    release_unstarted(dag, &unstarted, &probes);
                    return Ok(BuildRunOutcome::Cancelled);
                }

                // Overlap independent small single-file Parquet builds (1-RG
                // dimension tables like `supplier` / `nation`) with at most one
                // larger stage-free build in the same topological wave so a
                // 1-worker build never stalls 7 idle cores, while avoiding
                // overlapping two large spillable builds.
                #[cfg(feature = "parquet")]
                let (concurrent_group, sequential_rest): (
                    Vec<usize>,
                    Vec<usize>,
                ) = {
                    let mut small_direct = Vec::new();
                    let mut large_direct = Vec::new();
                    let mut stage_builds = Vec::new();
                    for &idx in &wave {
                        let bp = &probes[idx].1.build_pipeline;
                        if pipeline_uses_stage(bp) {
                            stage_builds.push(idx);
                        } else if matches!(&bp.source, Source::Parquet(s) if s.is_small_single_file_build())
                        {
                            small_direct.push(idx);
                        } else {
                            large_direct.push(idx);
                        }
                    }
                    let mut group = Vec::new();
                    let mut rest = Vec::new();
                    if !small_direct.is_empty()
                        && small_direct.len() + large_direct.len() >= 2
                    {
                        group.extend(small_direct);
                        let mut large_iter = large_direct.into_iter();
                        if let Some(first_large) = large_iter.next() {
                            group.push(first_large);
                        }
                        rest.extend(large_iter);
                        rest.extend(stage_builds);
                    } else {
                        rest = wave;
                    }
                    (group, rest)
                };
                #[cfg(not(feature = "parquet"))]
                let (concurrent_group, sequential_rest): (
                    Vec<usize>,
                    Vec<usize>,
                ) = (Vec::new(), wave);

                if !concurrent_group.is_empty() {
                    let mut wave_tasks: JoinSet<
                        Result<(usize, Option<Arc<FinalizedHashTable>>)>,
                    > = JoinSet::new();
                    for &idx in &concurrent_group {
                        unstarted[idx] = false;
                        let bp = Arc::clone(&probes[idx].1.build_pipeline);
                        let lbl = build_label_for(idx);
                        let mut local_filters = published_filters.clone();
                        let ctx = Arc::clone(context);
                        let metrics = plan_metrics.clone();
                        let meas = measurement.cloned();
                        let tx_clone = tx.clone();
                        wave_tasks.spawn(async move {
                            let mut empty_dag = DagRuntime::new(
                                Arc::new(Vec::new()),
                                Vec::new(),
                                None,
                                ctx.memory_pool(),
                            );
                            let res = Self::run_single_build_pipeline(
                                &bp,
                                &lbl,
                                &mut empty_dag,
                                &mut local_filters,
                                &ctx,
                                &metrics,
                                meas.as_ref(),
                                &tx_clone,
                            )
                            .await?;
                            Ok((idx, res))
                        });
                    }
                    while !wave_tasks.is_empty() {
                        let task_res = tokio::select! {
                            biased;
                            _ = tx.closed() => {
                                abort_and_drain(&mut wave_tasks).await;
                                release_unstarted(dag, &unstarted, &probes);
                                drop(slots);
                                return Ok(BuildRunOutcome::Cancelled);
                            }
                            res = wave_tasks.join_next() => res,
                        };
                        let Some(res) = task_res else {
                            break;
                        };
                        let (idx, maybe_table) = match res {
                            Ok(Ok(pair)) => pair,
                            Ok(Err(err)) => {
                                abort_and_drain(&mut wave_tasks).await;
                                release_unstarted(dag, &unstarted, &probes);
                                drop(slots);
                                return Err(err);
                            }
                            Err(err) if err.is_panic() => {
                                abort_and_drain(&mut wave_tasks).await;
                                release_unstarted(dag, &unstarted, &probes);
                                drop(slots);
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Err(err) => {
                                abort_and_drain(&mut wave_tasks).await;
                                release_unstarted(dag, &unstarted, &probes);
                                drop(slots);
                                return Err(exec_datafusion_err!(
                                    "Morsel concurrent build task failed: {err}"
                                ));
                            }
                        };
                        let Some(table) = maybe_table else {
                            abort_and_drain(&mut wave_tasks).await;
                            release_unstarted(dag, &unstarted, &probes);
                            drop(slots);
                            return Ok(BuildRunOutcome::Cancelled);
                        };
                        let (op_idx, probe) = probes[idx];
                        #[cfg(feature = "parquet")]
                        if let Some(df) = table.dynamic_filter() {
                            published_filters.insert(probe.filter_id, Arc::clone(df));
                        }
                        if probe.short_circuits_on_table(&table) {
                            if table.is_empty() && probe.empty_build_short_circuits() {
                                MetricBuilder::new(plan_metrics)
                                    .counter("join_empty_build_short_circuits", 0)
                                    .add(1);
                            } else if probe.kind.is_null_aware_anti()
                                && table.has_null_key()
                            {
                                MetricBuilder::new(plan_metrics)
                                    .counter("join_null_aware_short_circuits", 0)
                                    .add(1);
                            }
                            let has_later_build_emission = probes[idx + 1..]
                                .iter()
                                .any(|(_, p)| p.needs_build_emission());
                            if !has_later_build_emission {
                                abort_and_drain(&mut wave_tasks).await;
                                release_unstarted(dag, &unstarted, &probes);
                                drop(table);
                                drop(slots);
                                return Ok(BuildRunOutcome::ShortCircuitAll);
                            }
                            short_circuit_op = Some(
                                short_circuit_op.map_or(op_idx, |prev| prev.max(op_idx)),
                            );
                        }
                        slots[idx] = Some(table);
                    }
                }

                for idx in sequential_rest {
                    let (op_idx, probe) = probes[idx];
                    if tx.is_closed() {
                        release_unstarted(dag, &unstarted, &probes);
                        return Ok(BuildRunOutcome::Cancelled);
                    }
                    unstarted[idx] = false;
                    let build_label = build_label_for(idx);
                    let Some(table) = Box::pin(Self::run_single_build_pipeline(
                        &probe.build_pipeline,
                        &build_label,
                        dag,
                        published_filters,
                        context,
                        plan_metrics,
                        measurement,
                        tx,
                    ))
                    .await?
                    else {
                        release_unstarted(dag, &unstarted, &probes);
                        return Ok(BuildRunOutcome::Cancelled);
                    };
                    #[cfg(feature = "parquet")]
                    if let Some(df) = table.dynamic_filter() {
                        published_filters.insert(probe.filter_id, Arc::clone(df));
                    }
                    if probe.short_circuits_on_table(&table) {
                        if table.is_empty() && probe.empty_build_short_circuits() {
                            MetricBuilder::new(plan_metrics)
                                .counter("join_empty_build_short_circuits", 0)
                                .add(1);
                        } else if probe.kind.is_null_aware_anti() && table.has_null_key()
                        {
                            MetricBuilder::new(plan_metrics)
                                .counter("join_null_aware_short_circuits", 0)
                                .add(1);
                        }
                        let has_later_build_emission = probes[idx + 1..]
                            .iter()
                            .any(|(_, p)| p.needs_build_emission());
                        if !has_later_build_emission {
                            release_unstarted(dag, &unstarted, &probes);
                            drop(table);
                            drop(slots);
                            return Ok(BuildRunOutcome::ShortCircuitAll);
                        }
                        short_circuit_op = Some(
                            short_circuit_op.map_or(op_idx, |prev| prev.max(op_idx)),
                        );
                    }
                    slots[idx] = Some(table);
                }
            }
            let tables: Vec<Arc<FinalizedHashTable>> = slots
                .into_iter()
                .map(|slot| slot.expect("every build slot populated"))
                .collect();
            Ok(BuildRunOutcome::Ready {
                tables: Arc::new(tables),
                short_circuit_op,
            })
        })
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_build_emission_worker(
        &self,
        op_idx: usize,
        build_id: usize,
        want_matched: bool,
        next_row: &AtomicUsize,
        output: WorkerOutput,
        sink_memory: Option<WorkerSinkMemory>,
        tables: Arc<Vec<Arc<FinalizedHashTable>>>,
        probe_reservation: MemoryReservation,
        probe_spill_env: Option<ProbeSpillEnv>,
        mut worker: WorkerMetrics,
    ) -> Result<WorkerState> {
        let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
        let mut join_state =
            JoinWorkerState::new(tables, probe_reservation, probe_spill_env);
        let Operator::HashProbe(probe) = &self.operators[op_idx] else {
            unreachable!()
        };
        let table = Arc::clone(&join_state.tables[build_id]);
        let FinalizedHashTableKind::Single(single) = &table.kind else {
            return internal_err!("run_build_emission_worker expected SingleHashTable");
        };
        let num_rows = single.num_rows();
        let chunk_rows = output.batch_size.max(1);
        let tx = &output.tx;
        let mut indices = Vec::new();

        while !tx.is_closed() && !sink.is_early_stopped() {
            let start = next_row.fetch_add(chunk_rows, Ordering::Relaxed);
            if start >= num_rows {
                break;
            }
            let end = (start + chunk_rows).min(num_rows);
            worker.claim();
            let batch_opt =
                worker.process(|| -> Result<_> {
                    if probe.kind == hash_join::ProbeJoinKind::BuildMark {
                        if start >= end {
                            Ok(None)
                        } else {
                            Ok(Some(probe.materialize_single_build_mark_batch(
                                single, start, end,
                            )?))
                        }
                    } else {
                        single.collect_build_emission_indices(
                            start,
                            end,
                            want_matched,
                            &mut indices,
                        );
                        if indices.is_empty() {
                            Ok(None)
                        } else {
                            Ok(Some(probe.materialize_single_build_emission_batch(
                                single, &indices,
                            )?))
                        }
                    }
                })?;
            if let Some(batch) = batch_opt {
                let cont = self
                    .consume_with_joins_from(
                        op_idx + 1,
                        batch,
                        tx,
                        output.batch_size,
                        &mut sink,
                        &mut join_state,
                        &mut worker,
                    )
                    .await?;
                if !cont {
                    return Ok(WorkerState::None);
                }
            }
            worker.complete();
            tokio::task::yield_now().await;
        }
        join_state.finish_probe_spills()?;
        drop(join_state);
        self.finish_worker(sink, &output, worker).await
    }

    async fn merge_worker_state_into_targets(
        local: WorkerState,
        targets: &mut BuildEmissionTargets<'_>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        match local {
            WorkerState::None => Ok(true),
            WorkerState::Count(local) => {
                if let Some(combined) = targets.combined_count.as_deref_mut() {
                    combined.combine(local)?;
                }
                Ok(!tx.is_closed())
            }
            WorkerState::GroupCount(local) => {
                if let Some(Some(combined)) = targets.combined_group.as_deref_mut() {
                    combined.merge_from(*local, tx).await
                } else {
                    Ok(!tx.is_closed())
                }
            }
            WorkerState::Aggregate(local) => {
                if let Some(Some(combined)) = targets.combined_agg.as_deref_mut() {
                    combined.merge_from(*local, tx).await
                } else {
                    Ok(!tx.is_closed())
                }
            }
            WorkerState::Window(local) => {
                if let Some(Some(combined)) = targets.combined_window.as_deref_mut() {
                    combined.merge(*local, tx)
                } else {
                    Ok(!tx.is_closed())
                }
            }
            WorkerState::LimitedAggregate(local) => {
                if let Some(Some(combined)) = targets.combined_limited_agg.as_deref_mut()
                {
                    combined.merge_worker(*local, tx).await
                } else {
                    Ok(!tx.is_closed())
                }
            }
            WorkerState::SortedRuns(runs) => {
                if let Some(sorted_runs) = targets.sorted_runs.as_deref_mut() {
                    sorted_runs.extend(runs);
                }
                Ok(!tx.is_closed())
            }
            WorkerState::HashJoinBuild(local) => {
                if let Some(combined_build) = targets.combined_build.as_deref_mut() {
                    combined_build.combine_spillable(*local, tx)?;
                }
                Ok(!tx.is_closed())
            }
        }
    }

    fn make_p2_sink_memory(
        &self,
        context: &Arc<TaskContext>,
        targets: &BuildEmissionTargets<'_>,
    ) -> Option<WorkerSinkMemory> {
        if let Some(shared) = targets.shared_sort_memory {
            Some(WorkerSinkMemory::SharedSort(
                Arc::clone(shared),
                targets.sort_spill.cloned(),
            ))
        } else if let (Sink::LimitedDistinct { .. }, Some(shared)) =
            (&self.sink, targets.shared_limited_distinct)
        {
            let res = MemoryConsumer::new("MorselLimitedDistinctWorker")
                .with_can_spill(targets.sink_spill.is_some())
                .register(context.memory_pool());
            Some(WorkerSinkMemory::LimitedDistinct(Arc::clone(shared), res))
        } else if let (Sink::LimitedAggregate { .. }, Some(shared)) =
            (&self.sink, targets.shared_frozen_groups)
        {
            let res = MemoryConsumer::new("MorselLimitedAggregate")
                .with_can_spill(targets.sink_spill.is_some())
                .register(context.memory_pool());
            Some(WorkerSinkMemory::LimitedAggregate(
                Arc::clone(shared),
                res,
                targets.sink_spill.cloned(),
            ))
        } else if matches!(
            self.sink,
            Sink::Aggregate { .. }
                | Sink::Window { .. }
                | Sink::GroupCount { .. }
                | Sink::TopN { .. }
        ) {
            let consumer_name = match self.sink {
                Sink::GroupCount { .. } => "MorselGroupCount",
                Sink::TopN { .. } => "MorselTopN",
                Sink::Window { .. } => "MorselWindow",
                _ => "MorselAggregate",
            };
            let res = MemoryConsumer::new(consumer_name)
                .with_can_spill(targets.sink_spill.is_some())
                .register(context.memory_pool());
            Some(WorkerSinkMemory::SpillableReservation(
                res,
                targets.sink_spill.cloned(),
            ))
        } else if matches!(self.sink, Sink::HashJoinBuild(_)) {
            let res = MemoryConsumer::new("MorselHashJoinBuild")
                .with_can_spill(targets.build_spill.is_some())
                .register(context.memory_pool());
            Some(WorkerSinkMemory::HashJoinBuild(
                res,
                targets.build_spill.cloned(),
                targets.null_key_spill.cloned(),
            ))
        } else {
            targets
                .sink_reservation
                .map(|r| WorkerSinkMemory::Reservation(r.new_empty()))
        }
    }

    #[expect(clippy::too_many_arguments)]
    async fn emit_single_table_build_rows(
        &self,
        op_idx: usize,
        probe: &HashJoinProbe,
        single: &SingleHashTable,
        output: &WorkerOutput,
        sink: &mut WorkerSink,
        join_state: &mut JoinWorkerState,
        worker: &mut WorkerMetrics,
    ) -> Result<bool> {
        if !probe.needs_build_emission() || single.num_rows() == 0 {
            return Ok(true);
        }
        let want_matched = probe.kind.emit_matched_build();
        let chunk_rows = output.batch_size.max(1);
        let mut indices = Vec::new();
        let mut start = 0usize;
        while start < single.num_rows() {
            if output.tx.is_closed() {
                return Ok(false);
            }
            let end = (start + chunk_rows).min(single.num_rows());
            let batch_opt = if probe.kind == hash_join::ProbeJoinKind::BuildMark {
                Some(probe.materialize_single_build_mark_batch(single, start, end)?)
            } else {
                single.collect_build_emission_indices(
                    start,
                    end,
                    want_matched,
                    &mut indices,
                );
                if indices.is_empty() {
                    None
                } else {
                    Some(
                        probe
                            .materialize_single_build_emission_batch(single, &indices)?,
                    )
                }
            };
            start = end;
            if let Some(batch) = batch_opt {
                let cont = self
                    .consume_with_joins_from(
                        op_idx + 1,
                        batch,
                        &output.tx,
                        output.batch_size,
                        sink,
                        join_state,
                        worker,
                    )
                    .await?;
                if !cont {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    #[expect(clippy::too_many_arguments)]
    fn replay_spilled_join_partition<'a>(
        &'a self,
        op_idx: usize,
        probe: &'a HashJoinProbe,
        build_files: Vec<Arc<dyn SpillFile>>,
        probe_files: Vec<Arc<dyn SpillFile>>,
        build_mgr: &'a SpillManager,
        probe_mgr: Option<&'a SpillManager>,
        meta: &'a RadixBuildMetadata,
        shift: u32,
        depth: usize,
        context: &'a Arc<TaskContext>,
        output: &'a WorkerOutput,
        sink: &'a mut WorkerSink,
        join_state: &'a mut JoinWorkerState,
        worker: &'a mut WorkerMetrics,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<bool>> + Send + 'a>> {
        Box::pin(async move {
            if output.tx.is_closed() || build_files.is_empty() {
                return Ok(!output.tx.is_closed());
            }

            // Probe-empty build partition: skip hash table construction completely.
            if probe_files.is_empty() {
                if probe.needs_build_emission() && !probe.kind.emit_matched_build() {
                    let num_payload_cols = meta.num_payload_cols;
                    let num_key_cols = meta.key_types.len();
                    for sf in build_files {
                        if output.tx.is_closed() {
                            return Ok(false);
                        }
                        let mut stream =
                            build_mgr.read_spill_as_stream_unbuffered(sf, None)?;
                        while let Some(batch_res) = stream.next().await {
                            if output.tx.is_closed() {
                                return Ok(false);
                            }
                            let batch = batch_res?;
                            if batch.num_rows() == 0 {
                                continue;
                            }
                            let (payload_opt, _, _) = unpack_build_spill_batch(
                                &batch,
                                &meta.payload_schema,
                                num_payload_cols,
                                num_key_cols,
                            )?;
                            let payload = match payload_opt {
                                Some(p) => p,
                                None => RecordBatch::try_new_with_options(
                                    Arc::clone(&meta.payload_schema),
                                    vec![],
                                    &arrow::array::RecordBatchOptions::new()
                                        .with_row_count(Some(batch.num_rows())),
                                )?,
                            };
                            let out = probe
                                .materialize_unmatched_build_payload_batch(&payload)?;
                            let cont = self
                                .consume_with_joins_from(
                                    op_idx + 1,
                                    out,
                                    &output.tx,
                                    output.batch_size,
                                    sink,
                                    join_state,
                                    worker,
                                )
                                .await?;
                            if !cont {
                                return Ok(false);
                            }
                        }
                    }
                }
                return Ok(true);
            }

            let probe_mgr = probe_mgr.ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "Missing probe SpillManager for non-empty probe spill files"
                )
            })?;

            // Attempt to load the entire build partition into one SingleHashTable.
            // If `sink` is holding buffered RAM from earlier P2 partitions, spill
            // `sink` and retry once before falling back to recursive split / BNL.
            let mut loaded_table = None;
            for attempt in 0..2 {
                let build_res = MemoryConsumer::new("MorselHashJoinSpillBuild")
                    .with_can_spill(true)
                    .register(context.memory_pool());
                match load_spilled_build_partition_sync_or_async(
                    &build_files,
                    build_mgr,
                    meta,
                    build_res,
                    &output.tx,
                )
                .await
                {
                    Ok(None) => return Ok(false),
                    Ok(Some(single_table)) => {
                        loaded_table = Some(single_table);
                        break;
                    }
                    Err(datafusion_common::DataFusionError::ResourcesExhausted(_)) => {
                        if attempt == 0
                            && let WorkerSink::HashJoinBuild(b) = sink
                            && b.spill_in_memory(&output.tx)?
                        {
                            continue;
                        }
                        break;
                    }
                    Err(err) => return Err(err),
                }
            }
            if let Some(single_table) = loaded_table {
                // Release build spill files immediately before streaming probe!
                drop(build_files);
                let mut local_scratch = ProbeScratch::default();
                let local_probe_res = MemoryConsumer::new("MorselHashJoinSpillProbe")
                    .register(context.memory_pool());
                for pf in probe_files {
                    if output.tx.is_closed() {
                        return Ok(false);
                    }
                    let mut stream =
                        probe_mgr.read_spill_as_stream_unbuffered(pf, None)?;
                    while let Some(batch_res) = stream.next().await {
                        if output.tx.is_closed() {
                            return Ok(false);
                        }
                        let batch = batch_res?;
                        if batch.num_rows() == 0 {
                            continue;
                        }
                        let Some(mut cursor) = probe.start_single_table_probe(
                            BatchView::all(batch),
                            &single_table,
                            &local_probe_res,
                        )?
                        else {
                            continue;
                        };
                        loop {
                            match probe.next_chunk_single(
                                &mut cursor,
                                &single_table,
                                output.batch_size,
                                &mut local_scratch,
                            )? {
                                OperatorStep::NeedMoreInput(opt) => {
                                    if let Some(out) = opt {
                                        let cont = self
                                            .consume_with_joins_from(
                                                op_idx + 1,
                                                out,
                                                &output.tx,
                                                output.batch_size,
                                                sink,
                                                join_state,
                                                worker,
                                            )
                                            .await?;
                                        if !cont {
                                            return Ok(false);
                                        }
                                    }
                                    break;
                                }
                                OperatorStep::HaveMoreOutput(out) => {
                                    let cont = self
                                        .consume_with_joins_from(
                                            op_idx + 1,
                                            out,
                                            &output.tx,
                                            output.batch_size,
                                            sink,
                                            join_state,
                                            worker,
                                        )
                                        .await?;
                                    if !cont {
                                        return Ok(false);
                                    }
                                    tokio::task::yield_now().await;
                                }
                            }
                        }
                    }
                }
                drop(local_probe_res);
                let cont = self
                    .emit_single_table_build_rows(
                        op_idx,
                        probe,
                        &single_table,
                        output,
                        sink,
                        join_state,
                        worker,
                    )
                    .await?;
                drop(single_table);
                return Ok(cont);
            }

            // Recursive radix split on the next disjoint bit window.
            if let Some((next_shift, sub_pairs)) = probe
                .try_repartition_spilled_pair(
                    &build_files,
                    &probe_files,
                    build_mgr,
                    probe_mgr,
                    meta,
                    shift,
                    depth,
                    &output.tx,
                )
                .await?
            {
                // Unlink parent partition files immediately before recursing!
                drop(build_files);
                drop(probe_files);
                for (sub_b, sub_p) in sub_pairs {
                    if output.tx.is_closed() {
                        return Ok(false);
                    }
                    if sub_b.is_empty() && sub_p.is_empty() {
                        continue;
                    }
                    if sub_b.is_empty() {
                        if probe.kind.emits_unmatched_probe() {
                            for pf in sub_p {
                                let mut stream = probe_mgr
                                    .read_spill_as_stream_unbuffered(pf, None)?;
                                while let Some(batch_res) = stream.next().await {
                                    let batch = batch_res?;
                                    if batch.num_rows() == 0 {
                                        continue;
                                    }
                                    let idxs: Vec<u32> =
                                        (0..batch.num_rows() as u32).collect();
                                    let out = probe
                                        .materialize_unmatched_probe_indices_batch(
                                            &batch,
                                            &idxs,
                                            meta.has_null_key,
                                        )?;
                                    let cont = self
                                        .consume_with_joins_from(
                                            op_idx + 1,
                                            out,
                                            &output.tx,
                                            output.batch_size,
                                            sink,
                                            join_state,
                                            worker,
                                        )
                                        .await?;
                                    if !cont {
                                        return Ok(false);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    let cont = self
                        .replay_spilled_join_partition(
                            op_idx,
                            probe,
                            sub_b,
                            sub_p,
                            build_mgr,
                            Some(probe_mgr),
                            meta,
                            next_shift,
                            depth + 1,
                            context,
                            output,
                            sink,
                            join_state,
                            worker,
                        )
                        .await?;
                    if !cont {
                        return Ok(false);
                    }
                }
                return Ok(true);
            }

            // Unsplittable skew fallback (e.g. 100% duplicate keys): block-nested-loop
            // hash sub-pass over memory-bounded build slices with cross-slice
            // `probe_matched` bitset!
            let mut probe_matched: Vec<u64> = Vec::new();
            let mut slice_batches: Vec<RecordBatch> = Vec::new();
            let mut slice_bytes: usize = 0;
            let mut local_scratch = ProbeScratch::default();

            let run_slice = async |slice_batches: Vec<RecordBatch>,
                                   probe_matched: &mut Vec<u64>,
                                   sink: &mut WorkerSink,
                                   join_state: &mut JoinWorkerState,
                                   worker: &mut WorkerMetrics,
                                   local_scratch: &mut ProbeScratch|
                   -> Result<bool> {
                if slice_batches.is_empty() {
                    return Ok(true);
                }
                let slice_res = MemoryConsumer::new("MorselHashJoinBnlSlice")
                    .with_can_spill(true)
                    .register(context.memory_pool());
                let slice_table = build_single_table_from_packed_batches(
                    &slice_batches,
                    meta,
                    &mut hash_join::BloomBuildSink::None,
                    slice_res,
                )?;
                drop(slice_batches);

                let local_probe_res = MemoryConsumer::new("MorselHashJoinBnlProbe")
                    .register(context.memory_pool());
                let mut probe_row_offset = 0usize;
                for pf in &probe_files {
                    if output.tx.is_closed() {
                        return Ok(false);
                    }
                    let mut stream = probe_mgr
                        .read_spill_as_stream_unbuffered(Arc::clone(pf), None)?;
                    while let Some(batch_res) = stream.next().await {
                        if output.tx.is_closed() {
                            return Ok(false);
                        }
                        let batch = batch_res?;
                        let n = batch.num_rows();
                        if n == 0 {
                            continue;
                        }
                        let outs = probe.probe_bnl_slice_batch(
                            &batch,
                            &slice_table,
                            probe_row_offset,
                            probe_matched,
                            output.batch_size,
                            &local_probe_res,
                            local_scratch,
                        )?;
                        probe_row_offset += n;
                        for out in outs {
                            let cont = self
                                .consume_with_joins_from(
                                    op_idx + 1,
                                    out,
                                    &output.tx,
                                    output.batch_size,
                                    sink,
                                    join_state,
                                    worker,
                                )
                                .await?;
                            if !cont {
                                return Ok(false);
                            }
                        }
                    }
                }
                drop(local_probe_res);
                let cont = self
                    .emit_single_table_build_rows(
                        op_idx,
                        probe,
                        &slice_table,
                        output,
                        sink,
                        join_state,
                        worker,
                    )
                    .await?;
                drop(slice_table);
                Ok(cont)
            };

            // Stream build files in bounded slices (checking headroom for building
            // the hash table over each slice!).
            for bf in build_files {
                if output.tx.is_closed() {
                    return Ok(false);
                }
                let mut stream = build_mgr.read_spill_as_stream_unbuffered(bf, None)?;
                while let Some(batch_res) = stream.next().await {
                    if output.tx.is_closed() {
                        return Ok(false);
                    }
                    let batch = batch_res?;
                    if batch.num_rows() == 0 {
                        continue;
                    }
                    // Slice large batches down if needed so each BNL slice fits easily.
                    let max_chunk = output.batch_size.max(256);
                    let mut off = 0usize;
                    while off < batch.num_rows() {
                        let len = (batch.num_rows() - off).min(max_chunk);
                        let sub = batch.slice(off, len);
                        off += len;
                        let b_bytes = get_record_batch_memory_size(&sub);
                        let needed_est =
                            slice_bytes.saturating_add(b_bytes).saturating_mul(4);
                        let probe_res = MemoryConsumer::new("MorselHashJoinBnlCheck")
                            .register(context.memory_pool());
                        let fits = probe_res.try_grow(needed_est).is_ok();
                        drop(probe_res);
                        if !fits && !slice_batches.is_empty() {
                            let to_run = std::mem::take(&mut slice_batches);
                            slice_bytes = 0;
                            if !run_slice(
                                to_run,
                                &mut probe_matched,
                                sink,
                                join_state,
                                worker,
                                &mut local_scratch,
                            )
                            .await?
                            {
                                return Ok(false);
                            }
                        }
                        slice_bytes = slice_bytes.saturating_add(b_bytes);
                        slice_batches.push(sub);
                    }
                }
            }
            if !slice_batches.is_empty()
                && !run_slice(
                    std::mem::take(&mut slice_batches),
                    &mut probe_matched,
                    sink,
                    join_state,
                    worker,
                    &mut local_scratch,
                )
                .await?
            {
                return Ok(false);
            }

            // Emit unmatched probe rows once after all build slices finish.
            if probe.kind.emits_unmatched_probe() {
                let mut probe_row_offset = 0usize;
                let mut unmatched_idx = Vec::new();
                for pf in probe_files {
                    if output.tx.is_closed() {
                        return Ok(false);
                    }
                    let mut stream =
                        probe_mgr.read_spill_as_stream_unbuffered(pf, None)?;
                    while let Some(batch_res) = stream.next().await {
                        if output.tx.is_closed() {
                            return Ok(false);
                        }
                        let batch = batch_res?;
                        let n = batch.num_rows();
                        if n == 0 {
                            continue;
                        }
                        unmatched_idx.clear();
                        for r in 0..n {
                            let g = probe_row_offset + r;
                            let word_idx = g >> 6;
                            let matched = probe_matched
                                .get(word_idx)
                                .is_some_and(|w| (*w & (1u64 << (g & 63))) != 0);
                            if !matched {
                                unmatched_idx.push(r as u32);
                            }
                        }
                        probe_row_offset += n;
                        if !unmatched_idx.is_empty() {
                            let out = probe.materialize_unmatched_probe_indices_batch(
                                &batch,
                                &unmatched_idx,
                                meta.has_null_key,
                            )?;
                            let cont = self
                                .consume_with_joins_from(
                                    op_idx + 1,
                                    out,
                                    &output.tx,
                                    output.batch_size,
                                    sink,
                                    join_state,
                                    worker,
                                )
                                .await?;
                            if !cont {
                                return Ok(false);
                            }
                        }
                    }
                }
            }
            Ok(true)
        })
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_build_emission_pipelines(
        self: &Arc<Self>,
        finalized_tables: &Arc<Vec<Arc<FinalizedHashTable>>>,
        short_circuit_op: Option<usize>,
        label_prefix: Option<&str>,
        output: &WorkerOutput,
        context: &Arc<TaskContext>,
        plan_metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        targets: &mut BuildEmissionTargets<'_>,
    ) -> Result<bool> {
        let multi = finalized_tables.len() > 1;
        let any_spilled = finalized_tables.iter().any(|t| t.has_spilled_partitions());
        let probe_spill_env =
            any_spilled.then(|| ProbeSpillEnv::new(context, plan_metrics));

        for (op_idx, op) in self.operators.iter().enumerate() {
            let Operator::HashProbe(probe) = op else {
                continue;
            };
            if short_circuit_op.is_some_and(|sc| op_idx <= sc) {
                continue;
            }
            let table = &finalized_tables[probe.build_id];
            if table.is_empty() {
                continue;
            }
            let needs_p2 = probe.needs_build_emission() || table.has_spilled_partitions();
            if !needs_p2 {
                continue;
            }
            if output.tx.is_closed() {
                return Ok(false);
            }
            if targets
                .shared_limited_distinct
                .is_some_and(|s| s.is_stopped())
            {
                return Ok(true);
            }
            #[cfg(test)]
            if let Some(gate) = &probe.build_emit_gate {
                gate.wait().await;
            }
            if output.tx.is_closed() {
                return Ok(false);
            }

            MetricBuilder::new(plan_metrics)
                .counter("join_build_emission_pipelines", 0)
                .add(1);

            let emit_label = match (label_prefix, multi) {
                (None, false) => "build_emit".to_owned(),
                (None, true) => format!("build_emit_{}", probe.build_id),
                (Some(prefix), false) => format!("{prefix}_build_emit"),
                (Some(prefix), true) => format!("{prefix}_build_emit_{}", probe.build_id),
            };

            match &table.kind {
                FinalizedHashTableKind::Single(_) => {
                    let chunk_rows = output.batch_size.max(1);
                    let num_chunks = table.num_rows().div_ceil(chunk_rows);
                    let worker_count = self.workers.get().min(num_chunks).max(1);
                    let next_row = Arc::new(AtomicUsize::new(0));
                    let want_matched = probe.kind.emit_matched_build();
                    let build_id = probe.build_id;
                    let probe_reservation = MemoryConsumer::new("MorselHashJoinProbe")
                        .register(context.memory_pool());

                    let mut tasks = JoinSet::new();
                    for id in 0..worker_count {
                        let pipeline = Arc::clone(self);
                        let next_row = Arc::clone(&next_row);
                        let out = output.clone();
                        let tables = Arc::clone(finalized_tables);
                        let probe_res = probe_reservation.new_empty();
                        let sink_memory = self.make_p2_sink_memory(context, targets);
                        let env = probe_spill_env.clone();
                        let worker = WorkerMetrics::for_pipeline(
                            measurement.cloned(),
                            id,
                            &emit_label,
                        );
                        tasks.spawn(async move {
                            pipeline
                                .run_build_emission_worker(
                                    op_idx,
                                    build_id,
                                    want_matched,
                                    &next_row,
                                    out,
                                    sink_memory,
                                    tables,
                                    probe_res,
                                    env,
                                    worker,
                                )
                                .await
                        });
                    }
                    drop(probe_reservation);

                    while let Some(result) = tasks.join_next().await {
                        let local = match result {
                            Ok(Ok(local)) => local,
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
                                    "Morsel join build-emission task failed: {err}"
                                ));
                            }
                        };
                        if !Self::merge_worker_state_into_targets(
                            local, targets, &output.tx,
                        )
                        .await?
                        {
                            abort_and_drain(&mut tasks).await;
                            return Ok(false);
                        }
                    }
                }
                FinalizedHashTableKind::Radix(radix) => {
                    let sink_memory = self.make_p2_sink_memory(context, targets);
                    let mut sink = self.worker_sink(output.batch_size, sink_memory)?;
                    let probe_res = MemoryConsumer::new("MorselHashJoinProbe")
                        .with_can_spill(any_spilled)
                        .register(context.memory_pool());
                    // Downstream JoinWorkerState (for op_idx + 1..); clear this
                    // join's own resident clone so `table.take_resident()` drops
                    // the last strong Arc<ResidentRadixPartitions> immediately!
                    let mut join_state = JoinWorkerState::new(
                        Arc::clone(finalized_tables),
                        probe_res,
                        probe_spill_env.clone(),
                    );
                    join_state.resident_tables[probe.build_id] = None;
                    let mut worker =
                        WorkerMetrics::for_pipeline(measurement.cloned(), 0, &emit_label);

                    // Step 2a: Resident M build emission + NULL-key build rows,
                    // then drop M immediately to free 100% of M's RAM before S!
                    let resident_opt = table.take_resident();
                    if probe.needs_build_emission() {
                        if let Some(resident) = &resident_opt {
                            for part_opt in &resident.partitions {
                                let Some(pt) = part_opt.as_ref() else {
                                    continue;
                                };
                                if !self
                                    .emit_single_table_build_rows(
                                        op_idx,
                                        probe,
                                        pt,
                                        output,
                                        &mut sink,
                                        &mut join_state,
                                        &mut worker,
                                    )
                                    .await?
                                {
                                    return Ok(
                                        sink.is_early_stopped() && !output.tx.is_closed()
                                    );
                                }
                            }
                        }
                        if !probe.kind.emit_matched_build() {
                            let nk_opt = radix.null_key_build.lock().take();
                            if let Some(nk) = nk_opt {
                                for batch in nk.mem_batches {
                                    if output.tx.is_closed() {
                                        return Ok(false);
                                    }
                                    if sink.is_early_stopped() {
                                        return Ok(true);
                                    }
                                    if batch.num_rows() == 0 {
                                        continue;
                                    }
                                    let out = probe
                                        .materialize_unmatched_build_payload_batch(
                                            &batch,
                                        )?;
                                    if !self
                                        .consume_with_joins_from(
                                            op_idx + 1,
                                            out,
                                            &output.tx,
                                            output.batch_size,
                                            &mut sink,
                                            &mut join_state,
                                            &mut worker,
                                        )
                                        .await?
                                    {
                                        return Ok(sink.is_early_stopped()
                                            && !output.tx.is_closed());
                                    }
                                }
                                if !nk.spill_files.is_empty()
                                    && let Some(nk_mgr) =
                                        radix.null_key_spill_manager.as_ref()
                                {
                                    for sf in nk.spill_files {
                                        if output.tx.is_closed() {
                                            return Ok(false);
                                        }
                                        if sink.is_early_stopped() {
                                            return Ok(true);
                                        }
                                        let mut stream = nk_mgr
                                            .read_spill_as_stream_unbuffered(sf, None)?;
                                        while let Some(batch_res) = stream.next().await {
                                            let batch = batch_res?;
                                            if batch.num_rows() == 0 {
                                                continue;
                                            }
                                            let out = probe
                                                .materialize_unmatched_build_payload_batch(
                                                    &batch,
                                                )?;
                                            if !self
                                                .consume_with_joins_from(
                                                    op_idx + 1,
                                                    out,
                                                    &output.tx,
                                                    output.batch_size,
                                                    &mut sink,
                                                    &mut join_state,
                                                    &mut worker,
                                                )
                                                .await?
                                            {
                                                return Ok(sink.is_early_stopped()
                                                    && !output.tx.is_closed());
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Drop resident M NOW so 100% of MemoryPool is available for S!
                    drop(resident_opt);

                    // Step 2b: Process spilled partition pairs p ∈ S one at a time.
                    if radix.spilled_build_mask != 0 {
                        if sink.is_early_stopped() {
                            return Ok(!output.tx.is_closed());
                        }
                        let (probe_mgr, mut probe_files_by_part) =
                            radix.probe_spill_manifest.lock().finish_all()?;
                        let build_mgr = radix
                            .build_spill_manager
                            .as_ref()
                            .expect("build spill manager for spilled join");
                        let num_parts = radix.spilled_build.len();
                        for p in 0..num_parts {
                            if output.tx.is_closed() {
                                return Ok(false);
                            }
                            if sink.is_early_stopped() {
                                return Ok(true);
                            }
                            let Some(build_part) = radix.spilled_build[p].lock().take()
                            else {
                                continue;
                            };
                            let probe_files = if p < probe_files_by_part.len() {
                                std::mem::take(&mut probe_files_by_part[p])
                            } else {
                                Vec::new()
                            };
                            if !self
                                .replay_spilled_join_partition(
                                    op_idx,
                                    probe,
                                    build_part.files,
                                    probe_files,
                                    build_mgr,
                                    probe_mgr.as_ref(),
                                    &radix.meta,
                                    radix.shift,
                                    0,
                                    context,
                                    output,
                                    &mut sink,
                                    &mut join_state,
                                    &mut worker,
                                )
                                .await?
                            {
                                return Ok(
                                    sink.is_early_stopped() && !output.tx.is_closed()
                                );
                            }
                        }
                    }

                    join_state.finish_probe_spills()?;
                    drop(join_state);
                    let local = self.finish_worker(sink, output, worker).await?;
                    if !Self::merge_worker_state_into_targets(local, targets, &output.tx)
                        .await?
                    {
                        return Ok(false);
                    }
                }
            }
        }
        Ok(true)
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_single_build_pipeline(
        build_pipeline: &Arc<Pipeline>,
        build_label: &str,
        dag: &mut DagRuntime,
        published_filters: &mut HashMap<usize, Arc<DynamicJoinFilterData>>,
        context: &Arc<TaskContext>,
        plan_metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<Option<Arc<FinalizedHashTable>>> {
        let Sink::HashJoinBuild(build_sink) = &build_pipeline.sink else {
            return internal_err!("Expected HashJoinBuild sink on join build pipeline");
        };

        let (nested_tables, nested_short_circuit_op) = if build_pipeline.has_join() {
            match build_pipeline
                .run_build_pipelines(
                    Some(build_label),
                    dag,
                    published_filters,
                    context,
                    plan_metrics,
                    measurement,
                    tx,
                )
                .await?
            {
                BuildRunOutcome::Ready {
                    tables,
                    short_circuit_op,
                } => (Some(tables), short_circuit_op),
                BuildRunOutcome::Cancelled => {
                    dag.release_source_ref(&build_pipeline.source);
                    return Ok(None);
                }
                BuildRunOutcome::ShortCircuitAll => {
                    dag.release_source_ref(&build_pipeline.source);
                    let empty_res = MemoryConsumer::new("MorselHashJoinBuild")
                        .register(context.memory_pool());
                    let empty_state =
                        build_sink.new_state_with_spill(empty_res, None, None);
                    let finalized = build_sink
                        .finalize_with_spill(
                            empty_state,
                            build_pipeline.workers.get(),
                            context.memory_pool(),
                            None,
                            None,
                            tx,
                        )
                        .await?;
                    if finalized.is_some() {
                        MetricBuilder::new(plan_metrics)
                            .counter("join_build_finalizations", 0)
                            .add(1);
                    }
                    return Ok(finalized);
                }
            }
        } else {
            (None, None)
        };

        let (build_stage_input, mut build_union_inputs) =
            if nested_short_circuit_op.is_none() {
                match &build_pipeline.source {
                    Source::Stage(stage_src) => {
                        let Some(stage) = ensure_stage(
                            stage_src.stage_id,
                            dag,
                            published_filters,
                            context,
                            plan_metrics,
                            measurement,
                            tx,
                        )
                        .await?
                        else {
                            dag.release_consumer(stage_src.stage_id);
                            return Ok(None);
                        };
                        dag.release_consumer(stage_src.stage_id);
                        (Some(stage), None)
                    }
                    Source::Union(union_src) => {
                        let Some(branches) = prepare_union_branches(
                            union_src,
                            Some(build_label),
                            dag,
                            published_filters,
                            context,
                            plan_metrics,
                            measurement,
                            tx,
                        )
                        .await?
                        else {
                            return Ok(None);
                        };
                        (None, Some(branches))
                    }
                    _ => (None, None),
                }
            } else {
                dag.release_source_ref(&build_pipeline.source);
                (None, None)
            };

        let build_spill = build_sink
            .can_radix_spill()
            .then(|| {
                SpillContext::try_new(
                    context,
                    plan_metrics,
                    Arc::clone(build_sink.build_spill_schema()),
                )
            })
            .flatten();
        let null_key_spill = build_spill.as_ref().and_then(|_| {
            SpillContext::try_new(
                context,
                plan_metrics,
                Arc::clone(build_sink.payload_schema()),
            )
        });
        let can_spill = build_spill.is_some();

        let build_reservation = MemoryConsumer::new("MorselHashJoinBuild")
            .with_can_spill(can_spill)
            .register(context.memory_pool());
        let nested_any_spilled = nested_tables
            .as_ref()
            .is_some_and(|ts| ts.iter().any(|t| t.has_spilled_partitions()));
        let nested_probe_env =
            nested_any_spilled.then(|| ProbeSpillEnv::new(context, plan_metrics));
        let mut combined_build = build_sink.new_state_with_spill(
            MemoryConsumer::new("MorselHashJoinBuild")
                .with_can_spill(can_spill)
                .register(context.memory_pool()),
            build_spill.clone(),
            null_key_spill.clone(),
        );
        let build_output = WorkerOutput {
            tx: tx.clone(),
            batch_size: context.session_config().batch_size(),
            tails: Arc::default(),
        };

        let make_build_worker_mem = || {
            let res = MemoryConsumer::new("MorselHashJoinBuild")
                .with_can_spill(can_spill)
                .register(context.memory_pool());
            Some(WorkerSinkMemory::HashJoinBuild(
                res,
                build_spill.clone(),
                null_key_spill.clone(),
            ))
        };
        let make_nested_join_ctx = || {
            nested_tables.as_ref().map(|t| JoinContext {
                tables: Arc::clone(t),
                probe_reservation: MemoryConsumer::new("MorselHashJoinProbe")
                    .with_can_spill(nested_any_spilled)
                    .register(context.memory_pool()),
                probe_spill_env: nested_probe_env.clone(),
            })
        };

        let mut combine_duration = std::time::Duration::ZERO;
        if nested_short_circuit_op.is_none() {
            let mut tasks = JoinSet::new();
            let mut union_runner: Option<UnionRunner> = None;
            let mut union_pool: Option<Arc<SharedUnionWorkPool>> = None;
            match &build_pipeline.source {
                Source::Memory(source) => {
                    let next = Arc::new(AtomicUsize::new(0));
                    let morsels = source.batches.len().div_ceil(BATCHES_PER_MORSEL);
                    for id in 0..build_pipeline.workers.get().min(morsels) {
                        let (pipeline, next, output) = (
                            Arc::clone(build_pipeline),
                            Arc::clone(&next),
                            build_output.clone(),
                        );
                        let reservation = make_build_worker_mem();
                        let join_ctx = make_nested_join_ctx();
                        let worker = WorkerMetrics::for_pipeline(
                            measurement.cloned(),
                            id,
                            build_label,
                        );
                        tasks.spawn(async move {
                            let source = match &pipeline.source {
                                Source::Memory(source) => source,
                                Source::MetadataValues(_) => unreachable!(),
                                #[cfg(feature = "parquet")]
                                Source::Parquet(_) => unreachable!(),
                                Source::Stage(_) | Source::Union(_) => unreachable!(),
                            };
                            pipeline
                                .run_memory_worker(
                                    source,
                                    &next,
                                    output,
                                    reservation,
                                    join_ctx,
                                    worker,
                                )
                                .await
                        });
                    }
                }
                Source::MetadataValues(_) => {
                    let (pipeline, output) =
                        (Arc::clone(build_pipeline), build_output.clone());
                    let reservation = make_build_worker_mem();
                    let join_ctx = make_nested_join_ctx();
                    let worker =
                        WorkerMetrics::for_pipeline(measurement.cloned(), 0, build_label);
                    tasks.spawn(async move {
                        let Source::MetadataValues(source) = &pipeline.source else {
                            unreachable!()
                        };
                        pipeline
                            .run_metadata_values_worker(
                                source,
                                output,
                                reservation,
                                join_ctx,
                                worker,
                            )
                            .await
                    });
                }
                Source::Stage(_) => {
                    let stage_data = Arc::clone(
                        build_stage_input
                            .as_ref()
                            .expect("bound upstream build stage artifact"),
                    );
                    let next = Arc::new(AtomicUsize::new(0));
                    if !stage_data.spill_files.is_empty()
                        && let Some(spill_manager) = &stage_data.spill_manager
                    {
                        let worker_count = build_pipeline
                            .workers
                            .get()
                            .min(stage_data.spill_files.len());
                        for id in 0..worker_count {
                            let (pipeline, stage_data, spill_manager, next, output) = (
                                Arc::clone(build_pipeline),
                                Arc::clone(&stage_data),
                                spill_manager.clone(),
                                Arc::clone(&next),
                                build_output.clone(),
                            );
                            let reservation = make_build_worker_mem();
                            let join_ctx = make_nested_join_ctx();
                            let worker = WorkerMetrics::for_pipeline(
                                measurement.cloned(),
                                id,
                                build_label,
                            );
                            tasks.spawn(async move {
                                pipeline
                                    .run_spilled_stage_worker(
                                        spill_manager,
                                        &stage_data.spill_files,
                                        &next,
                                        false,
                                        output,
                                        reservation,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    } else {
                        let morsels =
                            stage_data.batches.len().div_ceil(BATCHES_PER_MORSEL);
                        for id in 0..build_pipeline.workers.get().min(morsels) {
                            let (pipeline, stage_data, next, output) = (
                                Arc::clone(build_pipeline),
                                Arc::clone(&stage_data),
                                Arc::clone(&next),
                                build_output.clone(),
                            );
                            let reservation = make_build_worker_mem();
                            let join_ctx = make_nested_join_ctx();
                            let worker = WorkerMetrics::for_pipeline(
                                measurement.cloned(),
                                id,
                                build_label,
                            );
                            tasks.spawn(async move {
                                pipeline
                                    .run_stage_worker(
                                        &stage_data.batches,
                                        &next,
                                        false,
                                        output,
                                        reservation,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    }
                }
                #[cfg(feature = "parquet")]
                Source::Parquet(source) => {
                    let build_workers =
                        source.effective_build_workers(build_pipeline.workers);
                    let ready = source.start(
                        context,
                        &mut tasks,
                        build_workers,
                        measurement,
                        published_filters,
                        true,
                        None,
                        None,
                        None,
                    )?;
                    for id in 0..build_workers.get() {
                        let (pipeline, ready, output) = (
                            Arc::clone(build_pipeline),
                            ready.clone(),
                            build_output.clone(),
                        );
                        let reservation = make_build_worker_mem();
                        let join_ctx = make_nested_join_ctx();
                        let worker = WorkerMetrics::for_pipeline(
                            measurement.cloned(),
                            id,
                            build_label,
                        );
                        tasks.spawn(async move {
                            pipeline
                                .run_parquet_worker(
                                    ready,
                                    output,
                                    reservation,
                                    join_ctx,
                                    worker,
                                )
                                .await
                        });
                    }
                }
                Source::Union(union_src) => {
                    let prepared_branches = build_union_inputs
                        .take()
                        .expect("prepared union branch inputs");
                    let (pool, runner, _) = SharedUnionWorkPool::start(
                        union_src,
                        prepared_branches,
                        build_pipeline.workers,
                        build_pipeline.sink_capacity,
                        false,
                        Some(build_label),
                        context,
                        plan_metrics,
                        measurement,
                        tx,
                        &mut tasks,
                    )?;
                    union_runner = runner;
                    union_pool = Some(Arc::clone(&pool));
                    if !pool.direct_branches.is_empty() || pool.channel_queue.is_some() {
                        for id in 0..build_pipeline.workers.get() {
                            let (pipeline, pool, ctx, output) = (
                                Arc::clone(build_pipeline),
                                Arc::clone(&pool),
                                Arc::clone(context),
                                build_output.clone(),
                            );
                            let reservation = make_build_worker_mem();
                            let join_ctx = make_nested_join_ctx();
                            let worker = WorkerMetrics::for_pipeline(
                                measurement.cloned(),
                                id,
                                build_label,
                            );
                            tasks.spawn(async move {
                                pipeline
                                    .run_union_pool_worker(
                                        pool,
                                        ctx,
                                        output,
                                        reservation,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    }
                }
            }

            loop {
                let result = tokio::select! {
                    biased;
                    _ = tx.closed() => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_build);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(nested_tables);
                        return Ok(None);
                    }
                    branch_res = next_union_branch_result(&mut union_runner) => {
                        match branch_res {
                            Ok(Ok(())) => continue,
                            Ok(Err(err)) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_build);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(nested_tables);
                                return Err(err);
                            }
                            Err(err) if err.is_panic() => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_build);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(nested_tables);
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Err(err) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_build);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(nested_tables);
                                return Err(exec_datafusion_err!(
                                    "Morsel union branch task failed: {err}"
                                ));
                            }
                        }
                    }
                    worker_res = tasks.join_next() => match worker_res {
                        Some(res) => res,
                        None => break,
                    },
                };
                let local = match result {
                    Ok(Ok(local)) => local,
                    Ok(Err(err)) => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_build);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(nested_tables);
                        return Err(err);
                    }
                    Err(err) if err.is_panic() => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_build);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(nested_tables);
                        std::panic::resume_unwind(err.into_panic())
                    }
                    Err(err) => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_build);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(nested_tables);
                        return Err(exec_datafusion_err!(
                            "Morsel build task failed: {err}"
                        ));
                    }
                };
                if let WorkerState::HashJoinBuild(local) = local {
                    let start = measurement.map(|_| Instant::now());
                    if let Err(err) = combined_build.combine_spillable(*local, tx) {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_build);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(nested_tables);
                        return Err(err);
                    }
                    if let Some(start) = start {
                        combine_duration += start.elapsed();
                    }
                }
                if tx.is_closed() {
                    if let Some(pool) = &union_pool {
                        pool.cancel_all();
                    }
                    drop(combined_build);
                    abort_and_drain(&mut tasks).await;
                    cancel_union_runner(&mut union_runner).await;
                    drop(union_pool);
                    drop(nested_tables);
                    return Ok(None);
                }
            }
            if let Some(runner) = union_runner.as_mut() {
                while let Some(res) = runner.branch_tasks.join_next().await {
                    match res {
                        Ok(Ok(())) => {}
                        Ok(Err(err)) => {
                            if let Some(pool) = &union_pool {
                                pool.cancel_all();
                            }
                            drop(combined_build);
                            runner.cancel_and_drain().await;
                            drop(union_pool);
                            drop(nested_tables);
                            return Err(err);
                        }
                        Err(err) if err.is_panic() => {
                            if let Some(pool) = &union_pool {
                                pool.cancel_all();
                            }
                            drop(combined_build);
                            runner.cancel_and_drain().await;
                            drop(union_pool);
                            drop(nested_tables);
                            std::panic::resume_unwind(err.into_panic())
                        }
                        Err(err) => {
                            if let Some(pool) = &union_pool {
                                pool.cancel_all();
                            }
                            drop(combined_build);
                            runner.cancel_and_drain().await;
                            drop(union_pool);
                            drop(nested_tables);
                            return Err(exec_datafusion_err!(
                                "Morsel union branch task failed: {err}"
                            ));
                        }
                    }
                }
                runner.finish_forwarder().await;
            }
            drop(union_pool);
        }
        drop(build_stage_input);

        if let Some(tables) = &nested_tables {
            if nested_any_spilled {
                // Free memory held by P1 build rows before P2 replays spilled
                // nested join partitions.
                let _ = combined_build.spill_in_memory(tx)?;
            }
            let mut targets = BuildEmissionTargets {
                combined_count: None,
                combined_group: None,
                combined_agg: None,
                combined_window: None,
                combined_limited_agg: None,
                shared_limited_distinct: None,
                shared_frozen_groups: None,
                sorted_runs: None,
                combined_build: Some(&mut combined_build),
                sink_reservation: Some(&build_reservation),
                sink_spill: None,
                build_spill: build_spill.as_ref(),
                null_key_spill: null_key_spill.as_ref(),
                shared_sort_memory: None,
                sort_spill: None,
            };
            let cont = Box::pin(build_pipeline.run_build_emission_pipelines(
                tables,
                nested_short_circuit_op,
                Some(build_label),
                &build_output,
                context,
                plan_metrics,
                measurement,
                &mut targets,
            ))
            .await;
            match cont {
                Ok(true) => {}
                Ok(false) => {
                    drop(combined_build);
                    drop(build_reservation);
                    drop(nested_tables);
                    return Ok(None);
                }
                Err(err) => {
                    drop(combined_build);
                    drop(build_reservation);
                    drop(nested_tables);
                    return Err(err);
                }
            }
        }
        drop(build_reservation);
        drop(nested_tables);

        if tx.is_closed() {
            return Ok(None);
        }
        #[cfg(test)]
        if let Some(gate) = &build_sink.finalize_gate {
            gate.wait().await;
        }
        if tx.is_closed() {
            return Ok(None);
        }

        let finalize_start = measurement.map(|_| Instant::now());
        let finalized = build_sink
            .finalize_with_spill(
                combined_build,
                build_pipeline.workers.get(),
                context.memory_pool(),
                build_spill,
                null_key_spill,
                tx,
            )
            .await?;
        if let Some(run) = measurement {
            run.record_pipeline_time(
                build_label,
                "morsel_join_combine_work",
                combine_duration,
            );
            if let Some(start) = finalize_start {
                run.record_pipeline_time(
                    build_label,
                    "morsel_join_finalize_work",
                    start.elapsed(),
                );
            }
        }
        if finalized.is_some() {
            MetricBuilder::new(plan_metrics)
                .counter("join_build_finalizations", 0)
                .add(1);
        }
        Ok(finalized)
    }

    fn post_sort(&self) -> Option<&PostSort> {
        match &self.sink {
            Sink::Count { post_sort, .. }
            | Sink::GroupCount { post_sort, .. }
            | Sink::Aggregate { post_sort, .. }
            | Sink::Window { post_sort, .. } => post_sort.as_ref(),
            Sink::Result
            | Sink::TopN { .. }
            | Sink::Sort { .. }
            | Sink::Limit { .. }
            | Sink::LimitedDistinct { .. }
            | Sink::LimitedAggregate { .. }
            | Sink::HashJoinBuild(_) => None,
        }
    }

    async fn finalize_direct_sort(
        sink: &SortSink,
        result_operators: &[Operator],
        sorted_runs: Vec<SortedRun>,
        fin: SortFinalizeCtx<'_>,
        tx: mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if tx.is_closed() {
            return Ok(());
        }
        #[cfg(test)]
        if let Some(gate) = &sink.finalize_gate {
            gate.wait().await;
        }
        if tx.is_closed() {
            return Ok(());
        }
        let finalize_start = fin.measurement.map(|_| Instant::now());
        MetricBuilder::new(fin.metrics)
            .counter("sort_finalizations", 0)
            .add(1);
        sink.finalize_and_emit(
            sorted_runs,
            result_operators,
            fin.batch_size,
            fin.context.memory_pool(),
            fin.spill,
            tx,
            fin.measurement,
        )
        .await?;
        if let (Some(run), Some(start)) = (fin.measurement, finalize_start) {
            run.record_pipeline_time(
                "sort",
                "morsel_sort_finalize_work",
                start.elapsed(),
            );
        }
        Ok(())
    }

    async fn finalize_direct_topn(
        sink: &TopNSink,
        result_operators: &[Operator],
        sorted_runs: Vec<SortedRun>,
        fin: SortFinalizeCtx<'_>,
        tx: mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if tx.is_closed() {
            return Ok(());
        }
        #[cfg(test)]
        if let Some(gate) = &sink.finalize_gate {
            gate.wait().await;
        }
        if tx.is_closed() {
            return Ok(());
        }
        let finalize_start = fin.measurement.map(|_| Instant::now());
        MetricBuilder::new(fin.metrics)
            .counter("topn_finalizations", 0)
            .add(1);
        sink.finalize_and_emit(
            sorted_runs,
            result_operators,
            fin.batch_size,
            fin.context.memory_pool(),
            fin.spill,
            tx,
            fin.measurement,
        )
        .await?;
        if let (Some(run), Some(start)) = (fin.measurement, finalize_start) {
            run.record_pipeline_time(
                "topn",
                "morsel_topn_finalize_work",
                start.elapsed(),
            );
        }
        Ok(())
    }

    async fn run_post_sort_stage(
        self: &Arc<Self>,
        finalized_agg: FinalizedAggOutput,
        batch_size: usize,
        context: &Arc<TaskContext>,
        metrics: &ExecutionPlanMetricsSet,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<&Arc<RunMetrics>>,
    ) -> Result<()> {
        if tx.is_closed() {
            return Ok(());
        }
        let Some(post_sort) = self.post_sort() else {
            return internal_err!("Expected PostSort stage on aggregate sink");
        };
        let (consumer_name, stage_label) = match post_sort {
            PostSort::TopN { .. } => ("MorselTopN", "topn"),
            PostSort::Sort { .. } => ("MorselSort", "sort"),
        };
        let agg_spilled = match &finalized_agg {
            FinalizedAggOutput::Count(_) => false,
            FinalizedAggOutput::GroupCount(f) => f.has_spilled(),
            FinalizedAggOutput::Aggregate(f) => f.has_spilled(),
            FinalizedAggOutput::Window(f) => f.has_spilled(),
        };
        let sort_workers = match &finalized_agg {
            FinalizedAggOutput::Count(_) => 1,
            FinalizedAggOutput::GroupCount(_)
            | FinalizedAggOutput::Aggregate(_)
            | FinalizedAggOutput::Window(_) => {
                if agg_spilled {
                    1
                } else {
                    self.workers.get()
                }
            }
        };

        let (agg_tx, agg_rx) = mpsc::channel(result_capacity(self.workers));
        let agg_rx = Arc::new(tokio::sync::Mutex::new(agg_rx));
        let mut tasks: JoinSet<Result<Vec<SortedRun>>> = JoinSet::new();

        // Producer task: streams finalized aggregate output through agg_result_operators.
        {
            let pipeline = Arc::clone(self);
            let pool = Arc::clone(context.memory_pool());
            let agg_workers = self.workers.get();
            tasks.spawn(async move {
                match finalized_agg {
                    FinalizedAggOutput::Count(finalized) => {
                        let Sink::Count {
                            result_operators, ..
                        } = &pipeline.sink
                        else {
                            unreachable!()
                        };
                        Self::run_count_result(finalized, result_operators, agg_tx, None)
                            .await?;
                    }
                    FinalizedAggOutput::GroupCount(finalized) => {
                        finalized
                            .emit(
                                ResultOpsRef::Pipeline(Arc::clone(&pipeline)),
                                agg_workers,
                                batch_size,
                                &pool,
                                agg_tx,
                                None,
                            )
                            .await?;
                    }
                    FinalizedAggOutput::Aggregate(finalized) => {
                        finalized
                            .emit(
                                ResultOpsRef::Pipeline(Arc::clone(&pipeline)),
                                agg_workers,
                                batch_size,
                                &pool,
                                agg_tx,
                                None,
                            )
                            .await?;
                    }
                    FinalizedAggOutput::Window(finalized) => {
                        finalized
                            .emit(
                                ResultOpsRef::Pipeline(Arc::clone(&pipeline)),
                                agg_workers,
                                batch_size,
                                &pool,
                                agg_tx,
                                None,
                            )
                            .await?;
                    }
                }
                Ok(Vec::new())
            });
        }

        // Consumer tasks: dynamically claim finalized aggregate batches and feed local TopN / Sort.
        let stage_reservation = MemoryConsumer::new(consumer_name)
            .with_can_spill(true)
            .register(context.memory_pool());
        let shared_sort_memory = matches!(post_sort, PostSort::Sort { .. }).then(|| {
            let s = SharedSortMemory::new(stage_reservation.new_empty());
            if agg_spilled {
                s.mark_spilled();
            }
            s
        });
        let post_sort_spill = match post_sort {
            PostSort::Sort { sink, .. } => {
                SpillContext::try_new(context, metrics, Arc::clone(sink.input_schema()))
            }
            PostSort::TopN { sink, .. } => {
                SpillContext::try_new(context, metrics, Arc::clone(sink.input_schema()))
            }
        };
        for id in 0..sort_workers {
            let pipeline = Arc::clone(self);
            let agg_rx = Arc::clone(&agg_rx);
            let output_tx = tx.clone();
            let reservation = MemoryConsumer::new(consumer_name)
                .with_can_spill(post_sort_spill.is_some())
                .register(context.memory_pool());
            let shared_sort = shared_sort_memory.as_ref().map(Arc::clone);
            let spill_ctx = post_sort_spill.clone();
            let mut worker =
                WorkerMetrics::for_pipeline(measurement.cloned(), id, stage_label);
            tasks.spawn(async move {
                let Some(ps) = pipeline.post_sort() else {
                    unreachable!()
                };
                enum LocalPostState {
                    TopN(Box<TopNState>),
                    Sort(Box<SortState>),
                }
                let mut local = match ps {
                    PostSort::TopN { sink, .. } => LocalPostState::TopN(Box::new(
                        sink.new_state_with_spill(reservation, spill_ctx, batch_size)?,
                    )),
                    PostSort::Sort { sink, .. } => {
                        LocalPostState::Sort(Box::new(sink.new_state_with_spill(
                            shared_sort.expect("shared sort memory"),
                            spill_ctx,
                            batch_size,
                        )))
                    }
                };
                loop {
                    let maybe_batch = tokio::select! {
                        biased;
                        _ = output_tx.closed() => return Ok(Vec::new()),
                        batch = async { agg_rx.lock().await.recv().await } => batch,
                    };
                    let Some(batch) = maybe_batch else {
                        break;
                    };
                    if output_tx.is_closed() {
                        return Ok(Vec::new());
                    }
                    worker.claim();
                    match &mut local {
                        LocalPostState::TopN(s) => {
                            worker
                                .process_async(
                                    s.add_view_async(&BatchView::all(batch), &output_tx),
                                )
                                .await?;
                        }
                        LocalPostState::Sort(s) => {
                            worker
                                .process_async(
                                    s.add_view_async(BatchView::all(batch), &output_tx),
                                )
                                .await?;
                        }
                    }
                    worker.complete();
                    tokio::task::yield_now().await;
                }
                if output_tx.is_closed() {
                    return Ok(Vec::new());
                }
                let runs = match local {
                    LocalPostState::TopN(s) => {
                        worker
                            .process_async(s.finish_async(batch_size, &output_tx))
                            .await?
                    }
                    LocalPostState::Sort(s) => {
                        worker.process_async(s.finish_async(&output_tx)).await?
                    }
                };
                Ok(runs)
            });
        }
        drop(stage_reservation);
        drop(shared_sort_memory);
        drop(agg_rx);

        let mut sorted_runs = Vec::new();
        while let Some(result) = tasks.join_next().await {
            let runs = match result {
                Ok(Ok(runs)) => runs,
                Ok(Err(err)) => {
                    drop(sorted_runs);
                    abort_and_drain(&mut tasks).await;
                    return Err(err);
                }
                Err(err) if err.is_panic() => {
                    drop(sorted_runs);
                    abort_and_drain(&mut tasks).await;
                    std::panic::resume_unwind(err.into_panic())
                }
                Err(err) => {
                    drop(sorted_runs);
                    abort_and_drain(&mut tasks).await;
                    return Err(exec_datafusion_err!(
                        "Morsel post-sort task failed: {err}"
                    ));
                }
            };
            sorted_runs.extend(runs);
            if tx.is_closed() {
                drop(sorted_runs);
                abort_and_drain(&mut tasks).await;
                return Ok(());
            }
        }

        let fin = SortFinalizeCtx {
            batch_size,
            context,
            metrics,
            spill: post_sort_spill,
            measurement: measurement.map(Arc::as_ref),
        };
        match post_sort {
            PostSort::TopN {
                sink,
                result_operators,
            } => {
                Self::finalize_direct_topn(sink, result_operators, sorted_runs, fin, tx)
                    .await
            }
            PostSort::Sort {
                sink,
                result_operators,
            } => {
                Self::finalize_direct_sort(sink, result_operators, sorted_runs, fin, tx)
                    .await
            }
        }
    }

    async fn run_count_result(
        finalized: FinalizedCount,
        operators: &[Operator],
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<()> {
        if !tx.is_closed() {
            let batch = apply_operators(operators, finalized.into_batch())?;
            if batch.num_rows() > 0 {
                if let Some(run) = measurement {
                    metrics::send(run, None, &tx, batch).await;
                } else {
                    let _ = tx.send(batch).await;
                }
            }
        }
        Ok(())
    }

    /// Phase 1 + 1.5: execute join build pipelines (publishing dynamic join
    /// filters before opening upstream probe stages), then materialize any
    /// `StageSource` required by `self.source` unless short-circuited.
    #[expect(clippy::too_many_arguments)]
    pub(super) fn prepare_execution<'a>(
        self: &'a Arc<Self>,
        label_prefix: Option<&'a str>,
        dag: &'a mut DagRuntime,
        published_filters: &'a mut HashMap<usize, Arc<DynamicJoinFilterData>>,
        context: &'a Arc<TaskContext>,
        metrics: &'a ExecutionPlanMetricsSet,
        measurement: Option<&'a Arc<RunMetrics>>,
        cancel_tx: &'a mpsc::Sender<RecordBatch>,
    ) -> BoxFuture<'a, Result<Option<PreparedPipeline>>> {
        Box::pin(async move {
            if cancel_tx.is_closed() {
                dag.release_pipeline_refs(self);
                return Ok(None);
            }
            if self.sink.is_zero_fetch() {
                dag.release_pipeline_refs(self);
                return Ok(Some(PreparedPipeline {
                    finalized_tables: None,
                    short_circuit_op: None,
                    skip_all: true,
                    probe_stage_input: None,
                    union_branch_inputs: None,
                    published_filters: HashMap::new(),
                }));
            }

            let (finalized_tables, short_circuit_op, skip_all) = if self.has_join() {
                match self
                    .run_build_pipelines(
                        label_prefix,
                        dag,
                        published_filters,
                        context,
                        metrics,
                        measurement,
                        cancel_tx,
                    )
                    .await?
                {
                    BuildRunOutcome::Ready {
                        tables,
                        short_circuit_op,
                    } => (Some(tables), short_circuit_op, false),
                    BuildRunOutcome::ShortCircuitAll => (None, None, true),
                    BuildRunOutcome::Cancelled => {
                        dag.release_source_ref(&self.source);
                        return Ok(None);
                    }
                }
            } else {
                (None, None, false)
            };

            let skip_probe = skip_all || short_circuit_op.is_some();
            let (probe_stage_input, union_branch_inputs) = if skip_probe {
                dag.release_source_ref(&self.source);
                (None, None)
            } else {
                match &self.source {
                    Source::Stage(stage_src) => {
                        let Some(stage) = ensure_stage(
                            stage_src.stage_id,
                            dag,
                            published_filters,
                            context,
                            metrics,
                            measurement,
                            cancel_tx,
                        )
                        .await?
                        else {
                            dag.release_consumer(stage_src.stage_id);
                            return Ok(None);
                        };
                        dag.release_consumer(stage_src.stage_id);
                        (Some(stage), None)
                    }
                    Source::Union(union_src) => {
                        let Some(branches) = prepare_union_branches(
                            union_src,
                            label_prefix,
                            dag,
                            published_filters,
                            context,
                            metrics,
                            measurement,
                            cancel_tx,
                        )
                        .await?
                        else {
                            return Ok(None);
                        };
                        (None, Some(branches))
                    }
                    _ => (None, None),
                }
            };

            Ok(Some(PreparedPipeline {
                finalized_tables,
                short_circuit_op,
                skip_all,
                probe_stage_input,
                union_branch_inputs,
                published_filters: published_filters.clone(),
            }))
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn run_prepared_to_tx<'a>(
        self: Arc<Self>,
        label_prefix: Option<&'a str>,
        prepared: PreparedPipeline,
        context: &'a Arc<TaskContext>,
        metrics: &'a ExecutionPlanMetricsSet,
        measurement: Option<&'a Arc<RunMetrics>>,
        tx: mpsc::Sender<RecordBatch>,
        cancel_tx: mpsc::Sender<RecordBatch>,
    ) -> BoxFuture<'a, Result<()>> {
        Box::pin(async move {
            if let Sink::Limit {
                skip,
                fetch,
                result_operators,
            } = &self.sink
            {
                if *fetch == Some(0) || cancel_tx.is_closed() || tx.is_closed() {
                    return Ok(());
                }
                let (limit_tx, mut limit_rx) =
                    mpsc::channel(result_capacity(self.workers));
                let mut inner_tasks: JoinSet<Result<()>> = JoinSet::new();
                {
                    let pipeline = Arc::clone(&self);
                    let ctx = Arc::clone(context);
                    let metrics = metrics.clone();
                    let meas = measurement.cloned();
                    let label = label_prefix.map(str::to_owned);
                    let cancel = cancel_tx.clone();
                    inner_tasks.spawn(async move {
                        Box::pin(pipeline.run_prepared_body_to_tx(
                            label.as_deref(),
                            prepared,
                            &ctx,
                            &metrics,
                            meas.as_ref(),
                            limit_tx,
                            cancel,
                        ))
                        .await
                    });
                }

                let mut remaining_skip = *skip;
                let mut remaining_fetch = *fetch;
                let mut inner_done = false;

                loop {
                    let maybe_batch = if !inner_done {
                        tokio::select! {
                            biased;
                            _ = cancel_tx.closed() => {
                                drop(limit_rx);
                                while inner_tasks.join_next().await.is_some() {}
                                return Ok(());
                            }
                            result = inner_tasks.join_next() => {
                                inner_done = true;
                                match result {
                                    Some(Ok(Ok(()))) | None => continue,
                                    Some(Ok(Err(err))) => {
                                        drop(limit_rx);
                                        return Err(err);
                                    }
                                    Some(Err(err)) if err.is_panic() => {
                                        drop(limit_rx);
                                        std::panic::resume_unwind(err.into_panic())
                                    }
                                    Some(Err(err)) => {
                                        drop(limit_rx);
                                        return Err(exec_datafusion_err!(
                                            "Morsel limit task failed: {err}"
                                        ));
                                    }
                                }
                            }
                            batch = limit_rx.recv() => batch,
                        }
                    } else {
                        limit_rx.recv().await
                    };

                    let Some(mut batch) = maybe_batch else {
                        break;
                    };
                    if cancel_tx.is_closed() || tx.is_closed() {
                        drop(limit_rx);
                        while inner_tasks.join_next().await.is_some() {}
                        return Ok(());
                    }
                    let orig_rows = batch.num_rows();
                    if orig_rows == 0 {
                        continue;
                    }
                    if remaining_skip >= orig_rows {
                        remaining_skip -= orig_rows;
                        continue;
                    }
                    if remaining_skip > 0 {
                        batch = batch.slice(remaining_skip, orig_rows - remaining_skip);
                        remaining_skip = 0;
                    }
                    if let Some(rem) = remaining_fetch.as_mut() {
                        if *rem == 0 {
                            drop(limit_rx);
                            while inner_tasks.join_next().await.is_some() {}
                            return Ok(());
                        }
                        if batch.num_rows() > *rem {
                            batch = batch.slice(0, *rem);
                        }
                        *rem -= batch.num_rows();
                    }
                    if batch.num_columns() > 0
                        && batch.num_rows().saturating_mul(2) < orig_rows
                        && u32::try_from(batch.num_rows()).is_ok()
                    {
                        let indices =
                            UInt32Array::from_iter_values(0..batch.num_rows() as u32);
                        let compacted = take_record_batch(&batch, &indices)?;
                        batch = sort::gc_view_batch(&compacted)?;
                    }
                    let out = apply_operators(result_operators, batch)?;
                    if out.num_rows() > 0 {
                        let sent = if let Some(run) = measurement {
                            metrics::send(run, None, &tx, out).await
                        } else {
                            tx.send(out).await.is_ok()
                        };
                        if !sent {
                            drop(limit_rx);
                            while inner_tasks.join_next().await.is_some() {}
                            return Ok(());
                        }
                    }
                    if remaining_fetch == Some(0) {
                        drop(limit_rx);
                        while inner_tasks.join_next().await.is_some() {}
                        return Ok(());
                    }
                }

                if !inner_done {
                    while let Some(result) = inner_tasks.join_next().await {
                        match result {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => return Err(err),
                            Err(err) if err.is_panic() => {
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Err(err) => {
                                return Err(exec_datafusion_err!(
                                    "Morsel limit task failed: {err}"
                                ));
                            }
                        }
                    }
                }
                return Ok(());
            }

            Box::pin(self.run_prepared_body_to_tx(
                label_prefix,
                prepared,
                context,
                metrics,
                measurement,
                tx,
                cancel_tx,
            ))
            .await
        })
    }

    #[expect(clippy::too_many_arguments)]
    async fn run_prepared_body_to_tx(
        self: Arc<Self>,
        label_prefix: Option<&str>,
        prepared: PreparedPipeline,
        context: &Arc<TaskContext>,
        metrics: &ExecutionPlanMetricsSet,
        measurement: Option<&Arc<RunMetrics>>,
        tx: mpsc::Sender<RecordBatch>,
        cancel_tx: mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let output = WorkerOutput {
            tx,
            batch_size: context.session_config().batch_size(),
            tails: Arc::default(),
        };
        let has_join = self.has_join();

        if cancel_tx.is_closed() || output.tx.is_closed() {
            return Ok(());
        }

        let PreparedPipeline {
            finalized_tables,
            short_circuit_op,
            skip_all,
            probe_stage_input,
            mut union_branch_inputs,
            published_filters,
        } = prepared;
        #[cfg(not(feature = "parquet"))]
        let _ = &published_filters;

        let sink_spill = match &self.sink {
            Sink::GroupCount { sink, .. } => {
                SpillContext::try_new(context, metrics, sink.partial_schema())
            }
            Sink::Aggregate { sink, .. } => sink
                .partial_schema()
                .and_then(|s| SpillContext::try_new(context, metrics, Arc::clone(s))),
            Sink::Window { sink, .. } => {
                SpillContext::try_new(context, metrics, Arc::clone(sink.input_schema()))
            }
            Sink::LimitedDistinct { sink, .. } => {
                SpillContext::try_new(context, metrics, sink.partial_schema())
            }
            Sink::LimitedAggregate { sink, .. } => sink
                .partial_schema()
                .and_then(|s| SpillContext::try_new(context, metrics, s)),
            Sink::TopN { sink, .. } => {
                SpillContext::try_new(context, metrics, Arc::clone(sink.input_schema()))
            }
            _ => None,
        };
        let sink_reservation = match &self.sink {
            Sink::GroupCount { .. } => Some(
                MemoryConsumer::new("MorselGroupCount")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool()),
            ),
            Sink::Aggregate { .. } => Some(
                MemoryConsumer::new("MorselAggregate")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool()),
            ),
            Sink::Window { .. } => Some(
                MemoryConsumer::new("MorselWindow")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool()),
            ),
            Sink::TopN { .. } => Some(
                MemoryConsumer::new("MorselTopN")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool()),
            ),
            Sink::Sort { .. } => None,
            Sink::Result
            | Sink::Count { .. }
            | Sink::Limit { .. }
            | Sink::LimitedDistinct { .. }
            | Sink::LimitedAggregate { .. }
            | Sink::HashJoinBuild(_) => None,
        };
        let shared_sort_memory = matches!(&self.sink, Sink::Sort { .. }).then(|| {
            SharedSortMemory::new(
                MemoryConsumer::new("MorselSort")
                    .with_can_spill(true)
                    .register(context.memory_pool()),
            )
        });
        let sort_spill = match &self.sink {
            Sink::Sort { sink, .. } => {
                SpillContext::try_new(context, metrics, Arc::clone(sink.input_schema()))
            }
            _ => None,
        };
        let mut combined_group = match &self.sink {
            Sink::GroupCount { sink, .. } => {
                let res = MemoryConsumer::new("MorselGroupCount")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool());
                Some(sink.new_state_with_spill(res, sink_spill.clone()))
            }
            _ => None,
        };
        let mut combined_agg = match &self.sink {
            Sink::Aggregate { sink, .. } => {
                let res = MemoryConsumer::new("MorselAggregate")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool());
                Some(sink.new_state_with_spill(res, sink_spill.clone())?)
            }
            _ => None,
        };
        let mut combined_window = match &self.sink {
            Sink::Window { sink, .. } => {
                let res = MemoryConsumer::new("MorselWindow")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool());
                Some(sink.new_state_with_spill(res, sink_spill.clone()))
            }
            _ => None,
        };
        let shared_limited_distinct = match &self.sink {
            Sink::LimitedDistinct { sink, .. } if sink.fetch() > 0 => {
                let res = MemoryConsumer::new("MorselLimitedDistinct")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool());
                Some(sink.new_shared(res, sink_spill.clone())?)
            }
            _ => None,
        };
        let shared_frozen_groups = match &self.sink {
            Sink::LimitedAggregate { sink, .. } if sink.fetch() > 0 => {
                let res = MemoryConsumer::new("MorselLimitedAggregate")
                    .register(context.memory_pool());
                #[cfg(feature = "parquet")]
                let dyn_binding = match &self.source {
                    Source::Parquet(pq) => pq.dynamic_frozen_group_filter(),
                    _ => None,
                };
                Some(sink.new_shared(
                    res,
                    sink_spill.is_some(),
                    #[cfg(feature = "parquet")]
                    dyn_binding,
                )?)
            }
            _ => None,
        };
        let mut combined_limited_agg = match (&self.sink, &shared_frozen_groups) {
            (Sink::LimitedAggregate { sink, .. }, Some(shared)) => {
                let res = MemoryConsumer::new("MorselLimitedAggregate")
                    .with_can_spill(sink_spill.is_some())
                    .register(context.memory_pool());
                Some(sink.new_combiner(Arc::clone(shared), res, sink_spill.clone())?)
            }
            _ => None,
        };
        let mut combined_count = CountState::default();
        let mut sorted_runs: Vec<SortedRun> = Vec::new();

        // Phase 2: execute probe/scan pipeline unless short-circuited by an
        // empty or null-aware build table.
        let skip_probe = skip_all || short_circuit_op.is_some();
        if !skip_probe {
            let any_spilled = finalized_tables
                .as_ref()
                .is_some_and(|ts| ts.iter().any(|t| t.has_spilled_partitions()));
            let probe_spill_env =
                any_spilled.then(|| ProbeSpillEnv::new(context, metrics));
            let make_join_ctx = || {
                finalized_tables.as_ref().map(|t| JoinContext {
                    tables: Arc::clone(t),
                    probe_reservation: MemoryConsumer::new("MorselHashJoinProbe")
                        .with_can_spill(any_spilled)
                        .register(context.memory_pool()),
                    probe_spill_env: probe_spill_env.clone(),
                })
            };
            let mut tasks = JoinSet::new();
            let mut union_runner: Option<UnionRunner> = None;
            let mut union_pool: Option<Arc<SharedUnionWorkPool>> = None;
            let make_worker_metrics = |id: usize| match (label_prefix, has_join) {
                (Some(prefix), true) => WorkerMetrics::for_pipeline(
                    measurement.cloned(),
                    id,
                    format!("{prefix}_probe"),
                ),
                (Some(prefix), false) => {
                    WorkerMetrics::for_pipeline(measurement.cloned(), id, prefix)
                }
                (None, true) => {
                    WorkerMetrics::for_pipeline(measurement.cloned(), id, "probe")
                }
                (None, false) => WorkerMetrics::new(measurement.cloned(), id),
            };
            #[cfg(feature = "parquet")]
            let shared_topn_threshold: Option<Arc<SharedTopNThreshold>> =
                match (&self.source, &self.sink) {
                    (Source::Parquet(pq), Sink::TopN { sink, .. })
                        if sink.heap_limit() > 0 =>
                    {
                        pq.dynamic_topn_filter().map(|binding| {
                            Arc::new(SharedTopNThreshold::new(
                                sink.heap_limit(),
                                binding.clone(),
                            ))
                        })
                    }
                    _ => None,
                };
            #[cfg(not(feature = "parquet"))]
            let shared_topn_threshold: Option<Arc<SharedTopNThreshold>> = None;

            let make_sink_memory = || -> Option<WorkerSinkMemory> {
                if let Some(shared) = &shared_sort_memory {
                    Some(WorkerSinkMemory::SharedSort(
                        Arc::clone(shared),
                        sort_spill.clone(),
                    ))
                } else if let Some(shared) = &shared_limited_distinct {
                    let res = MemoryConsumer::new("MorselLimitedDistinctWorker")
                        .with_can_spill(sink_spill.is_some())
                        .register(context.memory_pool());
                    Some(WorkerSinkMemory::LimitedDistinct(Arc::clone(shared), res))
                } else if let Some(shared) = &shared_frozen_groups {
                    let res = MemoryConsumer::new("MorselLimitedAggregate")
                        .with_can_spill(sink_spill.is_some())
                        .register(context.memory_pool());
                    Some(WorkerSinkMemory::LimitedAggregate(
                        Arc::clone(shared),
                        res,
                        sink_spill.clone(),
                    ))
                } else if matches!(self.sink, Sink::TopN { .. }) {
                    let res = MemoryConsumer::new("MorselTopN")
                        .with_can_spill(sink_spill.is_some())
                        .register(context.memory_pool());
                    Some(WorkerSinkMemory::TopN(
                        res,
                        sink_spill.clone(),
                        shared_topn_threshold.clone(),
                    ))
                } else if matches!(
                    self.sink,
                    Sink::Aggregate { .. }
                        | Sink::Window { .. }
                        | Sink::GroupCount { .. }
                ) {
                    let consumer_name = match self.sink {
                        Sink::GroupCount { .. } => "MorselGroupCount",
                        Sink::Window { .. } => "MorselWindow",
                        _ => "MorselAggregate",
                    };
                    let res = MemoryConsumer::new(consumer_name)
                        .with_can_spill(sink_spill.is_some())
                        .register(context.memory_pool());
                    Some(WorkerSinkMemory::SpillableReservation(
                        res,
                        sink_spill.clone(),
                    ))
                } else {
                    sink_reservation
                        .as_ref()
                        .map(|r| WorkerSinkMemory::Reservation(r.new_empty()))
                }
            };
            match &self.source {
                Source::Memory(source) => {
                    let next = Arc::new(AtomicUsize::new(0));
                    let morsels = source.batches.len().div_ceil(BATCHES_PER_MORSEL);
                    for id in 0..self.workers.get().min(morsels) {
                        let (pipeline, next, output) =
                            (Arc::clone(&self), Arc::clone(&next), output.clone());
                        let sink_memory = make_sink_memory();
                        let join_ctx = make_join_ctx();
                        let worker = make_worker_metrics(id);
                        tasks.spawn(async move {
                            let source = match &pipeline.source {
                                Source::Memory(source) => source,
                                Source::MetadataValues(_) => unreachable!(),
                                #[cfg(feature = "parquet")]
                                Source::Parquet(_) => unreachable!(),
                                Source::Stage(_) | Source::Union(_) => unreachable!(),
                            };
                            pipeline
                                .run_memory_worker(
                                    source,
                                    &next,
                                    output,
                                    sink_memory,
                                    join_ctx,
                                    worker,
                                )
                                .await
                        });
                    }
                }
                Source::MetadataValues(source) => {
                    for id in 1..self.workers.get() {
                        drop(make_worker_metrics(id));
                    }
                    let local = self
                        .run_metadata_values_worker(
                            source,
                            output.clone(),
                            make_sink_memory(),
                            make_join_ctx(),
                            make_worker_metrics(0),
                        )
                        .await?;
                    match local {
                        WorkerState::None | WorkerState::HashJoinBuild(_) => {}
                        WorkerState::Count(local) => combined_count.combine(local)?,
                        WorkerState::GroupCount(local) => {
                            if let Some(combined) = combined_group.as_mut()
                                && !combined.merge_from(*local, &cancel_tx).await?
                            {
                                return Ok(());
                            }
                        }
                        WorkerState::Aggregate(local) => {
                            if let Some(combined) = combined_agg.as_mut()
                                && !combined.merge_from(*local, &cancel_tx).await?
                            {
                                return Ok(());
                            }
                        }
                        WorkerState::Window(local) => {
                            if let Some(combined) = combined_window.as_mut()
                                && !combined.merge(*local, &cancel_tx)?
                            {
                                return Ok(());
                            }
                        }
                        WorkerState::LimitedAggregate(local) => {
                            if let Some(combined) = combined_limited_agg.as_mut()
                                && !combined.merge_worker(*local, &cancel_tx).await?
                            {
                                return Ok(());
                            }
                        }
                        WorkerState::SortedRuns(runs) => sorted_runs.extend(runs),
                    }
                }
                Source::Stage(stage_src) => {
                    let stage_data = Arc::clone(
                        probe_stage_input
                            .as_ref()
                            .expect("bound upstream stage artifact"),
                    );
                    let sequential = stage_src.ordered
                        && matches!(self.sink, Sink::Result | Sink::Limit { .. });
                    let next = Arc::new(AtomicUsize::new(0));
                    if !stage_data.spill_files.is_empty()
                        && let Some(spill_manager) = &stage_data.spill_manager
                    {
                        let worker_count = if sequential {
                            1
                        } else {
                            self.workers.get().min(stage_data.spill_files.len())
                        };
                        for id in 0..worker_count {
                            let (pipeline, stage_data, spill_manager, next, output) = (
                                Arc::clone(&self),
                                Arc::clone(&stage_data),
                                spill_manager.clone(),
                                Arc::clone(&next),
                                output.clone(),
                            );
                            let sink_memory = make_sink_memory();
                            let join_ctx = make_join_ctx();
                            let worker = make_worker_metrics(id);
                            tasks.spawn(async move {
                                pipeline
                                    .run_spilled_stage_worker(
                                        spill_manager,
                                        &stage_data.spill_files,
                                        &next,
                                        sequential,
                                        output,
                                        sink_memory,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    } else {
                        let worker_count = if sequential {
                            usize::from(!stage_data.batches.is_empty())
                        } else {
                            let morsels =
                                stage_data.batches.len().div_ceil(BATCHES_PER_MORSEL);
                            self.workers.get().min(morsels)
                        };
                        for id in 0..worker_count {
                            let (pipeline, stage_data, next, output) = (
                                Arc::clone(&self),
                                Arc::clone(&stage_data),
                                Arc::clone(&next),
                                output.clone(),
                            );
                            let sink_memory = make_sink_memory();
                            let join_ctx = make_join_ctx();
                            let worker = make_worker_metrics(id);
                            tasks.spawn(async move {
                                pipeline
                                    .run_stage_worker(
                                        &stage_data.batches,
                                        &next,
                                        sequential,
                                        output,
                                        sink_memory,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    }
                }
                #[cfg(feature = "parquet")]
                Source::Parquet(source) => {
                    let frozen_dyn_filter = shared_frozen_groups
                        .as_ref()
                        .and_then(|s| s.dynamic_filter_expr());
                    let ready = source.start(
                        context,
                        &mut tasks,
                        self.workers,
                        measurement,
                        &published_filters,
                        !self.has_join(),
                        shared_topn_threshold.clone(),
                        frozen_dyn_filter,
                        shared_limited_distinct.clone(),
                    )?;
                    if let Some(shared) = &shared_limited_distinct {
                        shared.attach_parquet_ready(ready.clone());
                    }
                    for id in 0..self.workers.get() {
                        let (pipeline, ready, output) =
                            (Arc::clone(&self), ready.clone(), output.clone());
                        let sink_memory = make_sink_memory();
                        let join_ctx = make_join_ctx();
                        let worker = make_worker_metrics(id);
                        tasks.spawn(async move {
                            pipeline
                                .run_parquet_worker(
                                    ready,
                                    output,
                                    sink_memory,
                                    join_ctx,
                                    worker,
                                )
                                .await
                        });
                    }
                }
                Source::Union(union_src) => {
                    let prepared_branches = union_branch_inputs
                        .take()
                        .expect("prepared union branch inputs");
                    let allow_direct_passthrough = matches!(self.sink, Sink::Result)
                        && self.operators.is_empty()
                        && !self.has_join();
                    let (pool, runner, pure_passthrough) = SharedUnionWorkPool::start(
                        union_src,
                        prepared_branches,
                        self.workers,
                        self.sink_capacity,
                        allow_direct_passthrough,
                        label_prefix,
                        context,
                        metrics,
                        measurement,
                        &output.tx,
                        &mut tasks,
                    )?;
                    union_runner = runner;
                    union_pool = Some(Arc::clone(&pool));
                    if !pure_passthrough
                        && (!pool.direct_branches.is_empty()
                            || pool.channel_queue.is_some())
                    {
                        for id in 0..self.workers.get() {
                            let (pipeline, pool, ctx, output) = (
                                Arc::clone(&self),
                                Arc::clone(&pool),
                                Arc::clone(context),
                                output.clone(),
                            );
                            let sink_memory = make_sink_memory();
                            let join_ctx = make_join_ctx();
                            let worker = make_worker_metrics(id);
                            tasks.spawn(async move {
                                pipeline
                                    .run_union_pool_worker(
                                        pool,
                                        ctx,
                                        output,
                                        sink_memory,
                                        join_ctx,
                                        worker,
                                    )
                                    .await
                            });
                        }
                    }
                }
            }
            loop {
                let result = tokio::select! {
                    biased;
                    _ = cancel_tx.closed() => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_group);
                        drop(combined_agg);
                        drop(combined_window);
                        drop(combined_limited_agg);
                        drop(sorted_runs);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(sink_reservation);
                        drop(shared_sort_memory);
                        drop(finalized_tables);
                        return Ok(());
                    }
                    _ = output.tx.closed() => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_group);
                        drop(combined_agg);
                        drop(combined_window);
                        drop(combined_limited_agg);
                        drop(sorted_runs);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(sink_reservation);
                        drop(shared_sort_memory);
                        drop(finalized_tables);
                        return Ok(());
                    }
                    branch_res = next_union_branch_result(&mut union_runner) => {
                        match branch_res {
                            Ok(Ok(())) => continue,
                            Ok(Err(err)) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Err(err);
                            }
                            Err(err) if err.is_panic() => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Err(err) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                abort_and_drain(&mut tasks).await;
                                cancel_union_runner(&mut union_runner).await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Err(exec_datafusion_err!(
                                    "Morsel union branch task failed: {err}"
                                ));
                            }
                        }
                    }
                    worker_res = tasks.join_next() => match worker_res {
                        Some(res) => res,
                        None => break,
                    },
                };
                let local = match result {
                    Ok(Ok(local)) => local,
                    Ok(Err(err)) => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_group);
                        drop(combined_agg);
                        drop(combined_window);
                        drop(combined_limited_agg);
                        drop(sorted_runs);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(sink_reservation);
                        drop(shared_sort_memory);
                        drop(finalized_tables);
                        return Err(err);
                    }
                    Err(err) if err.is_panic() => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_group);
                        drop(combined_agg);
                        drop(combined_window);
                        drop(combined_limited_agg);
                        drop(sorted_runs);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(sink_reservation);
                        drop(shared_sort_memory);
                        drop(finalized_tables);
                        std::panic::resume_unwind(err.into_panic())
                    }
                    Err(err) => {
                        if let Some(pool) = &union_pool {
                            pool.cancel_all();
                        }
                        drop(combined_group);
                        drop(combined_agg);
                        drop(combined_window);
                        drop(combined_limited_agg);
                        drop(sorted_runs);
                        abort_and_drain(&mut tasks).await;
                        cancel_union_runner(&mut union_runner).await;
                        drop(union_pool);
                        drop(sink_reservation);
                        drop(shared_sort_memory);
                        drop(finalized_tables);
                        return Err(exec_datafusion_err!("Morsel task failed: {err}"));
                    }
                };
                match local {
                    WorkerState::None | WorkerState::HashJoinBuild(_) => {}
                    WorkerState::Count(local) => {
                        if let Err(err) = combined_count.combine(local) {
                            if let Some(pool) = &union_pool {
                                pool.cancel_all();
                            }
                            drop(combined_group);
                            drop(combined_agg);
                            drop(combined_window);
                            drop(combined_limited_agg);
                            drop(sorted_runs);
                            abort_and_drain(&mut tasks).await;
                            cancel_union_runner(&mut union_runner).await;
                            drop(union_pool);
                            drop(sink_reservation);
                            drop(shared_sort_memory);
                            drop(finalized_tables);
                            return Err(err);
                        }
                    }
                    WorkerState::GroupCount(local) => {
                        if let Some(combined) = combined_group.as_mut() {
                            match combined.merge_from(*local, &cancel_tx).await {
                                Ok(true) => {}
                                Ok(false) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Ok(());
                                }
                                Err(err) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Err(err);
                                }
                            }
                        }
                    }
                    WorkerState::Aggregate(local) => {
                        if let Some(combined) = combined_agg.as_mut() {
                            match combined.merge_from(*local, &cancel_tx).await {
                                Ok(true) => {}
                                Ok(false) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Ok(());
                                }
                                Err(err) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Err(err);
                                }
                            }
                        }
                    }
                    WorkerState::Window(local) => {
                        if let Some(combined) = combined_window.as_mut() {
                            match combined.merge(*local, &cancel_tx) {
                                Ok(true) => {}
                                Ok(false) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Ok(());
                                }
                                Err(err) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Err(err);
                                }
                            }
                        }
                    }
                    WorkerState::LimitedAggregate(local) => {
                        if let Some(combined) = combined_limited_agg.as_mut() {
                            match combined.merge_worker(*local, &cancel_tx).await {
                                Ok(true) => {}
                                Ok(false) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Ok(());
                                }
                                Err(err) => {
                                    if let Some(pool) = &union_pool {
                                        pool.cancel_all();
                                    }
                                    drop(combined_group);
                                    drop(combined_agg);
                                    drop(combined_window);
                                    drop(combined_limited_agg);
                                    drop(sorted_runs);
                                    abort_and_drain(&mut tasks).await;
                                    cancel_union_runner(&mut union_runner).await;
                                    drop(union_pool);
                                    drop(sink_reservation);
                                    drop(shared_sort_memory);
                                    drop(finalized_tables);
                                    return Err(err);
                                }
                            }
                        }
                    }
                    WorkerState::SortedRuns(runs) => {
                        sorted_runs.extend(runs);
                        if cancel_tx.is_closed() || output.tx.is_closed() {
                            if let Some(pool) = &union_pool {
                                pool.cancel_all();
                            }
                            drop(sorted_runs);
                            abort_and_drain(&mut tasks).await;
                            cancel_union_runner(&mut union_runner).await;
                            drop(union_pool);
                            drop(sink_reservation);
                            drop(shared_sort_memory);
                            drop(finalized_tables);
                            return Ok(());
                        }
                    }
                }
            }
            if let Some(runner) = union_runner.as_mut() {
                let stopped_early = cancel_tx.is_closed()
                    || output.tx.is_closed()
                    || shared_limited_distinct
                        .as_ref()
                        .is_some_and(|s| s.is_stopped());
                if stopped_early {
                    if let Some(pool) = &union_pool {
                        pool.cancel_all();
                    }
                    runner.cancel_and_drain().await;
                } else {
                    loop {
                        let res = tokio::select! {
                            biased;
                            _ = cancel_tx.closed() => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                runner.cancel_and_drain().await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Ok(());
                            }
                            _ = output.tx.closed() => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                runner.cancel_and_drain().await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Ok(());
                            }
                            res = runner.branch_tasks.join_next() => match res {
                                Some(res) => res,
                                None => break,
                            },
                        };
                        match res {
                            Ok(Ok(())) => {}
                            Ok(Err(err)) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                runner.cancel_and_drain().await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Err(err);
                            }
                            Err(err) if err.is_panic() => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                runner.cancel_and_drain().await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                std::panic::resume_unwind(err.into_panic())
                            }
                            Err(err) => {
                                if let Some(pool) = &union_pool {
                                    pool.cancel_all();
                                }
                                drop(combined_group);
                                drop(combined_agg);
                                drop(combined_window);
                                drop(combined_limited_agg);
                                drop(sorted_runs);
                                runner.cancel_and_drain().await;
                                drop(union_pool);
                                drop(sink_reservation);
                                drop(shared_sort_memory);
                                drop(finalized_tables);
                                return Err(exec_datafusion_err!(
                                    "Morsel union branch task failed: {err}"
                                ));
                            }
                        }
                    }
                    runner.finish_forwarder().await;
                }
            }
            drop(union_pool);
        }
        drop(probe_stage_input);

        // Phase 3: run dependent build-side emission child pipelines (RIGHT/FULL
        // OUTER unmatched build rows, RIGHT/LEFT SEMI matched build rows, ANTI
        // unmatched build rows) strictly after all probe workers complete.
        if let Some(tables) = &finalized_tables
            && !shared_limited_distinct
                .as_ref()
                .is_some_and(|s| s.is_stopped())
        {
            let mut targets = BuildEmissionTargets {
                combined_count: Some(&mut combined_count),
                combined_group: Some(&mut combined_group),
                combined_agg: Some(&mut combined_agg),
                combined_window: Some(&mut combined_window),
                combined_limited_agg: Some(&mut combined_limited_agg),
                shared_limited_distinct: shared_limited_distinct.as_ref(),
                shared_frozen_groups: shared_frozen_groups.as_ref(),
                sorted_runs: Some(&mut sorted_runs),
                combined_build: None,
                sink_reservation: sink_reservation.as_ref(),
                sink_spill: sink_spill.as_ref(),
                build_spill: None,
                null_key_spill: None,
                shared_sort_memory: shared_sort_memory.as_ref(),
                sort_spill: sort_spill.as_ref(),
            };
            match Box::pin(self.run_build_emission_pipelines(
                tables,
                short_circuit_op,
                label_prefix,
                &output,
                context,
                metrics,
                measurement,
                &mut targets,
            ))
            .await
            {
                Ok(true) => {}
                Ok(false) => {
                    drop(combined_group);
                    drop(combined_agg);
                    drop(combined_window);
                    drop(sorted_runs);
                    drop(sink_reservation);
                    drop(shared_sort_memory);
                    drop(finalized_tables);
                    return Ok(());
                }
                Err(err) => {
                    drop(combined_group);
                    drop(combined_agg);
                    drop(combined_window);
                    drop(sorted_runs);
                    drop(sink_reservation);
                    drop(shared_sort_memory);
                    drop(finalized_tables);
                    return Err(err);
                }
            }
        }
        drop(sink_reservation);
        drop(shared_sort_memory);
        drop_finalized_tables_parallel(finalized_tables, self.workers.get()).await;

        // A worker's EOF is not necessarily a clean pipeline EOF. Publish its
        // buffered tail only after all workers and any scan producers succeed.
        let tails = std::mem::take(&mut *output.tails.lock());
        let tx = output.tx;
        for (batches, mut worker) in tails {
            for batch in batches {
                if cancel_tx.is_closed() || !worker.send(&tx, batch).await {
                    return Ok(());
                }
            }
        }
        if cancel_tx.is_closed() {
            return Ok(());
        }
        match &self.sink {
            Sink::Result | Sink::Limit { .. } | Sink::HashJoinBuild(_) => {}
            Sink::Count {
                sink,
                result_operators,
                post_sort,
            } => {
                if !tx.is_closed() && !cancel_tx.is_closed() {
                    #[cfg(test)]
                    if let Some(gate) = &sink.finalize_gate {
                        gate.wait().await;
                    }
                    if !tx.is_closed() && !cancel_tx.is_closed() {
                        let finalized = sink.finalize(combined_count)?;
                        MetricBuilder::new(metrics)
                            .counter("count_finalizations", 0)
                            .add(1);
                        if post_sort.is_some() {
                            self.run_post_sort_stage(
                                FinalizedAggOutput::Count(finalized),
                                output.batch_size,
                                context,
                                metrics,
                                tx,
                                measurement,
                            )
                            .await?;
                        } else {
                            Self::run_count_result(
                                finalized,
                                result_operators,
                                tx,
                                measurement.map(Arc::as_ref),
                            )
                            .await?;
                        }
                    }
                }
            }
            Sink::GroupCount {
                sink, post_sort, ..
            } => {
                if !tx.is_closed() && !cancel_tx.is_closed() {
                    #[cfg(test)]
                    if let Some(gate) = &sink.finalize_gate {
                        gate.wait().await;
                    }
                    if !tx.is_closed()
                        && !cancel_tx.is_closed()
                        && let Some(combined) = combined_group.take()
                    {
                        let finalized = sink.finalize(combined);
                        MetricBuilder::new(metrics)
                            .counter("group_count_finalizations", 0)
                            .add(1);
                        if post_sort.is_some() {
                            self.run_post_sort_stage(
                                FinalizedAggOutput::GroupCount(Box::new(finalized)),
                                output.batch_size,
                                context,
                                metrics,
                                tx,
                                measurement,
                            )
                            .await?;
                        } else {
                            finalized
                                .emit(
                                    ResultOpsRef::Pipeline(Arc::clone(&self)),
                                    self.workers.get(),
                                    output.batch_size,
                                    context.memory_pool(),
                                    tx,
                                    measurement.cloned(),
                                )
                                .await?;
                        }
                    }
                }
            }
            Sink::Aggregate {
                sink, post_sort, ..
            } => {
                if !tx.is_closed() && !cancel_tx.is_closed() {
                    #[cfg(test)]
                    if let Some(gate) = &sink.finalize_gate {
                        gate.wait().await;
                    }
                    if !tx.is_closed()
                        && !cancel_tx.is_closed()
                        && let Some(combined) = combined_agg.take()
                    {
                        let finalized = sink.finalize(combined);
                        MetricBuilder::new(metrics)
                            .counter("aggregate_finalizations", 0)
                            .add(1);
                        if post_sort.is_some() {
                            self.run_post_sort_stage(
                                FinalizedAggOutput::Aggregate(Box::new(finalized)),
                                output.batch_size,
                                context,
                                metrics,
                                tx,
                                measurement,
                            )
                            .await?;
                        } else {
                            finalized
                                .emit(
                                    ResultOpsRef::Pipeline(Arc::clone(&self)),
                                    self.workers.get(),
                                    output.batch_size,
                                    context.memory_pool(),
                                    tx,
                                    measurement.cloned(),
                                )
                                .await?;
                        }
                    }
                }
            }
            Sink::Window {
                sink, post_sort, ..
            } => {
                if !tx.is_closed() && !cancel_tx.is_closed() {
                    #[cfg(test)]
                    if let Some(gate) = &sink.finalize_gate {
                        gate.wait().await;
                    }
                    if !tx.is_closed()
                        && !cancel_tx.is_closed()
                        && let Some(combined) = combined_window.take()
                    {
                        let finalized = sink.finalize(combined);
                        MetricBuilder::new(metrics)
                            .counter("window_finalizations", 0)
                            .add(1);
                        if post_sort.is_some() {
                            self.run_post_sort_stage(
                                FinalizedAggOutput::Window(Box::new(finalized)),
                                output.batch_size,
                                context,
                                metrics,
                                tx,
                                measurement,
                            )
                            .await?;
                        } else {
                            finalized
                                .emit(
                                    ResultOpsRef::Pipeline(Arc::clone(&self)),
                                    self.workers.get(),
                                    output.batch_size,
                                    context.memory_pool(),
                                    tx,
                                    measurement.cloned(),
                                )
                                .await?;
                        }
                    }
                }
            }
            Sink::LimitedDistinct {
                sink,
                result_operators,
            } => {
                if !tx.is_closed()
                    && !cancel_tx.is_closed()
                    && let Some(shared) = shared_limited_distinct.as_ref()
                {
                    MetricBuilder::new(metrics)
                        .counter("limited_distinct_finalizations", 0)
                        .add(1);
                    sink.finalize_and_emit(
                        shared,
                        result_operators,
                        self.workers.get(),
                        output.batch_size,
                        context.memory_pool(),
                        tx,
                        measurement.cloned(),
                    )
                    .await?;
                }
            }
            Sink::LimitedAggregate { .. } => {
                if !tx.is_closed()
                    && !cancel_tx.is_closed()
                    && let Some(combiner) = combined_limited_agg.take()
                {
                    MetricBuilder::new(metrics)
                        .counter("limited_aggregate_finalizations", 0)
                        .add(1);
                    let was_frozen = combiner
                        .finalize_and_emit(
                            ResultOpsRef::Pipeline(Arc::clone(&self)),
                            self.workers.get(),
                            output.batch_size,
                            context.memory_pool(),
                            tx,
                            measurement.cloned(),
                        )
                        .await?;
                    if was_frozen {
                        MetricBuilder::new(metrics)
                            .counter("limited_aggregate_frozen_finalizations", 0)
                            .add(1);
                    }
                }
            }
            Sink::TopN {
                sink,
                result_operators,
            } => {
                Self::finalize_direct_topn(
                    sink,
                    result_operators,
                    sorted_runs,
                    SortFinalizeCtx {
                        batch_size: output.batch_size,
                        context,
                        metrics,
                        spill: sink_spill,
                        measurement: measurement.map(Arc::as_ref),
                    },
                    tx,
                )
                .await?;
            }
            Sink::Sort {
                sink,
                result_operators,
            } => {
                Self::finalize_direct_sort(
                    sink,
                    result_operators,
                    sorted_runs,
                    SortFinalizeCtx {
                        batch_size: output.batch_size,
                        context,
                        metrics,
                        spill: sort_spill,
                        measurement: measurement.map(Arc::as_ref),
                    },
                    tx,
                )
                .await?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn start(
        self: Arc<Self>,
        context: Arc<TaskContext>,
        metrics: ExecutionPlanMetricsSet,
        measurement: Option<Arc<RunMetrics>>,
    ) -> PipelineRun {
        self.start_dag(
            Arc::new(Vec::new()),
            Vec::new(),
            None,
            None,
            context,
            metrics,
            measurement,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn start_dag(
        self: Arc<Self>,
        stages: Arc<Vec<StageSpec>>,
        consumer_counts: Vec<usize>,
        stage_seed_buffers: Option<Arc<HashSet<usize>>>,
        scalar_subqueries: Option<Arc<ScalarSubqueryState>>,
        context: Arc<TaskContext>,
        metrics: ExecutionPlanMetricsSet,
        measurement: Option<Arc<RunMetrics>>,
    ) -> PipelineRun {
        let (tx, rx) = mpsc::channel(self.sink_capacity);
        if let Some(run) = &measurement {
            run.set_root_output(&tx);
        }
        let worker_measurement = measurement.clone();
        let supervisor = SpawnedTask::spawn(async move {
            let measurement = worker_measurement;
            let _sq_guard = scalar_subqueries
                .as_ref()
                .map(ScalarSubqueryState::acquire_run);
            let mut dag = DagRuntime::new(
                stages,
                consumer_counts,
                stage_seed_buffers,
                context.memory_pool(),
            );

            if let Some(sq_state) = &scalar_subqueries {
                let cont = sq_state
                    .populate(&mut dag, &context, &metrics, measurement.as_ref(), &tx)
                    .await?;
                if !cont {
                    return Ok(());
                }
            }

            let mut published_filters = HashMap::new();
            let Some(prepared) = self
                .prepare_execution(
                    None,
                    &mut dag,
                    &mut published_filters,
                    &context,
                    &metrics,
                    measurement.as_ref(),
                    &tx,
                )
                .await?
            else {
                return Ok(());
            };
            drop(dag);

            let cancel_tx = tx.clone();
            self.run_prepared_to_tx(
                None,
                prepared,
                &context,
                &metrics,
                measurement.as_ref(),
                tx,
                cancel_tx,
            )
            .await
        });
        PipelineRun {
            rx,
            supervisor: Some(supervisor),
            measurement,
        }
    }
}

pub(super) struct PreparedPipeline {
    finalized_tables: Option<Arc<Vec<Arc<FinalizedHashTable>>>>,
    short_circuit_op: Option<usize>,
    skip_all: bool,
    probe_stage_input: Option<Arc<MaterializedStage>>,
    union_branch_inputs: Option<Vec<PreparedPipeline>>,
    published_filters: HashMap<usize, Arc<DynamicJoinFilterData>>,
}

struct SortFinalizeCtx<'a> {
    batch_size: usize,
    context: &'a Arc<TaskContext>,
    metrics: &'a ExecutionPlanMetricsSet,
    spill: Option<SpillContext>,
    measurement: Option<&'a RunMetrics>,
}

enum FinalizedAggOutput {
    Count(FinalizedCount),
    GroupCount(Box<FinalizedGroupCounts>),
    Aggregate(Box<FinalizedAggregate>),
    Window(Box<FinalizedWindow>),
}

struct PipelineRun {
    rx: mpsc::Receiver<RecordBatch>,
    supervisor: Option<SpawnedTask<Result<()>>>,
    measurement: Option<Arc<RunMetrics>>,
}

impl PipelineRun {
    async fn next(&mut self) -> Result<Option<RecordBatch>> {
        let output = self.measurement.as_ref().map(|run| &run.output);
        if let Some(task) = &mut self.supervisor {
            tokio::select! {
                biased;
                status = task.join_unwind_mut() => {
                    status.map_err(|err| exec_datafusion_err!("Morsel supervisor failed: {err}"))??;
                    self.supervisor = None;
                }
                Some(batch) = metrics::recv(output, &mut self.rx) => return Ok(Some(batch)),
            }
        }
        Ok(metrics::recv(output, &mut self.rx).await)
    }
}

#[derive(Debug)]
struct MorselExec {
    stages: Arc<Vec<StageSpec>>,
    consumer_counts: Vec<usize>,
    stage_seed_buffers: Option<Arc<HashSet<usize>>>,
    scalar_subqueries: Option<Arc<ScalarSubqueryState>>,
    pipeline: Arc<Pipeline>,
    properties: Arc<PlanProperties>,
    metrics: ExecutionPlanMetricsSet,
}

impl MorselExec {
    #[cfg(test)]
    fn new(pipeline: Pipeline, schema: SchemaRef) -> Self {
        Self::try_new(pipeline, schema).expect("valid test MorselExec")
    }

    #[cfg_attr(not(test), expect(dead_code))]
    fn try_new(pipeline: Pipeline, schema: SchemaRef) -> Result<Self> {
        Self::try_new_dag(Vec::new(), None, pipeline, schema, None)
    }

    fn try_new_dag(
        stages: Vec<StageSpec>,
        scalar_subqueries: Option<Arc<ScalarSubqueryState>>,
        pipeline: Pipeline,
        schema: SchemaRef,
        root_ordering: Option<LexOrdering>,
    ) -> Result<Self> {
        let consumer_counts =
            validate_dag(&stages, scalar_subqueries.as_deref(), &pipeline)?;
        let stage_seed_buffers = collect_stage_seed_buffers(&stages);
        let has_blocking_prefix = !stages.is_empty() || scalar_subqueries.is_some();
        let emission = if has_blocking_prefix {
            EmissionType::Final
        } else {
            match pipeline.sink {
                Sink::Result | Sink::Limit { .. } => EmissionType::Incremental,
                Sink::Count { .. }
                | Sink::GroupCount { .. }
                | Sink::Aggregate { .. }
                | Sink::Window { .. }
                | Sink::LimitedDistinct { .. }
                | Sink::LimitedAggregate { .. }
                | Sink::TopN { .. }
                | Sink::Sort { .. }
                | Sink::HashJoinBuild(_) => EmissionType::Final,
            }
        };
        let eq_properties = if let Some((sort_schema, ordering, result_ops)) =
            pipeline.sink.root_sort_ordering()
        {
            let mut eq = EquivalenceProperties::new(Arc::clone(sort_schema));
            eq.add_ordering(ordering.clone());
            for op in result_ops {
                if let Operator::Projection(projector) = op {
                    let mapping =
                        projector.projection().projection_mapping(eq.schema())?;
                    eq = eq.project(&mapping, Arc::clone(projector.output_schema()));
                }
            }
            eq
        } else if let Some(ordering) = root_ordering {
            let mut eq = EquivalenceProperties::new(schema);
            eq.add_ordering(ordering);
            eq
        } else {
            EquivalenceProperties::new(schema)
        };
        let metrics = match &pipeline.source {
            Source::Memory(_)
            | Source::MetadataValues(_)
            | Source::Stage(_)
            | Source::Union(_) => ExecutionPlanMetricsSet::new(),
            #[cfg(feature = "parquet")]
            Source::Parquet(source) => source.metrics.clone(),
        };
        Ok(Self {
            stages: Arc::new(stages),
            consumer_counts,
            stage_seed_buffers,
            scalar_subqueries,
            metrics,
            pipeline: Arc::new(pipeline),
            properties: Arc::new(
                PlanProperties::new(
                    eq_properties,
                    Partitioning::UnknownPartitioning(1),
                    emission,
                    Boundedness::Bounded,
                )
                .with_scheduling_type(SchedulingType::Cooperative),
            ),
        })
    }

    fn is_inline_memory_stream(&self) -> bool {
        self.stages.is_empty()
            && self.scalar_subqueries.is_none()
            && self.pipeline.is_inline_memory_stream()
    }
}

fn display_source(
    source: &Source,
    stages: &[StageSpec],
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    match source {
        Source::Memory(source) => write!(
            f,
            "MemTable[{}, projection={:?}]",
            source.table, source.projection
        ),
        Source::MetadataValues(source) => {
            write!(f, "MetadataValues[{}]", source.table)
        }
        #[cfg(feature = "parquet")]
        Source::Parquet(source) => match source.pushed_predicate() {
            Some(predicate) => {
                write!(f, "NativeParquet[{}, predicate={predicate}]", source.table)
            }
            None => write!(f, "NativeParquet[{}]", source.table),
        },
        Source::Stage(source) => {
            let label = stages.get(source.stage_id.0).map(|s| s.label.as_str());
            match (label, source.ordered) {
                (Some(lbl), true) => write!(f, "StageSource[{lbl}, ordered]"),
                (Some(lbl), false) => write!(f, "StageSource[{lbl}]"),
                (None, true) => {
                    write!(f, "StageSource[stage_{}, ordered]", source.stage_id.0)
                }
                (None, false) => write!(f, "StageSource[stage_{}]", source.stage_id.0),
            }
        }
        Source::Union(source) => {
            write!(f, "Union[")?;
            for (idx, branch) in source.branches.iter().enumerate() {
                if idx > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "branch_{idx}: (")?;
                display_pipeline_body(branch, stages, f)?;
                write!(f, ")")?;
            }
            write!(f, "]")
        }
    }
}

fn display_pipeline_body(
    pipeline: &Pipeline,
    stages: &[StageSpec],
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    display_build_pipelines(&pipeline.operators, stages, f)?;
    display_source(&pipeline.source, stages, f)?;
    display_operators(&pipeline.operators, f)?;
    match &pipeline.sink {
        Sink::Result => {}
        Sink::Count {
            result_operators,
            post_sort,
            ..
        } => {
            write!(f, " -> CountSink; FinalizedCountSource")?;
            display_operators(result_operators, f)?;
            if let Some(ps) = post_sort {
                ps.display_summary(f)?;
            }
        }
        Sink::GroupCount {
            sink,
            result_operators,
            post_sort,
        } => {
            write!(
                f,
                " -> GroupCountSink[key={}@{}]; FinalizedGroupCountSource",
                sink.key_name, sink.key_index
            )?;
            display_operators(result_operators, f)?;
            if let Some(ps) = post_sort {
                ps.display_summary(f)?;
            }
        }
        Sink::Aggregate {
            sink,
            result_operators,
            post_sort,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedAggregateSource")?;
            display_operators(result_operators, f)?;
            if let Some(ps) = post_sort {
                ps.display_summary(f)?;
            }
        }
        Sink::Window {
            sink,
            result_operators,
            post_sort,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedWindowSource")?;
            display_operators(result_operators, f)?;
            if let Some(ps) = post_sort {
                ps.display_summary(f)?;
            }
        }
        Sink::LimitedDistinct {
            sink,
            result_operators,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedLimitedDistinctSource")?;
            display_operators(result_operators, f)?;
        }
        Sink::LimitedAggregate {
            sink,
            result_operators,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedLimitedAggregateSource")?;
            display_operators(result_operators, f)?;
        }
        Sink::TopN {
            sink,
            result_operators,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedTopNSource")?;
            display_operators(result_operators, f)?;
        }
        Sink::Sort {
            sink,
            result_operators,
        } => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
            write!(f, "; FinalizedSortSource")?;
            display_operators(result_operators, f)?;
        }
        Sink::Limit {
            skip,
            fetch,
            result_operators,
        } => {
            write!(f, " -> LimitSink[skip={skip}, fetch={fetch:?}]")?;
            display_operators(result_operators, f)?;
        }
        Sink::HashJoinBuild(sink) => {
            write!(f, " -> ")?;
            sink.display_summary(f)?;
        }
    }
    Ok(())
}

fn display_build_pipelines(
    operators: &[Operator],
    stages: &[StageSpec],
    f: &mut fmt::Formatter<'_>,
) -> fmt::Result {
    for operator in operators {
        if let Operator::HashProbe(probe) = operator {
            let bp = &probe.build_pipeline;
            display_build_pipelines(&bp.operators, stages, f)?;
            write!(f, "[Build: ")?;
            display_source(&bp.source, stages, f)?;
            display_operators(&bp.operators, f)?;
            if let Sink::HashJoinBuild(sink) = &bp.sink {
                write!(f, " -> ")?;
                sink.display_summary(f)?;
            }
            write!(f, "]; ")?;
        }
    }
    Ok(())
}

impl DisplayAs for MorselExec {
    fn fmt_as(&self, _t: DisplayFormatType, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let pipeline = &self.pipeline;
        write!(f, "MorselExec: workers={}, ", pipeline.workers)?;
        for stage in self.stages.iter() {
            let consumers = self.consumer_counts.get(stage.id.0).copied().unwrap_or(0);
            if consumers > 1 {
                write!(
                    f,
                    "[Stage {} (shared, consumers={consumers}): ",
                    stage.label
                )?;
            } else {
                write!(f, "[Stage {}: ", stage.label)?;
            }
            display_pipeline_body(&stage.pipeline, &self.stages, f)?;
            write!(f, "]; ")?;
        }
        display_pipeline_body(pipeline, &self.stages, f)?;
        if self.is_inline_memory_stream() {
            write!(f, " -> ResultSink[inline]")
        } else {
            write!(f, " -> ResultSink[capacity={}]", pipeline.sink_capacity)
        }
    }
}

fn display_operators(operators: &[Operator], f: &mut fmt::Formatter<'_>) -> fmt::Result {
    for operator in operators {
        match operator {
            Operator::Filter {
                predicate,
                projection,
            } => {
                write!(f, " -> Filter[{predicate}")?;
                if let Some(columns) = projection {
                    write!(f, ", projection={columns:?}")?;
                }
                write!(f, "]")?;
            }
            Operator::Projection(projector) => {
                write!(f, " -> {}", projector.projection())?
            }
            Operator::HashProbe(probe) => {
                write!(f, " -> ")?;
                probe.display_summary(f)?;
            }
        }
    }
    Ok(())
}

impl ExecutionPlan for MorselExec {
    fn name(&self) -> &'static str {
        "MorselExec"
    }

    fn properties(&self) -> &Arc<PlanProperties> {
        &self.properties
    }

    fn metrics(&self) -> Option<MetricsSet> {
        #[cfg(feature = "parquet")]
        {
            let mut combined = self.metrics.clone_inner();
            let mut build_sets = Vec::new();
            for stage in self.stages.iter() {
                if let Source::Parquet(source) = &stage.pipeline.source {
                    build_sets.push(&source.metrics);
                }
                stage
                    .pipeline
                    .collect_build_parquet_metrics(&mut build_sets);
            }
            self.pipeline.collect_build_parquet_metrics(&mut build_sets);
            for set in build_sets {
                for metric in set.clone_inner().iter() {
                    combined.push(Arc::clone(metric));
                }
            }
            Some(combined)
        }
        #[cfg(not(feature = "parquet"))]
        {
            Some(self.metrics.clone_inner())
        }
    }

    fn children(&self) -> Vec<&Arc<dyn ExecutionPlan>> {
        vec![]
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        for stage in self.stages.iter() {
            if stage.pipeline.apply_expressions(f)? == TreeNodeRecursion::Stop {
                return Ok(TreeNodeRecursion::Stop);
            }
        }
        self.pipeline.apply_expressions(f)
    }

    fn reset_state(self: Arc<Self>) -> Result<Arc<dyn ExecutionPlan>> {
        if let Some(sq) = &self.scalar_subqueries {
            sq.results.clear();
        }
        Ok(self)
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        self.replace_children(
            children,
            ReplaceChildrenOptions::new(ChildrenPropertiesMode::Recompute),
        )
    }

    fn replace_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn ExecutionPlan>>,
        _options: ReplaceChildrenOptions,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        if !children.is_empty() {
            return internal_err!("MorselExec is a leaf and cannot accept children");
        }
        Ok(self)
    }

    fn execute(
        &self,
        partition: usize,
        context: Arc<TaskContext>,
    ) -> Result<SendableRecordBatchStream> {
        if partition != 0 {
            return internal_err!(
                "MorselExec has only partition 0, requested {partition}"
            );
        }
        let pipeline = Arc::clone(&self.pipeline);
        let collector = context.session_config().get_extension::<MorselMetrics>();
        if self.is_inline_memory_stream() {
            let stream = stream::once(async move {
                pipeline.inline_memory_stream(
                    context.session_config().batch_size(),
                    WorkerMetrics::new(collector.map(RunMetrics::start), 0),
                )
            })
            .flatten();
            return Ok(Box::pin(RecordBatchStreamAdapter::new(
                self.schema(),
                stream,
            )));
        }
        let stages = Arc::clone(&self.stages);
        let consumer_counts = self.consumer_counts.clone();
        let stage_seed_buffers = self.stage_seed_buffers.clone();
        let scalar_subqueries = self.scalar_subqueries.clone();
        let metrics = self.metrics.clone();
        let stream = stream::once(async move {
            let measurement = collector.map(RunMetrics::start);
            stream::try_unfold(
                pipeline.start_dag(
                    stages,
                    consumer_counts,
                    stage_seed_buffers,
                    scalar_subqueries,
                    context,
                    metrics,
                    measurement,
                ),
                |mut run| async move { Ok(run.next().await?.map(|batch| (batch, run))) },
            )
        })
        .flatten();
        Ok(Box::pin(RecordBatchStreamAdapter::new(
            self.schema(),
            stream,
        )))
    }
}

#[cfg(test)]
mod parquet_count_tests {
    use super::*;

    #[cfg(all(feature = "parquet", feature = "sql"))]
    use ::parquet::arrow::ArrowWriter;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use ::parquet::file::properties::WriterProperties;
    use arrow::array::RecordBatchOptions;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use arrow::array::{Int32Array, StringArray, StructArray};
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use arrow::datatypes::{Field, FieldRef, Fields};
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use datafusion_common::{ScalarValue, exec_err};
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use datafusion_expr::ColumnarValue;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use datafusion_physical_expr::expressions::Literal;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use std::fs::File;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use std::time::Duration;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use tempfile::TempDir;
    #[cfg(all(feature = "parquet", feature = "sql"))]
    use tokio::time::timeout;

    #[test]
    fn zero_column_filter_batch_rejects_oversized_mask() -> Result<()> {
        let batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(2)),
        )?;
        let oversized = BooleanArray::from(vec![true, true, true]);
        let err = filter_batch(&batch, &oversized, None).unwrap_err();
        assert!(
            err.to_string().contains(
                "Filter predicate of length 3 is larger than target array of length 2"
            ),
            "{err}"
        );
        Ok(())
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    #[derive(Debug, PartialEq, Eq, Hash)]
    enum TestPhysicalExpr {
        OversizedMask,
        NonBooleanMask,
        Error,
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    impl fmt::Display for TestPhysicalExpr {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "TestPhysicalExpr({self:?})")
        }
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    impl PhysicalExpr for TestPhysicalExpr {
        fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            fmt::Display::fmt(self, f)
        }

        fn return_field(&self, _schema: &Schema) -> Result<FieldRef> {
            Ok(Arc::new(Field::new("mask", DataType::Boolean, false)))
        }

        fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
            match self {
                Self::OversizedMask => Ok(ColumnarValue::Array(Arc::new(
                    BooleanArray::from(vec![true; batch.num_rows() + 1]),
                ))),
                Self::NonBooleanMask => {
                    Ok(ColumnarValue::Array(Arc::new(Int32Array::from(vec![
                        1;
                        batch
                            .num_rows(
                            )
                    ]))))
                }
                Self::Error => exec_err!("injected parquet worker error"),
            }
        }

        fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
            vec![]
        }

        fn with_new_children(
            self: Arc<Self>,
            children: Vec<Arc<dyn PhysicalExpr>>,
        ) -> Result<Arc<dyn PhysicalExpr>> {
            assert!(children.is_empty());
            Ok(self)
        }
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    fn parquet_struct_fixture() -> Result<TempDir> {
        let dir = TempDir::new()?;
        let person_fields = Fields::from(vec![Field::new("name", DataType::Utf8, true)]);
        let names = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            None,
            Some("d"),
            Some("e"),
            Some("f"),
            Some("g"),
            Some("h"),
        ]));
        let person = StructArray::try_new(
            person_fields,
            vec![names],
            Some(vec![true, false, true, true, true, false, true, true].into()),
        )?;
        let batch = RecordBatch::try_from_iter([
            ("id", Arc::new(Int32Array::from_iter_values(0..8)) as _),
            (
                "gate",
                Arc::new(Int32Array::from(vec![
                    Some(12),
                    Some(15),
                    None,
                    Some(20),
                    Some(3),
                    Some(18),
                    Some(25),
                    Some(2),
                ])) as _,
            ),
            ("person", Arc::new(person) as _),
        ])?;
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(4))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join("0.parquet"))?,
            batch.schema(),
            Some(properties),
        )?;
        writer.write(&batch)?;
        writer.close()?;
        Ok(dir)
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    async fn parquet_context(
        dir: &TempDir,
        pushdown: bool,
    ) -> Result<crate::prelude::SessionContext> {
        let mut config = crate::prelude::SessionConfig::new().with_target_partitions(4);
        config.options_mut().execution.parquet.pushdown_filters = pushdown;
        config.options_mut().execution.collect_statistics = false;
        let ctx = crate::prelude::SessionContext::new_with_config(config);
        ctx.register_parquet(
            "t",
            dir.path().to_str().unwrap(),
            crate::prelude::ParquetReadOptions::default(),
        )
        .await?;
        Ok(ctx)
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    async fn lower_parquet(
        ctx: &crate::prelude::SessionContext,
        workers: usize,
        sql: &str,
    ) -> Result<MorselExec> {
        let logical = ctx.sql(sql).await?.into_optimized_plan()?;
        let planner = MorselQueryPlanner::new(NonZeroUsize::new(workers).unwrap());
        let Lowering::Native(exec) = planner.try_lower(&logical, &ctx.state()).await?
        else {
            panic!("expected native morsel plan for {sql}: {logical:?}");
        };
        Ok(exec)
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    #[tokio::test]
    async fn parquet_count_strategy_and_filter_pruning_selection() -> Result<()> {
        let dir = parquet_struct_fixture()?;

        // pushdown_filters=false -> DirectMask for COUNT(*), filter pruning for Filter -> Projection.
        let ctx_no_pd = parquet_context(&dir, false).await?;
        let mut plan =
            lower_parquet(&ctx_no_pd, 4, "SELECT COUNT(*) FROM t WHERE gate > 10")
                .await?;
        assert!(matches!(
            plan.pipeline.count_strategy(),
            CountStrategy::DirectMask(_)
        ));
        // Inserting a second Filter forces fallback to General.
        let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
        pipeline.operators.insert(
            1,
            Operator::Filter {
                predicate: Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
                projection: None,
            },
        );
        assert!(matches!(pipeline.count_strategy(), CountStrategy::General));

        let scan_plan =
            lower_parquet(&ctx_no_pd, 4, "SELECT id FROM t WHERE gate > 10").await?;
        assert!(
            matches!(
                scan_plan.pipeline.operators.as_slice(),
                [
                    Operator::Filter {
                        projection: Some(cols),
                        ..
                    },
                    Operator::Projection(_)
                ] if cols.as_slice() == [0]
            ),
            "expected filter-only column pruning on multi-worker Parquet scan: {:?}",
            scan_plan.pipeline.operators
        );

        // pushdown_filters=true:
        let ctx_pd = parquet_context(&dir, true).await?;

        // 1. Fully pushed COUNT(*) -> DirectRows with zero-column Parquet output.
        let pushed_count =
            lower_parquet(&ctx_pd, 4, "SELECT COUNT(*) FROM t WHERE gate > 10").await?;
        assert!(matches!(
            pushed_count.pipeline.count_strategy(),
            CountStrategy::DirectRows
        ));
        assert!(pushed_count.pipeline.source.schema().fields().is_empty());

        // 2. Residual struct filter COUNT(*) -> DirectMask on narrowed [person] schema.
        let residual_count = lower_parquet(
            &ctx_pd,
            4,
            "SELECT COUNT(*) FROM t WHERE gate > 10 AND person IS NOT NULL",
        )
        .await?;
        assert!(matches!(
            residual_count.pipeline.count_strategy(),
            CountStrategy::DirectMask(_)
        ));
        assert_eq!(residual_count.pipeline.source.schema().fields().len(), 1);

        // 3. Columnless residual volatile filter COUNT(*) -> DirectMask on zero-column output.
        let zero_col_residual = lower_parquet(
            &ctx_pd,
            4,
            "SELECT COUNT(*) FROM t WHERE gate > 10 AND random() >= 0.0",
        )
        .await?;
        assert!(matches!(
            zero_col_residual.pipeline.count_strategy(),
            CountStrategy::DirectMask(_)
        ));
        assert!(
            zero_col_residual
                .pipeline
                .source
                .schema()
                .fields()
                .is_empty()
        );

        // 4. Residual Filter -> Projection prunes filter-only struct column before coalescing.
        let residual_scan = lower_parquet(
            &ctx_pd,
            4,
            "SELECT id FROM t WHERE gate > 10 AND person IS NOT NULL",
        )
        .await?;
        assert!(
            matches!(
                residual_scan.pipeline.operators.as_slice(),
                [
                    Operator::Filter {
                        projection: Some(cols),
                        ..
                    },
                    Operator::Projection(_)
                ] if cols.as_slice() == [0]
            ),
            "expected residual filter column pruning: {:?}",
            residual_scan.pipeline.operators
        );
        Ok(())
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    #[tokio::test]
    async fn parquet_count_rejects_oversized_and_non_boolean_masks() -> Result<()> {
        let dir = parquet_struct_fixture()?;
        let deadline = Duration::from_secs(10);

        // Test both columned (pushdown=false) and zero-column (pushdown=true + columnless residual)
        // Parquet COUNT(*) pipelines.
        for (pushdown, sql) in [
            (false, "SELECT COUNT(*) FROM t WHERE gate > 10"),
            (
                true,
                "SELECT COUNT(*) FROM t WHERE gate > 10 AND random() >= 0.0",
            ),
        ] {
            let ctx = parquet_context(&dir, pushdown).await?;
            for (expr, expected_err) in [
                (
                    TestPhysicalExpr::OversizedMask,
                    "Filter predicate of length",
                ),
                (TestPhysicalExpr::NonBooleanMask, "non-boolean predicates"),
            ] {
                let mut exec = lower_parquet(&ctx, 2, sql).await?;
                let pipeline = Arc::get_mut(&mut exec.pipeline).unwrap();
                assert_eq!(pipeline.source.schema().fields().is_empty(), pushdown);
                let Operator::Filter { predicate, .. } = &mut pipeline.operators[0]
                else {
                    panic!("expected leading Filter: {:?}", pipeline.operators);
                };
                *predicate = Arc::new(expr);
                assert!(matches!(
                    pipeline.count_strategy(),
                    CountStrategy::DirectMask(_)
                ));
                let weak = Arc::downgrade(&exec.pipeline);
                let mut stream = exec.execute(0, ctx.task_ctx())?;
                let err = timeout(deadline, stream.next())
                    .await
                    .unwrap()
                    .unwrap()
                    .unwrap_err();
                assert!(err.to_string().contains(expected_err), "{err}");
                assert!(timeout(deadline, stream.next()).await.unwrap().is_none());
                assert_eq!(
                    exec.metrics()
                        .and_then(|m| m.sum_by_name("count_finalizations"))
                        .map_or(0, |v| v.as_usize()),
                    0
                );
                drop(stream);
                drop(exec);
                timeout(deadline, async {
                    while weak.strong_count() != 0 {
                        tokio::task::yield_now().await;
                    }
                })
                .await
                .expect("parquet worker tasks did not stop");
            }
        }
        Ok(())
    }

    #[cfg(all(feature = "parquet", feature = "sql"))]
    #[tokio::test]
    async fn parquet_count_general_projection_error_and_cancellation_teardown()
    -> Result<()> {
        let dir = parquet_struct_fixture()?;
        let deadline = Duration::from_secs(10);

        // 1. Non-empty projection above Filter uses General strategy and propagates errors.
        let ctx = parquet_context(&dir, false).await?;
        let mut exec =
            lower_parquet(&ctx, 2, "SELECT COUNT(*) FROM t WHERE gate > 10").await?;
        {
            let pipeline = Arc::get_mut(&mut exec.pipeline).unwrap();
            let input_schema = Arc::clone(pipeline.source.schema());
            let projector = ProjectionExprs::new([ProjectionExpr::new(
                Arc::new(TestPhysicalExpr::Error),
                "err",
            )])
            .make_projector(&input_schema)?;
            pipeline.operators[1] = Operator::Projection(projector);
            assert!(matches!(pipeline.count_strategy(), CountStrategy::General));
        }
        let weak = Arc::downgrade(&exec.pipeline);
        let mut stream = exec.execute(0, ctx.task_ctx())?;
        let err = timeout(deadline, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            err.to_string().contains("injected parquet worker error"),
            "{err}"
        );
        assert_eq!(
            exec.metrics()
                .and_then(|m| m.sum_by_name("count_finalizations"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(stream);
        drop(exec);
        timeout(deadline, async {
            while weak.strong_count() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("parquet worker tasks did not stop");

        // 2. Dropping Parquet COUNT(*) stream immediately after starting tears down workers
        // without finalizing (both DirectMask with pushdown=false and DirectRows with pushdown=true).
        for pushdown in [false, true] {
            let ctx = parquet_context(&dir, pushdown).await?;
            let exec =
                lower_parquet(&ctx, 2, "SELECT COUNT(*) FROM t WHERE gate > 10").await?;
            let weak = Arc::downgrade(&exec.pipeline);
            let mut stream = exec.execute(0, ctx.task_ctx())?;
            assert!(futures::poll!(stream.next()).is_pending());
            drop(stream);
            assert_eq!(
                exec.metrics()
                    .and_then(|m| m.sum_by_name("count_finalizations"))
                    .map_or(0, |v| v.as_usize()),
                0
            );
            drop(exec);
            timeout(deadline, async {
                while weak.strong_count() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("parquet workers did not stop after cancellation");
        }
        Ok(())
    }
}
