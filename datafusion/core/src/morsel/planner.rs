// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Recursive logical-to-morsel-DAG planner (`MorselQueryPlanner`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{RecordBatch, RecordBatchOptions, new_null_array};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, SortField};
#[cfg(feature = "parquet")]
use datafusion_common::DFSchemaRef;
use datafusion_common::metadata::merge_metadata_for_union;
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::{TreeNode, TreeNodeRecursion};
use datafusion_common::utils::combine_limit;
use datafusion_common::{
    DFSchema, JoinType, NullEquality, Result, ScalarValue, internal_err, plan_err,
    project_schema,
};
use datafusion_execution::memory_pool::MemoryLimit;
use datafusion_expr::expr::physical_name;
use datafusion_expr::logical_plan::{
    Aggregate, Distinct, EmptyRelation, Join, Limit, MaterializedCteId,
    MaterializedCtePlan, Sort, TableScan, Union, Values, Window,
};
use datafusion_expr::physical_planning_context::{
    PhysicalPlanningContext, ScalarSubqueryResults, SubqueryIndex,
};
use datafusion_expr::{
    ColumnarValue, Expr, FetchType, LogicalPlan, Operator as ExprOperator, SkipType,
    Subquery,
};
use datafusion_physical_expr::aggregate::LoweredAggregateBuilder;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, InListExpr, IsNotNullExpr, IsNullExpr, LikeExpr, Literal,
};
use datafusion_physical_expr::projection::{ProjectionExpr, ProjectionExprs};
use datafusion_physical_expr::scalar_subquery::ScalarSubqueryExpr;
use datafusion_physical_expr::utils::{collect_columns, split_conjunction};
use datafusion_physical_expr::{
    EquivalenceProperties, LexOrdering, PhysicalExpr, create_physical_expr,
    create_physical_sort_exprs,
};
use datafusion_physical_plan::joins::utils::build_join_schema;
use datafusion_session::Session;

use crate::datasource::{MemTable, source_as_provider};

#[cfg(feature = "parquet")]
use super::MetadataValuesSource;
use super::aggregate::{
    self, AggregateSink, LimitedAggregateSink, LimitedDistinctSink,
    MAX_LIMITED_AGG_TARGET, MAX_LIMITED_DISTINCT_TARGET,
};
use super::count::{self, CountSink};
use super::cse::{
    CseKind, CseOccurrence, CsePlan, SharedScanBranchSpec, resolve_canon_expr_to_dfschema,
};
use super::dag::{
    ScalarSubquerySpec, ScalarSubqueryState, StageId, StageSource, StageSpec,
    collect_pipeline_stage_deps, collect_scalar_subqueries_post_order,
};
use super::group_count::{self, GroupCountSink, IntKeyType};
use super::hash_join::{
    BuildSide, CompiledJoinFilter, HashJoinBuildConfig, HashJoinBuildSink, HashJoinProbe,
    HashJoinProbeConfig, JoinOutputCol, ProbeJoinKind, is_supported_join_key_type,
};
#[cfg(feature = "parquet")]
use super::parquet::{
    ParquetScan, bind_dag_dynamic_frozen_group_filters, bind_dag_dynamic_join_filters,
    bind_dag_dynamic_topn_filters,
};
use super::sort::{SortSink, TopNSink};
use super::window::{WindowSink, WindowTopNKind};
use super::{
    BoxFuture, Lowering, MemorySource, MorselExec, MorselQueryPlanner, Operator,
    Pipeline, PostSort, Sink, Source, UnionSource, assign_join_build_ids,
    prune_filter_input, sink_result_capacity, source_result_capacity, supported_expr,
    unsupported_provider_reason,
};

/// Bottom-up relational cardinality and byte-size estimate over lowered morsel
/// pipelines and DAG stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct EstimatedCardinality {
    pub(super) num_rows: Precision<usize>,
    pub(super) total_byte_size: Precision<usize>,
}

impl EstimatedCardinality {
    pub(super) const fn absent() -> Self {
        Self {
            num_rows: Precision::Absent,
            total_byte_size: Precision::Absent,
        }
    }

    pub(super) const fn empty() -> Self {
        Self {
            num_rows: Precision::Exact(0),
            total_byte_size: Precision::Exact(0),
        }
    }

    pub(super) const fn exact(num_rows: usize, total_byte_size: usize) -> Self {
        Self {
            num_rows: Precision::Exact(num_rows),
            total_byte_size: Precision::Exact(total_byte_size),
        }
    }

    pub(super) const fn inexact(num_rows: usize, total_byte_size: usize) -> Self {
        Self {
            num_rows: Precision::Inexact(num_rows),
            total_byte_size: Precision::Inexact(total_byte_size),
        }
    }

    pub(super) fn is_definitely_empty(&self) -> bool {
        self.num_rows == Precision::Exact(0)
    }

    pub(super) fn add(self, other: Self) -> Self {
        Self {
            num_rows: self.num_rows.add(&other.num_rows),
            total_byte_size: self.total_byte_size.add(&other.total_byte_size),
        }
    }

    pub(super) fn scale(self, selectivity: f64) -> Self {
        if selectivity <= 0.0 {
            return if self.num_rows.is_exact() == Some(true)
                || self.num_rows == Precision::Absent
            {
                Self::empty()
            } else {
                Self::inexact(0, 0)
            };
        }
        if selectivity >= 1.0 || self.is_definitely_empty() {
            return self;
        }
        let scale_val = |p: Precision<usize>| match p {
            Precision::Exact(0) => Precision::Exact(0),
            Precision::Inexact(0) => Precision::Inexact(0),
            Precision::Exact(v) | Precision::Inexact(v) => {
                Precision::Inexact(((v as f64) * selectivity).round().max(1.0) as usize)
            }
            Precision::Absent => Precision::Absent,
        };
        Self {
            num_rows: scale_val(self.num_rows),
            total_byte_size: scale_val(self.total_byte_size),
        }
    }

    pub(super) fn project(self, in_schema: &SchemaRef, out_schema: &SchemaRef) -> Self {
        if self.is_definitely_empty() {
            return Self::empty();
        }
        if in_schema == out_schema {
            return self;
        }
        let out_row_bytes = estimate_schema_row_bytes(out_schema) as usize;
        let in_row_bytes = estimate_schema_row_bytes(in_schema) as usize;
        let total_byte_size = match (self.total_byte_size, self.num_rows.get_value()) {
            (Precision::Exact(0), _) => Precision::Exact(0),
            (Precision::Exact(b) | Precision::Inexact(b), _) => {
                let scaled = ((b as u128) * (out_row_bytes as u128))
                    .div_ceil(in_row_bytes.max(1) as u128);
                Precision::Inexact(usize::try_from(scaled.max(1)).unwrap_or(usize::MAX))
            }
            (Precision::Absent, Some(&rows)) => {
                Precision::Inexact(rows.saturating_mul(out_row_bytes))
            }
            (Precision::Absent, None) => Precision::Absent,
        };
        Self {
            num_rows: self.num_rows,
            total_byte_size,
        }
    }

    pub(super) fn apply_limit(
        self,
        skip: usize,
        fetch: Option<usize>,
        out_schema: &SchemaRef,
    ) -> Self {
        if self.is_definitely_empty() || fetch == Some(0) {
            return Self::empty();
        }
        let after_skip = match self.num_rows {
            Precision::Exact(n) => Precision::Exact(n.saturating_sub(skip)),
            Precision::Inexact(n) => Precision::Inexact(n.saturating_sub(skip)),
            Precision::Absent => Precision::Absent,
        };
        let out_rows = match fetch {
            Some(k) => match after_skip {
                Precision::Exact(n) => Precision::Exact(n.min(k)),
                Precision::Inexact(n) => Precision::Inexact(n.min(k)),
                Precision::Absent => Precision::Inexact(k),
            },
            None => after_skip,
        };
        if out_rows == Precision::Exact(0) {
            return Self::empty();
        }
        let row_bytes = estimate_schema_row_bytes(out_schema) as usize;
        let total_byte_size = match (
            self.num_rows.get_value(),
            self.total_byte_size.get_value(),
            out_rows.get_value(),
        ) {
            (Some(&in_r), Some(&in_b), Some(&out_r)) if in_r > 0 => {
                if out_r >= in_r {
                    self.total_byte_size
                } else if out_r == 0 {
                    Precision::Inexact(0)
                } else {
                    let scaled = ((in_b as u128) * (out_r as u128)) / (in_r as u128);
                    Precision::Inexact(
                        usize::try_from(scaled.max(1)).unwrap_or(usize::MAX),
                    )
                }
            }
            (_, Some(&in_b), Some(&out_r)) => {
                let capped = out_r.saturating_mul(row_bytes).min(in_b);
                Precision::Inexact(capped.max(usize::from(out_r > 0)))
            }
            (_, None, Some(&out_r)) => {
                Precision::Inexact(out_r.saturating_mul(row_bytes))
            }
            (_, Some(_), None) => self.total_byte_size,
            (_, None, None) => Precision::Absent,
        };
        Self {
            num_rows: out_rows,
            total_byte_size,
        }
    }
}

#[cfg(feature = "parquet")]
struct ParquetScanMeta {
    filters: Vec<Expr>,
    projected_schema: DFSchemaRef,
}

struct OpenPipeline {
    source: Source,
    #[cfg(feature = "parquet")]
    parquet_scan_meta: Option<ParquetScanMeta>,
    operators: Vec<Operator>,
    schema: SchemaRef,
    ordering: Option<LexOrdering>,
}

struct BlockingPipeline {
    source: Source,
    operators: Vec<Operator>,
    sink: Sink,
    schema: SchemaRef,
    ordering: Option<LexOrdering>,
    estimate: EstimatedCardinality,
    col_domains: Vec<Option<usize>>,
    is_heuristic_estimate: bool,
}

enum LoweredNode {
    Open(Box<OpenPipeline>),
    Blocking(Box<BlockingPipeline>),
}

#[derive(Clone, Copy, Default)]
struct OpenOptimizeHint {
    is_count_star: bool,
    skip_filter_pruning: bool,
    is_general_agg: bool,
    has_sort: bool,
    always_prune_filter: bool,
}

impl LoweredNode {
    fn schema(&self) -> &SchemaRef {
        match self {
            Self::Open(open) => &open.schema,
            Self::Blocking(blocking) => &blocking.schema,
        }
    }
}

#[derive(Clone)]
struct CteBinding {
    stage_id: StageId,
    schema: SchemaRef,
    ordered: bool,
    ordering: Option<LexOrdering>,
}

#[derive(Clone)]
struct StageBinding {
    stage_id: StageId,
    schema: SchemaRef,
    ordered: bool,
    ordering: Option<LexOrdering>,
}

struct DagBuilder<'a, 'plan> {
    workers: NonZeroUsize,
    session: &'a dyn Session,
    planning_ctx: PhysicalPlanningContext,
    stages: Vec<StageSpec>,
    cte_stages: HashMap<MaterializedCteId, CteBinding>,
    cse_plan: CsePlan<'plan>,
    cse_stages: HashMap<usize, StageBinding>,
    rejected_cse_groups: HashSet<usize>,
    bypass_cse_ptr: Option<usize>,
    lowered_subqueries: Vec<bool>,
    scalar_subquery_specs: Vec<ScalarSubquerySpec>,
    next_filter_id: usize,
}

impl MorselQueryPlanner {
    pub(super) async fn try_lower(
        &self,
        plan: &LogicalPlan,
        session: &dyn Session,
    ) -> Result<Lowering> {
        let cse_plan = CsePlan::analyze(plan);
        let all_subqueries = collect_scalar_subqueries_post_order(plan);
        let num_subqueries = all_subqueries.len();
        let results = ScalarSubqueryResults::new(num_subqueries);
        #[allow(clippy::allow_attributes, clippy::mutable_key_type)]
        let mut index_map: datafusion_common::HashMap<Subquery, SubqueryIndex> =
            datafusion_common::HashMap::with_capacity(num_subqueries);
        for (i, sq) in all_subqueries.into_iter().enumerate() {
            index_map.insert(sq, SubqueryIndex::new(i));
        }
        let planning_ctx = if index_map.is_empty() {
            PhysicalPlanningContext::default()
        } else {
            PhysicalPlanningContext::new(index_map, results.clone())
        };
        let lowered_subqueries = vec![false; num_subqueries];

        let mut builder = DagBuilder {
            workers: self.workers,
            session,
            planning_ctx,
            stages: Vec::new(),
            cte_stages: HashMap::new(),
            cse_plan,
            cse_stages: HashMap::new(),
            rejected_cse_groups: HashSet::new(),
            bypass_cse_ptr: None,
            lowered_subqueries,
            scalar_subquery_specs: Vec::new(),
            next_filter_id: 0,
        };

        let root_node = match builder.lower_node(plan, false).await? {
            Ok(node) => node,
            Err(reason) => return Ok(Lowering::Unsupported(reason)),
        };

        let (pipeline, schema, root_ordering) = match root_node {
            LoweredNode::Open(mut open) => {
                builder.optimize_open_pipeline(&mut open, OpenOptimizeHint::default())?;
                builder.finalize_pipeline_joins(&mut open.source, &mut open.operators)?;
                let sink_capacity = source_result_capacity(&open.source, self.workers);
                let pipeline = Pipeline {
                    source: open.source,
                    operators: open.operators,
                    workers: self.workers,
                    sink: Sink::Result,
                    sink_capacity,
                };
                (pipeline, open.schema, open.ordering)
            }
            LoweredNode::Blocking(mut blocking) => {
                builder.finalize_pipeline_joins(
                    &mut blocking.source,
                    &mut blocking.operators,
                )?;
                let sink_capacity = sink_result_capacity(&blocking.sink, self.workers);
                let pipeline = Pipeline {
                    source: blocking.source,
                    operators: blocking.operators,
                    workers: self.workers,
                    sink: blocking.sink,
                    sink_capacity,
                };
                (pipeline, blocking.schema, blocking.ordering)
            }
        };

        let scalar_subqueries = if builder.scalar_subquery_specs.is_empty() {
            None
        } else {
            Some(Arc::new(ScalarSubqueryState::new(
                builder.scalar_subquery_specs,
                results,
            )))
        };

        #[cfg(feature = "parquet")]
        let mut pipeline = pipeline;
        #[cfg(feature = "parquet")]
        {
            let opt = &session.config_options().optimizer;
            if opt.enable_dynamic_filter_pushdown
                && opt.enable_join_dynamic_filter_pushdown
            {
                bind_dag_dynamic_join_filters(
                    &mut builder.stages,
                    scalar_subqueries.as_deref(),
                    &mut pipeline,
                    opt.hash_join_inlist_pushdown_max_distinct_values,
                    opt.hash_join_inlist_pushdown_max_size,
                )?;
            }
            if opt.enable_dynamic_filter_pushdown
                && opt.enable_topk_dynamic_filter_pushdown
            {
                bind_dag_dynamic_topn_filters(&mut builder.stages, &mut pipeline)?;
            }
            if opt.enable_dynamic_filter_pushdown {
                bind_dag_dynamic_frozen_group_filters(
                    &mut builder.stages,
                    &mut pipeline,
                )?;
            }
        }

        Ok(Lowering::Native(MorselExec::try_new_dag(
            builder.stages,
            scalar_subqueries,
            pipeline,
            schema,
            root_ordering,
        )?))
    }
}

fn project_ordering(
    schema: &SchemaRef,
    ordering: Option<LexOrdering>,
    ops: &[Operator],
) -> Result<Option<LexOrdering>> {
    let Some(ordering) = ordering else {
        return Ok(None);
    };
    let mut eq = EquivalenceProperties::new(Arc::clone(schema));
    eq.add_ordering(ordering);
    for op in ops {
        match op {
            Operator::Filter { .. } => {}
            Operator::Projection(projector) => {
                let mapping = projector.projection().projection_mapping(eq.schema())?;
                eq = eq.project(&mapping, Arc::clone(projector.output_schema()));
            }
            Operator::HashProbe(_) => return Ok(None),
        }
    }
    Ok(eq.output_ordering())
}

/// Unconditional tiny-stage budget for blocking stages (e.g. small unit-test
/// aggregates) under filtered outer joins; non-blocking joins under filtered
/// outer joins always require genuine internal selectivity (`<= 30%`).
const CSE_TINY_BLOCKING_BYTES: u64 = 64 * 1024;
/// Per-saved-consumer materialized output budget (16 MiB per saved scan, capped
/// at 128 MiB) for CSE candidates under filtered outer joins.
const CSE_PER_SAVED_CONSUMER_BYTES: u64 = 16 * 1024 * 1024;
const CSE_MAX_UNDER_FILTERED_JOIN_BYTES: u64 = 128 * 1024 * 1024;
/// Maximum estimated materialized output budget (64 MiB) for non-blocking `Open`
/// join CSE candidates when no consumer sits under a filtered outer join
/// (covers TPC-H Q11's ~11–18 MiB SF5 stage while keeping shared join stage
/// outputs bounded before spilling `MorselStageOutput` to disk).
const CSE_MAX_OPEN_NO_OUTER_FILTER_BYTES: u64 = 64 * 1024 * 1024;
/// Multiplier applied to an admitted Open-join CSE stage's admission cap to
/// compute its runtime proactive spill threshold (so even under an unbounded
/// memory pool, genuine multi-GB blowups spill to disk without prematurely
/// spilling well-behaved joins when filter selectivity or string width is
/// underestimated).
const CSE_OPEN_SPILL_BUDGET_MULTIPLIER: u64 = 4;
/// Maximum allowed exact per-key multiplicity on an equi-join build side for
/// Open-join CSE (rejects high-fanout many-to-many / skewed / sparse-key joins
/// instead of materializing or spilling exploded join outputs).
const CSE_MAX_OPEN_JOIN_KEY_MULTIPLICITY: usize = 8;
/// Maximum internal selectivity (<= 30%) required to materialize a CSE
/// candidate when consumers sit under filtered outer joins.
const CSE_MAX_SELECTIVITY_UNDER_FILTERED_JOIN: f64 = 0.30;
/// Per-saved-consumer materialized output budget (32 MiB per saved scan,
/// capped at 256 MiB) for multi-consumer shared table scans.
const CSE_SHARED_SCAN_PER_SAVED_CONSUMER_BYTES: u64 = 32 * 1024 * 1024;
const CSE_SHARED_SCAN_MAX_BYTES: u64 = 256 * 1024 * 1024;
/// Minimum ratio `unshared_scan_io / shared_scan_io` required to fuse
/// independent scans of the same table into a shared scan stage.
const CSE_SHARED_SCAN_MIN_IO_SAVINGS_RATIO: f64 = 1.5;

pub(super) fn estimate_field_bytes(data_type: &DataType) -> u64 {
    match data_type {
        DataType::Boolean | DataType::Int8 | DataType::UInt8 => 1,
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_) => 4,
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_) => 8,
        DataType::Decimal128(_, _) | DataType::Interval(_) => 16,
        DataType::Decimal256(_, _) => 32,
        DataType::FixedSizeBinary(n) => (*n).max(1) as u64,
        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View => 24,
        DataType::Binary | DataType::LargeBinary | DataType::BinaryView => 24,
        _ => 16,
    }
}

fn estimate_projected_row_bytes(full_schema: &Schema, projection: &[usize]) -> u64 {
    let bytes: u64 = projection
        .iter()
        .filter_map(|&idx| full_schema.fields().get(idx))
        .map(|f| estimate_field_bytes(f.data_type()))
        .sum();
    bytes.max(1)
}

fn estimate_schema_row_bytes(schema: &SchemaRef) -> u64 {
    let bytes: u64 = schema
        .fields()
        .iter()
        .map(|f| match f.data_type() {
            DataType::Boolean | DataType::Int8 | DataType::UInt8 => 1,
            DataType::Int16 | DataType::UInt16 | DataType::Float16 => 2,
            DataType::Int32
            | DataType::UInt32
            | DataType::Float32
            | DataType::Date32
            | DataType::Time32(_) => 4,
            DataType::Int64
            | DataType::UInt64
            | DataType::Float64
            | DataType::Date64
            | DataType::Time64(_)
            | DataType::Timestamp(_, _)
            | DataType::Duration(_) => 8,
            DataType::Decimal128(_, _) | DataType::Interval(_) => 16,
            DataType::Decimal256(_, _) => 32,
            DataType::Utf8
            | DataType::LargeUtf8
            | DataType::Utf8View
            | DataType::Binary
            | DataType::LargeBinary
            | DataType::BinaryView => 24,
            _ => 16,
        })
        .sum();
    bytes.max(4)
}

fn is_trivially_true_physical_expr(expr: &Arc<dyn PhysicalExpr>) -> bool {
    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return matches!(lit.value(), ScalarValue::Boolean(Some(true)));
    }
    if let Some(bin) = expr.downcast_ref::<BinaryExpr>()
        && *bin.op() == ExprOperator::And
    {
        return is_trivially_true_physical_expr(bin.left())
            && is_trivially_true_physical_expr(bin.right());
    }
    false
}

fn is_const_equality(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(bin) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    if *bin.op() != ExprOperator::Eq {
        return false;
    }
    let l = collect_columns(bin.left()).len();
    let r = collect_columns(bin.right()).len();
    (l == 1 && r == 0) || (l == 0 && r == 1)
}

fn branch_has_const_equality(expr: &Arc<dyn PhysicalExpr>) -> bool {
    split_conjunction(expr).into_iter().any(is_const_equality)
}

fn is_or_of_const_equalities(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let Some(bin) = expr.downcast_ref::<BinaryExpr>() else {
        return false;
    };
    if *bin.op() != ExprOperator::Or {
        return false;
    }
    let check_side = |side: &Arc<dyn PhysicalExpr>| {
        branch_has_const_equality(side) || is_or_of_const_equalities(side)
    };
    check_side(bin.left()) && check_side(bin.right())
}

fn estimate_non_interval_conjunct_selectivity(expr: &Arc<dyn PhysicalExpr>) -> f64 {
    if is_trivially_true_physical_expr(expr) {
        1.0
    } else if is_const_equality(expr) {
        0.15
    } else if expr.is::<InListExpr>() || is_or_of_const_equalities(expr) {
        0.25
    } else {
        0.50
    }
}

fn is_trivially_false_physical_expr(expr: &Arc<dyn PhysicalExpr>) -> bool {
    if let Some(lit) = expr.downcast_ref::<Literal>() {
        return matches!(
            lit.value(),
            ScalarValue::Boolean(Some(false)) | ScalarValue::Boolean(None)
        );
    }
    false
}

#[cfg(feature = "parquet")]
pub(super) fn extract_const_equality_col_name(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<&str> {
    let bin = expr.downcast_ref::<BinaryExpr>()?;
    if *bin.op() != ExprOperator::Eq {
        return None;
    }
    if let Some(col) = bin.left().downcast_ref::<Column>()
        && collect_columns(bin.right()).is_empty()
    {
        return Some(col.name());
    }
    if let Some(col) = bin.right().downcast_ref::<Column>()
        && collect_columns(bin.left()).is_empty()
    {
        return Some(col.name());
    }
    None
}

fn extract_const_equality_col_and_lit(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(&Column, Option<&ScalarValue>)> {
    let bin = expr.downcast_ref::<BinaryExpr>()?;
    if *bin.op() != ExprOperator::Eq {
        return None;
    }
    if let Some(col) = bin.left().downcast_ref::<Column>()
        && collect_columns(bin.right()).is_empty()
    {
        let lit = bin.right().downcast_ref::<Literal>().map(Literal::value);
        return Some((col, lit));
    }
    if let Some(col) = bin.right().downcast_ref::<Column>()
        && collect_columns(bin.left()).is_empty()
    {
        let lit = bin.left().downcast_ref::<Literal>().map(Literal::value);
        return Some((col, lit));
    }
    None
}

fn constant_range_bound(expr: &Arc<dyn PhysicalExpr>) -> (bool, bool) {
    let Some(bin) = expr.downcast_ref::<BinaryExpr>() else {
        return (false, false);
    };
    let left_cols = collect_columns(bin.left()).len();
    let right_cols = collect_columns(bin.right()).len();
    if left_cols == 1 && right_cols == 0 {
        match bin.op() {
            ExprOperator::Gt | ExprOperator::GtEq => (true, false),
            ExprOperator::Lt | ExprOperator::LtEq => (false, true),
            _ => (false, false),
        }
    } else if left_cols == 0 && right_cols == 1 {
        match bin.op() {
            ExprOperator::Lt | ExprOperator::LtEq => (true, false),
            ExprOperator::Gt | ExprOperator::GtEq => (false, true),
            _ => (false, false),
        }
    } else {
        (false, false)
    }
}

fn flatten_or_branches<'a>(
    expr: &'a Arc<dyn PhysicalExpr>,
    out: &mut Vec<&'a Arc<dyn PhysicalExpr>>,
) {
    if let Some(bin) = expr.downcast_ref::<BinaryExpr>()
        && *bin.op() == ExprOperator::Or
    {
        flatten_or_branches(bin.left(), out);
        flatten_or_branches(bin.right(), out);
    } else {
        out.push(expr);
    }
}

/// General heuristic selectivity estimation for a slice of conjuncts matching
/// standard RDBMS / DataFusion `FilterExec::statistics` rules when exact column
/// statistics are unavailable.
///
/// When `col_domains` is provided, single-column equality predicates
/// (`col = const`) use `1.0 / domain` when that column's distinct domain is
/// known (e.g. a narrow year range or boolean column). Multiple independent
/// heuristic conjuncts combine with exponential backoff (`s_0 * s_1^0.5 * ...`)
/// to avoid compounding correlation errors.
pub(super) fn estimate_conjuncts_selectivity(
    conjuncts: &[Arc<dyn PhysicalExpr>],
    default_selectivity: f64,
    col_domains: Option<&[Option<usize>]>,
) -> f64 {
    if conjuncts.is_empty() {
        return 1.0;
    }
    let range_sel = default_selectivity.clamp(0.05, 0.50);
    // Track `col = literal` per column name to detect infeasible contradictions
    // (e.g. `a = 1 AND a = 2`).
    let mut eq_lits: HashMap<&str, &ScalarValue> = HashMap::new();
    // Group conjuncts by referenced column names: `(best_sel, has_lo, has_hi)`.
    let mut groups: BTreeMap<Vec<String>, (f64, bool, bool)> = BTreeMap::new();

    for c in conjuncts {
        if is_trivially_true_physical_expr(c) {
            continue;
        }
        if is_trivially_false_physical_expr(c) {
            return 0.0;
        }
        if let Some((col, Some(lit))) = extract_const_equality_col_and_lit(c) {
            if lit.is_null() {
                return 0.0;
            }
            if let Some(prev) = eq_lits.insert(col.name(), lit)
                && prev != lit
            {
                return 0.0;
            }
        }

        let mut cols: Vec<String> = collect_columns(c)
            .into_iter()
            .map(|col| col.name().to_owned())
            .collect();
        cols.sort_unstable();
        cols.dedup();
        if cols.is_empty() {
            continue;
        }

        let (sel, has_lo, has_hi) = if is_const_equality(c) {
            let eq_sel = extract_const_equality_col_and_lit(c)
                .and_then(|(col, _)| {
                    col_domains
                        .and_then(|doms| doms.get(col.index()).copied().flatten())
                        .filter(|&d| d > 0)
                        .map(|d| (1.0 / (d as f64)).clamp(1e-4, 1.0))
                })
                .unwrap_or(0.15);
            (eq_sel, false, false)
        } else if let Some(in_list) = c.downcast_ref::<InListExpr>() {
            let k = in_list.list().len();
            if k == 0 {
                if in_list.negated() {
                    (1.0, false, false)
                } else {
                    return 0.0;
                }
            } else {
                let in_sel = in_list
                    .expr()
                    .downcast_ref::<Column>()
                    .and_then(|col| {
                        col_domains
                            .and_then(|doms| doms.get(col.index()).copied().flatten())
                            .filter(|&d| d > 0)
                            .map(|d| ((k as f64) / (d as f64)).clamp(1e-4, 1.0))
                    })
                    .unwrap_or_else(|| (0.10 * (k as f64)).min(0.50));
                let s = if in_list.negated() {
                    (1.0 - in_sel).clamp(1e-4, 0.95)
                } else {
                    in_sel
                };
                (s, false, false)
            }
        } else if c.is::<IsNullExpr>() {
            (0.05, false, false)
        } else if c.is::<IsNotNullExpr>() {
            (0.95, false, false)
        } else if let Some(like) = c.downcast_ref::<LikeExpr>() {
            (if like.negated() { 0.80 } else { 0.25 }, false, false)
        } else if let Some(bin) = c.downcast_ref::<BinaryExpr>() {
            match bin.op() {
                ExprOperator::NotEq => (0.90, false, false),
                ExprOperator::Or => {
                    let mut branches = Vec::new();
                    flatten_or_branches(c, &mut branches);
                    if branches.len() <= 32 {
                        let mut miss_prob = 1.0_f64;
                        for b in branches {
                            let b_sel = estimate_predicate_selectivity_with_domains(
                                b,
                                default_selectivity,
                                col_domains,
                            );
                            miss_prob *= (1.0 - b_sel).clamp(0.0, 1.0);
                        }
                        ((1.0 - miss_prob).clamp(1e-4, 0.95), false, false)
                    } else {
                        (0.50, false, false)
                    }
                }
                ExprOperator::Gt
                | ExprOperator::GtEq
                | ExprOperator::Lt
                | ExprOperator::LtEq => {
                    let (lo, hi) = if cols.len() == 1 {
                        constant_range_bound(c)
                    } else {
                        (false, false)
                    };
                    (0.33, lo, hi)
                }
                _ => (0.50, false, false),
            }
        } else {
            (0.50, false, false)
        };

        groups
            .entry(cols)
            .and_modify(|(cur_sel, cur_lo, cur_hi)| {
                *cur_lo |= has_lo;
                *cur_hi |= has_hi;
                *cur_sel = (*cur_sel).min(sel);
                if *cur_lo && *cur_hi {
                    *cur_sel = (*cur_sel).min(range_sel);
                }
            })
            .or_insert((sel, has_lo, has_hi));
    }

    if groups.is_empty() {
        return 1.0;
    }
    let mut sels: Vec<f64> = groups.values().map(|&(s, _, _)| s).collect();
    sels.sort_by(|a, b| a.total_cmp(b));
    let mut total = 1.0_f64;
    for (idx, s) in sels.into_iter().enumerate() {
        let exp = 0.70_f64.powi(idx.min(4) as i32);
        total *= s.powf(exp);
    }
    total.clamp(1e-4, 1.0)
}

fn estimate_predicate_selectivity_with_domains(
    predicate: &Arc<dyn PhysicalExpr>,
    default_selectivity: f64,
    col_domains: Option<&[Option<usize>]>,
) -> f64 {
    let conjuncts: Vec<Arc<dyn PhysicalExpr>> =
        split_conjunction(predicate).into_iter().cloned().collect();
    estimate_conjuncts_selectivity(&conjuncts, default_selectivity, col_domains)
}

pub(super) fn estimate_predicate_selectivity(
    predicate: &Arc<dyn PhysicalExpr>,
    default_selectivity: f64,
) -> f64 {
    estimate_predicate_selectivity_with_domains(predicate, default_selectivity, None)
}

#[cfg(feature = "parquet")]
pub(super) fn pipeline_has_non_stage_filter(
    source: &Source,
    operators: &[Operator],
) -> bool {
    if matches!(source, Source::Stage(_)) {
        return false;
    }
    #[cfg(feature = "parquet")]
    if let Source::Parquet(pq) = source
        && let Some(pred) = pq.pushed_predicate()
        && !is_trivially_true_physical_expr(&pred)
    {
        return true;
    }
    for op in operators {
        match op {
            Operator::Filter { predicate, .. }
                if !is_trivially_true_physical_expr(predicate) =>
            {
                return true;
            }
            Operator::HashProbe(probe)
                if matches!(
                    probe.kind,
                    ProbeJoinKind::Inner | ProbeJoinKind::ProbeSemi
                ) && pipeline_has_non_stage_filter(
                    &probe.build_pipeline.source,
                    &probe.build_pipeline.operators,
                ) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// Structural and estimator-confidence hints for one side of a hash join, used
/// by [`choose_build_side`] to apply hysteresis before creating bushy nested
/// builds or flipping on uncertain heuristic estimates.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SideBuildInfo {
    pub(super) is_stage: bool,
    pub(super) has_nested_join: bool,
    pub(super) is_heuristic_estimate: bool,
    pub(super) has_scalar_subquery_filter: bool,
    /// Unfiltered build-cost bytes of the root probe source feeding this
    /// pipeline (used to detect when placing a nested-join pipeline on build
    /// would trap a larger base fact scan inside a nested build barrier).
    pub(super) probe_source_cost: Option<usize>,
}

struct PipelineEstimate {
    cardinality: EstimatedCardinality,
    selectivity: f64,
    col_domains: Vec<Option<usize>>,
    schema: SchemaRef,
    source_is_stage: bool,
    has_nested_join: bool,
    is_heuristic_estimate: bool,
    has_scalar_subquery_filter: bool,
    probe_source_cost: Option<usize>,
}

impl PipelineEstimate {
    fn build_info(&self) -> SideBuildInfo {
        SideBuildInfo {
            is_stage: self.source_is_stage,
            has_nested_join: self.has_nested_join,
            is_heuristic_estimate: self.is_heuristic_estimate,
            has_scalar_subquery_filter: self.has_scalar_subquery_filter,
            probe_source_cost: self.probe_source_cost,
        }
    }
}

fn expr_has_scalar_subquery(expr: &Arc<dyn PhysicalExpr>) -> bool {
    expr.exists(|e| Ok(e.is::<ScalarSubqueryExpr>()))
        .unwrap_or(false)
}

fn batch_logical_data_bytes(batch: &RecordBatch, projection: Option<&[usize]>) -> usize {
    let n = batch.num_rows();
    if n == 0 {
        return 0;
    }
    let col_bytes = |col: &arrow::array::ArrayRef| -> usize {
        if let Some(width) = col.data_type().primitive_width() {
            n.saturating_mul(width)
        } else {
            col.get_buffer_memory_size()
        }
    };
    match projection {
        Some(proj) => proj
            .iter()
            .filter_map(|&idx| batch.columns().get(idx))
            .map(col_bytes)
            .fold(0usize, usize::saturating_add),
        None => batch
            .columns()
            .iter()
            .map(col_bytes)
            .fold(0usize, usize::saturating_add),
    }
}

fn memory_source_projected_bytes(mem: &MemorySource) -> usize {
    mem.batches
        .iter()
        .map(|b| batch_logical_data_bytes(b, mem.projection.as_deref()))
        .fold(0usize, usize::saturating_add)
}

fn estimate_key_ndv(
    key_exprs: &[Arc<dyn PhysicalExpr>],
    col_domains: &[Option<usize>],
    num_rows: Option<usize>,
) -> Option<usize> {
    if key_exprs.is_empty() {
        return None;
    }
    let mut product: Option<u128> = None;
    for expr in key_exprs {
        let Some(col) = expr.downcast_ref::<Column>() else {
            continue;
        };
        if let Some(d) = col_domains.get(col.index()).copied().flatten()
            && d > 0
        {
            product = Some(product.unwrap_or(1).saturating_mul(d as u128));
        }
    }
    let raw = usize::try_from(product?).unwrap_or(usize::MAX).max(1);
    Some(match num_rows {
        Some(r) => raw.min(r.max(1)),
        None => raw,
    })
}

fn tighten_eq_domains(
    predicate: &Arc<dyn PhysicalExpr>,
    col_domains: &mut [Option<usize>],
) {
    for c in split_conjunction(predicate) {
        if let Some((col, _)) = extract_const_equality_col_and_lit(c)
            && let Some(slot) = col_domains.get_mut(col.index())
        {
            *slot = Some(1);
        }
    }
}

fn apply_operators_to_estimate(
    mut state: PipelineEstimate,
    operators: &[Operator],
    stages: &[StageSpec],
    default_selectivity: f64,
) -> PipelineEstimate {
    for op in operators {
        match op {
            Operator::Filter {
                predicate,
                projection,
            } => {
                let has_sq = expr_has_scalar_subquery(predicate);
                let sel = estimate_predicate_selectivity_with_domains(
                    predicate,
                    default_selectivity,
                    Some(&state.col_domains),
                );
                state.cardinality = state.cardinality.scale(sel);
                state.selectivity = (state.selectivity * sel).clamp(0.0, 1.0);
                if has_sq {
                    state.has_scalar_subquery_filter = true;
                    state.is_heuristic_estimate = true;
                } else if sel > 0.0 && sel < 1.0 {
                    state.is_heuristic_estimate = true;
                }
                tighten_eq_domains(predicate, &mut state.col_domains);
                if let Some(proj) = projection {
                    if let Ok(next_schema) = state.schema.project(proj) {
                        let next_schema = Arc::new(next_schema);
                        state.cardinality =
                            state.cardinality.project(&state.schema, &next_schema);
                        state.schema = next_schema;
                    }
                    state.col_domains = proj
                        .iter()
                        .map(|&idx| state.col_domains.get(idx).copied().flatten())
                        .collect();
                }
            }
            Operator::Projection(projector) => {
                let next_schema = Arc::clone(projector.output_schema());
                state.cardinality =
                    state.cardinality.project(&state.schema, &next_schema);
                let next_domains = projector
                    .projection()
                    .as_ref()
                    .iter()
                    .map(|p| {
                        if let Some(col) = p.expr.downcast_ref::<Column>() {
                            state.col_domains.get(col.index()).copied().flatten()
                        } else if p.expr.is::<Literal>() {
                            Some(1)
                        } else {
                            None
                        }
                    })
                    .collect();
                state.col_domains = next_domains;
                state.schema = next_schema;
            }
            Operator::HashProbe(probe) => {
                state = propagate_hash_join_estimate(
                    &state,
                    probe,
                    stages,
                    default_selectivity,
                );
            }
        }
    }
    state
}

fn propagate_hash_join_estimate(
    probe_state: &PipelineEstimate,
    probe: &HashJoinProbe,
    stages: &[StageSpec],
    default_selectivity: f64,
) -> PipelineEstimate {
    let build_state = estimate_pipeline_details(
        &probe.build_pipeline.source,
        &probe.build_pipeline.operators,
        stages,
        default_selectivity,
    );
    let out_schema = Arc::clone(&probe.output_schema);
    let out_row_bytes = estimate_schema_row_bytes(&out_schema) as usize;
    let probe_est = probe_state.cardinality;
    let build_est = build_state.cardinality;

    let (build_key_exprs, build_payload_cols): (&[Arc<dyn PhysicalExpr>], &[usize]) =
        match &probe.build_pipeline.sink {
            Sink::HashJoinBuild(sink) => (sink.key_exprs(), sink.payload_columns()),
            _ => (&[], &[]),
        };

    // Propagate column domains across output projection.
    let mut out_domains: Vec<Option<usize>> = probe
        .output_projection
        .iter()
        .map(|col| match *col {
            JoinOutputCol::Probe(idx) => {
                probe_state.col_domains.get(idx).copied().flatten()
            }
            JoinOutputCol::Build(pos) => build_payload_cols
                .get(pos)
                .and_then(|&b_idx| build_state.col_domains.get(b_idx).copied().flatten()),
            JoinOutputCol::Mark => Some(2),
        })
        .collect();

    // Short-circuit empty cases.
    if build_est.is_definitely_empty() && probe.empty_build_short_circuits() {
        return PipelineEstimate {
            cardinality: EstimatedCardinality::empty(),
            selectivity: 0.0,
            col_domains: vec![Some(0); out_schema.fields().len()],
            schema: out_schema,
            source_is_stage: probe_state.source_is_stage,
            has_nested_join: true,
            is_heuristic_estimate: false,
            has_scalar_subquery_filter: false,
            probe_source_cost: probe_state.probe_source_cost,
        };
    }
    if probe_est.is_definitely_empty() && !probe.needs_build_emission() {
        return PipelineEstimate {
            cardinality: EstimatedCardinality::empty(),
            selectivity: 0.0,
            col_domains: vec![Some(0); out_schema.fields().len()],
            schema: out_schema,
            source_is_stage: probe_state.source_is_stage,
            has_nested_join: true,
            is_heuristic_estimate: false,
            has_scalar_subquery_filter: false,
            probe_source_cost: probe_state.probe_source_cost,
        };
    }

    let residual_sel = if matches!(
        probe.kind,
        ProbeJoinKind::Inner
            | ProbeJoinKind::Cross
            | ProbeJoinKind::ProbeSemi
            | ProbeJoinKind::BuildSemi
    ) {
        probe.filter_expr().map_or(1.0, |f| {
            estimate_predicate_selectivity(f, default_selectivity)
        })
    } else {
        1.0
    };

    let bytes_from_rows = |rows: Precision<usize>| -> Precision<usize> {
        match rows {
            Precision::Exact(0) => Precision::Exact(0),
            Precision::Inexact(0) => Precision::Inexact(0),
            Precision::Exact(r) | Precision::Inexact(r) => {
                Precision::Inexact(r.saturating_mul(out_row_bytes).max(1))
            }
            Precision::Absent => Precision::Absent,
        }
    };

    let mut used_heuristic_join = probe_state.is_heuristic_estimate
        || build_state.is_heuristic_estimate
        || residual_sel < 1.0;

    let (mut out_card, out_sel) = match (
        probe_est.num_rows.get_value().copied(),
        build_est.num_rows.get_value().copied(),
    ) {
        (Some(p_rows), Some(b_rows)) => {
            let mut compute_inner_rows = || -> usize {
                if p_rows == 0 || b_rows == 0 {
                    return 0;
                }
                let probe_ndv = estimate_key_ndv(
                    probe.probe_key_exprs(),
                    &probe_state.col_domains,
                    Some(p_rows),
                );
                let build_ndv = estimate_key_ndv(
                    build_key_exprs,
                    &build_state.col_domains,
                    Some(b_rows),
                );
                if let Some(pd) = probe_ndv {
                    let bd = build_ndv.unwrap_or_else(|| b_rows.max(1));
                    let denom = pd.max(bd).max(1) as u128;
                    let prod = (p_rows as u128) * (b_rows as u128);
                    usize::try_from((prod / denom).max(1)).unwrap_or(usize::MAX)
                } else {
                    used_heuristic_join = true;
                    if probe_state.source_is_stage && build_state.source_is_stage {
                        // When joining two materialized Stages without key
                        // domain stats (e.g. CTE self-joins on a Utf8 key),
                        // bound by `min(p_rows, b_rows)` rather than
                        // compounding post-stage filter selectivity.
                        p_rows.min(b_rows).max(1)
                    } else if build_state.selectivity < 1.0 {
                        ((p_rows as f64) * build_state.selectivity).round().max(1.0)
                            as usize
                    } else if b_rows == 1 {
                        ((p_rows as f64) * 0.10).round().max(1.0) as usize
                    } else {
                        p_rows
                    }
                }
            };

            match probe.kind {
                ProbeJoinKind::Cross => {
                    let rows = probe_est.num_rows.multiply(&build_est.num_rows);
                    let sel = (probe_state.selectivity * build_state.selectivity)
                        .clamp(0.0, 1.0);
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::ProbeMark { .. } => (
                    probe_est.project(&probe_state.schema, &out_schema),
                    probe_state.selectivity,
                ),
                ProbeJoinKind::BuildMark => (
                    build_est.project(&build_state.schema, &out_schema),
                    build_state.selectivity,
                ),
                ProbeJoinKind::Inner => {
                    let rows = Precision::Inexact(compute_inner_rows());
                    let sel = if p_rows > 0 {
                        let ratio = (*rows.get_value().unwrap() as f64) / (p_rows as f64);
                        (probe_state.selectivity * ratio.min(1.0)).clamp(1e-6, 1.0)
                    } else {
                        0.0
                    };
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::ProbeSemi => {
                    let rows = Precision::Inexact(compute_inner_rows().min(p_rows));
                    let sel = if p_rows > 0 {
                        let ratio = (*rows.get_value().unwrap() as f64) / (p_rows as f64);
                        (probe_state.selectivity * ratio.min(1.0)).clamp(1e-6, 1.0)
                    } else {
                        0.0
                    };
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::BuildSemi => {
                    let r = if b_rows == 0 || p_rows == 0 {
                        0
                    } else {
                        ((b_rows as f64) * probe_state.selectivity)
                            .round()
                            .max(1.0)
                            .min(b_rows as f64) as usize
                    };
                    let rows = Precision::Inexact(r);
                    let sel = (build_state.selectivity * probe_state.selectivity)
                        .clamp(1e-6, 1.0);
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::ProbeAnti { .. } => {
                    let (rows, sel) = if b_rows == 0 {
                        (probe_est.num_rows, probe_state.selectivity)
                    } else {
                        (
                            Precision::Inexact((p_rows / 2).max(usize::from(p_rows > 0))),
                            (probe_state.selectivity * 0.5).clamp(1e-6, 1.0),
                        )
                    };
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::BuildAnti => {
                    let (rows, sel) = if p_rows == 0 {
                        (build_est.num_rows, build_state.selectivity)
                    } else {
                        (
                            Precision::Inexact((b_rows / 2).max(usize::from(b_rows > 0))),
                            (build_state.selectivity * 0.5).clamp(1e-6, 1.0),
                        )
                    };
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        sel,
                    )
                }
                ProbeJoinKind::ProbeOuter => {
                    let rows = Precision::Inexact(compute_inner_rows().max(p_rows));
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        probe_state.selectivity,
                    )
                }
                ProbeJoinKind::BuildOuter => {
                    let rows = Precision::Inexact(compute_inner_rows().max(b_rows));
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        build_state.selectivity,
                    )
                }
                ProbeJoinKind::FullOuter => {
                    let rows =
                        Precision::Inexact(compute_inner_rows().max(p_rows).max(b_rows));
                    (
                        EstimatedCardinality {
                            num_rows: rows,
                            total_byte_size: bytes_from_rows(rows),
                        },
                        probe_state.selectivity.max(build_state.selectivity),
                    )
                }
            }
        }
        _ => {
            // At least one side has `num_rows == Precision::Absent` (e.g.
            // `collect_statistics = false`). Propagate `total_byte_size`
            // bounds and filter selectivity without inventing row counts.
            used_heuristic_join = true;
            match probe.kind {
                ProbeJoinKind::Cross => {
                    let card = if build_est.num_rows == Precision::Exact(1) {
                        probe_est.project(&probe_state.schema, &out_schema)
                    } else if probe_est.num_rows == Precision::Exact(1) {
                        build_est.project(&build_state.schema, &out_schema)
                    } else {
                        EstimatedCardinality::absent()
                    };
                    (
                        card,
                        (probe_state.selectivity * build_state.selectivity)
                            .clamp(0.0, 1.0),
                    )
                }
                ProbeJoinKind::ProbeMark { .. } => (
                    probe_est.project(&probe_state.schema, &out_schema),
                    probe_state.selectivity,
                ),
                ProbeJoinKind::BuildMark => (
                    build_est.project(&build_state.schema, &out_schema),
                    build_state.selectivity,
                ),
                ProbeJoinKind::Inner | ProbeJoinKind::ProbeSemi => (
                    probe_est
                        .project(&probe_state.schema, &out_schema)
                        .scale(build_state.selectivity),
                    (probe_state.selectivity * build_state.selectivity).clamp(1e-6, 1.0),
                ),
                ProbeJoinKind::BuildSemi => (
                    build_est
                        .project(&build_state.schema, &out_schema)
                        .scale(probe_state.selectivity),
                    (build_state.selectivity * probe_state.selectivity).clamp(1e-6, 1.0),
                ),
                ProbeJoinKind::ProbeAnti { .. } => {
                    let card = if build_est.is_definitely_empty() {
                        probe_est.project(&probe_state.schema, &out_schema)
                    } else {
                        probe_est
                            .project(&probe_state.schema, &out_schema)
                            .scale(0.5)
                    };
                    (card, (probe_state.selectivity * 0.5).clamp(1e-6, 1.0))
                }
                ProbeJoinKind::BuildAnti => {
                    let card = if probe_est.is_definitely_empty() {
                        build_est.project(&build_state.schema, &out_schema)
                    } else {
                        build_est
                            .project(&build_state.schema, &out_schema)
                            .scale(0.5)
                    };
                    (card, (build_state.selectivity * 0.5).clamp(1e-6, 1.0))
                }
                ProbeJoinKind::ProbeOuter => (
                    probe_est.project(&probe_state.schema, &out_schema),
                    probe_state.selectivity,
                ),
                ProbeJoinKind::BuildOuter => (
                    build_est.project(&build_state.schema, &out_schema),
                    build_state.selectivity,
                ),
                ProbeJoinKind::FullOuter => {
                    let p_proj = probe_est.project(&probe_state.schema, &out_schema);
                    let b_proj = build_est.project(&build_state.schema, &out_schema);
                    let total_byte_size = match (
                        p_proj.total_byte_size.get_value(),
                        b_proj.total_byte_size.get_value(),
                    ) {
                        (Some(&a), Some(&b)) => Precision::Inexact(a.max(b)),
                        _ => Precision::Absent,
                    };
                    (
                        EstimatedCardinality {
                            num_rows: Precision::Absent,
                            total_byte_size,
                        },
                        probe_state.selectivity.max(build_state.selectivity),
                    )
                }
            }
        }
    };

    if residual_sel < 1.0 {
        out_card = out_card.scale(residual_sel);
    }

    // Cap output column domains by the post-join row count when known.
    if let Some(&out_rows) = out_card.num_rows.get_value() {
        for d in out_domains.iter_mut().flatten() {
            *d = (*d).min(out_rows);
        }
    }

    PipelineEstimate {
        cardinality: out_card,
        selectivity: (out_sel * residual_sel).clamp(0.0, 1.0),
        col_domains: out_domains,
        schema: out_schema,
        source_is_stage: probe_state.source_is_stage,
        has_nested_join: true,
        is_heuristic_estimate: used_heuristic_join,
        has_scalar_subquery_filter: false,
        probe_source_cost: probe_state.probe_source_cost,
    }
}

fn estimate_pipeline_details(
    source: &Source,
    operators: &[Operator],
    stages: &[StageSpec],
    default_selectivity: f64,
) -> PipelineEstimate {
    #[cfg_attr(not(feature = "parquet"), expect(unused_mut))]
    let mut start_op = 0usize;
    let base = match source {
        Source::Memory(mem) => {
            let rows = mem.batches.iter().map(RecordBatch::num_rows).sum::<usize>();
            let bytes = if rows == 0 {
                0
            } else {
                memory_source_projected_bytes(mem)
            };
            let card = EstimatedCardinality::exact(rows, bytes);
            PipelineEstimate {
                cardinality: card,
                selectivity: 1.0,
                col_domains: vec![None; mem.schema.fields().len()],
                schema: Arc::clone(&mem.schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: false,
                has_scalar_subquery_filter: false,
                probe_source_cost: build_cost_bytes(card),
            }
        }
        Source::MetadataValues(mv) => {
            let rows = mv.batch.num_rows();
            let bytes = batch_logical_data_bytes(&mv.batch, None);
            let card = EstimatedCardinality::exact(rows, bytes);
            PipelineEstimate {
                cardinality: card,
                selectivity: 1.0,
                col_domains: vec![Some(rows.min(1)); mv.schema.fields().len()],
                schema: Arc::clone(&mv.schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: false,
                has_scalar_subquery_filter: false,
                probe_source_cost: build_cost_bytes(card),
            }
        }
        #[cfg(feature = "parquet")]
        Source::Parquet(pq) => {
            let (mut card, mut col_domains) = pq.base_cardinality_and_domains();
            let base_source_cost = build_cost_bytes(card);
            let mut cur_schema = Arc::clone(&pq.schema);
            let mut leading_preds = Vec::new();
            let mut leading_projs: Vec<Option<&[usize]>> = Vec::new();
            for (idx, op) in operators.iter().enumerate() {
                match op {
                    Operator::Filter {
                        predicate,
                        projection,
                    } => {
                        leading_preds.push(Arc::clone(predicate));
                        leading_projs.push(projection.as_deref());
                        start_op = idx + 1;
                    }
                    _ => break,
                }
            }
            let analysis =
                pq.analyze_filter_selectivity(&leading_preds, default_selectivity);
            if analysis.selectivity < 1.0 {
                card = card.scale(analysis.selectivity);
            }
            for (col_idx, dom) in analysis.tightened_domains {
                if let Some(slot) = col_domains.get_mut(col_idx) {
                    *slot = Some(slot.map_or(dom, |prev| prev.min(dom)));
                }
            }
            for proj in leading_projs.into_iter().flatten() {
                if let Ok(next_schema) = cur_schema.project(proj) {
                    let next_schema = Arc::new(next_schema);
                    card = card.project(&cur_schema, &next_schema);
                    cur_schema = next_schema;
                }
                col_domains = proj
                    .iter()
                    .map(|&idx| col_domains.get(idx).copied().flatten())
                    .collect();
            }
            PipelineEstimate {
                cardinality: card,
                selectivity: analysis.selectivity,
                col_domains,
                schema: cur_schema,
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: analysis.used_heuristic,
                has_scalar_subquery_filter: analysis.has_scalar_subquery,
                probe_source_cost: base_source_cost,
            }
        }
        Source::Stage(stage_src) => {
            let spec = &stages[stage_src.stage_id.0];
            PipelineEstimate {
                cardinality: spec.estimate,
                selectivity: 1.0,
                col_domains: spec.col_domains.clone(),
                schema: Arc::clone(&stage_src.schema),
                source_is_stage: true,
                has_nested_join: false,
                is_heuristic_estimate: spec.is_heuristic_estimate,
                has_scalar_subquery_filter: false,
                probe_source_cost: build_cost_bytes(spec.estimate),
            }
        }
        Source::Union(union_src) => {
            let card = union_src
                .branch_estimates
                .iter()
                .copied()
                .fold(EstimatedCardinality::empty(), EstimatedCardinality::add);
            let num_cols = union_src.schema.fields().len();
            let col_domains = if union_src.branch_col_domains.is_empty() {
                vec![None; num_cols]
            } else {
                (0..num_cols)
                    .map(|col_idx| {
                        let mut sum = 0usize;
                        for branch_doms in &union_src.branch_col_domains {
                            let d = branch_doms.get(col_idx).copied().flatten()?;
                            sum = sum.saturating_add(d);
                        }
                        let capped = match card.num_rows.get_value() {
                            Some(&r) => sum.min(r),
                            None => sum,
                        };
                        Some(capped)
                    })
                    .collect()
            };
            PipelineEstimate {
                cardinality: card,
                selectivity: 1.0,
                col_domains,
                schema: Arc::clone(&union_src.schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: card.num_rows.is_exact() != Some(true),
                has_scalar_subquery_filter: false,
                probe_source_cost: build_cost_bytes(card),
            }
        }
    };

    apply_operators_to_estimate(base, &operators[start_op..], stages, default_selectivity)
}

#[cfg(test)]
pub(super) fn estimate_pipeline_cardinality(
    source: &Source,
    operators: &[Operator],
    stages: &[StageSpec],
    default_selectivity: f64,
) -> EstimatedCardinality {
    estimate_pipeline_details(source, operators, stages, default_selectivity).cardinality
}

fn estimate_grouped_aggregate(
    input: &PipelineEstimate,
    group_exprs: &[Arc<dyn PhysicalExpr>],
    grouping_set_count: usize,
    has_empty_grouping_set: bool,
    agg_schema: &SchemaRef,
) -> PipelineEstimate {
    let num_out_cols = agg_schema.fields().len();
    if input.cardinality.is_definitely_empty() {
        return if has_empty_grouping_set {
            let row_bytes = estimate_schema_row_bytes(agg_schema) as usize;
            PipelineEstimate {
                cardinality: EstimatedCardinality {
                    num_rows: Precision::Exact(1),
                    total_byte_size: Precision::Inexact(row_bytes),
                },
                selectivity: 1.0,
                col_domains: vec![Some(1); num_out_cols],
                schema: Arc::clone(agg_schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: false,
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            }
        } else {
            PipelineEstimate {
                cardinality: EstimatedCardinality::empty(),
                selectivity: 0.0,
                col_domains: vec![Some(0); num_out_cols],
                schema: Arc::clone(agg_schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: false,
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            }
        };
    }

    let mult = grouping_set_count.max(1);
    let n_keys = group_exprs.len().max(1);
    let heuristic_ratio = match n_keys {
        1 => 0.20,
        2 => 0.25,
        _ => 0.35,
    };

    // Upper bound on distinct groups from known key column domains (only when
    // every group key maps to a column with a known domain).
    let mut domain_product: Option<u128> = Some(1);
    let mut key_domains: Vec<Option<usize>> = Vec::with_capacity(group_exprs.len());
    for expr in group_exprs {
        let dom = expr
            .downcast_ref::<Column>()
            .and_then(|c| input.col_domains.get(c.index()).copied().flatten());
        key_domains.push(dom);
        match (domain_product, dom) {
            (Some(prod), Some(d)) if d > 0 => {
                domain_product = Some(prod.saturating_mul(d as u128));
            }
            _ => {
                domain_product = None;
            }
        }
    }
    let domain_bound =
        domain_product.map(|p| usize::try_from(p).unwrap_or(usize::MAX).max(1));

    let row_bytes = estimate_schema_row_bytes(agg_schema) as usize;
    let cardinality = if let Some(&in_rows) = input.cardinality.num_rows.get_value() {
        if in_rows == 0 {
            if has_empty_grouping_set {
                EstimatedCardinality {
                    num_rows: Precision::Inexact(1),
                    total_byte_size: Precision::Inexact(row_bytes),
                }
            } else {
                EstimatedCardinality::inexact(0, 0)
            }
        } else {
            let heur = ((in_rows as f64) * heuristic_ratio).round().max(1.0) as usize;
            let base_groups = domain_bound
                .map_or(heur, |d| d.min(heur))
                .max(1)
                .min(in_rows);
            let groups = base_groups
                .saturating_mul(mult)
                .min(in_rows.saturating_mul(mult));
            EstimatedCardinality::inexact(groups, groups.saturating_mul(row_bytes).max(1))
        }
    } else {
        let projected = input.cardinality.project(&input.schema, agg_schema);
        let scaled = projected.scale(heuristic_ratio);
        let total_byte_size = match scaled.total_byte_size.get_value() {
            Some(&b) => Precision::Inexact(b.saturating_mul(mult).max(1)),
            None => Precision::Absent,
        };
        EstimatedCardinality {
            num_rows: Precision::Absent,
            total_byte_size,
        }
    };

    let mut out_domains = vec![None; num_out_cols];
    for (i, dom) in key_domains.into_iter().enumerate() {
        if i < num_out_cols {
            out_domains[i] = match (dom, cardinality.num_rows.get_value()) {
                (Some(d), Some(&g)) => Some(d.min(g)),
                (None, Some(&g)) if n_keys == 1 && mult == 1 => Some(g),
                (d, _) => d,
            };
        }
    }

    PipelineEstimate {
        cardinality,
        selectivity: 1.0,
        col_domains: out_domains,
        schema: Arc::clone(agg_schema),
        source_is_stage: false,
        has_nested_join: false,
        is_heuristic_estimate: true,
        has_scalar_subquery_filter: false,
        probe_source_cost: None,
    }
}

/// Approximate per-row structural memory overhead (hash slot at ~2x load
/// factor, stored hash, collision chain link, and key/row-index metadata) of
/// `HashJoinBuildSink` when comparing build-side memory cost.
const HASH_TABLE_ROW_OVERHEAD_BYTES: usize = 48;

fn build_cost_bytes(est: EstimatedCardinality) -> Option<usize> {
    let payload_bytes = *est.total_byte_size.get_value()?;
    let row_overhead = est
        .num_rows
        .get_value()
        .map_or(0usize, |&r| r.saturating_mul(HASH_TABLE_ROW_OVERHEAD_BYTES));
    Some(payload_bytes.saturating_add(row_overhead))
}

/// Choose the build side of a swappable hash join from bottom-up
/// [`EstimatedCardinality`] estimates and [`SideBuildInfo`] hints.
///
/// Compares estimated hash-table build byte cost (`total_byte_size` plus
/// per-row hash-table overhead when `num_rows` is known) first, breaking ties
/// by `num_rows` (and falling back to `num_rows` if byte sizes are absent).
/// Applies hysteresis before flipping away from the default orientation when
/// the would-be build pipeline already contains nested `HashProbe` operators
/// (avoiding bushy build-inside-build barriers unless the win is large) or
/// when estimates rely on uncertain heuristics (such as unresolved
/// `ScalarSubqueryExpr` bounds or no-NDV join fallbacks).
pub(super) fn choose_build_side(
    left: EstimatedCardinality,
    right: EstimatedCardinality,
    left_info: SideBuildInfo,
    right_info: SideBuildInfo,
) -> BuildSide {
    if left.is_definitely_empty() && !right.is_definitely_empty() {
        return BuildSide::Left;
    }
    if right.is_definitely_empty() && !left.is_definitely_empty() {
        return BuildSide::Right;
    }
    let default_side = if !left_info.is_stage && right_info.is_stage {
        BuildSide::Left
    } else {
        BuildSide::Right
    };

    let should_flip = |cand_card: EstimatedCardinality,
                       cand_cost: usize,
                       cand_info: SideBuildInfo,
                       other_cost: usize,
                       other_info: SideBuildInfo|
     -> bool {
        if cand_cost >= other_cost {
            return false;
        }
        // Do not flip an inexact nested-join pipeline onto build over a flat
        // side whose filter depends on an unresolved scalar subquery: the true
        // runtime selectivity of the scalar subquery is unknown at plan time
        // and keeping it on build lets dynamic filters prune the probe scan.
        if cand_info.has_nested_join
            && !other_info.has_nested_join
            && other_info.has_scalar_subquery_filter
            && cand_card.num_rows.is_exact() != Some(true)
        {
            return false;
        }
        let mut required_factor = 1usize;
        if cand_info.has_nested_join && !other_info.has_nested_join {
            // Placing a join pipeline onto build introduces a bushy build
            // barrier. Require >=2x advantage when the nested pipeline's base
            // probe source is already smaller than `other`; when it would trap
            // a larger base scan `P` inside a nested build over a smaller flat
            // side `O`, scale hysteresis with `P / O` (at least 6x exact NDV /
            // 8x heuristic, capped at 64x) so large fact scans stay on probe
            // for downstream dynamic filters unless the build reduction is
            // overwhelming.
            let traps_larger_source =
                cand_info.probe_source_cost.filter(|&src| src > other_cost);
            required_factor = match traps_larger_source {
                Some(src) => {
                    let base = if cand_info.is_heuristic_estimate {
                        8
                    } else {
                        6
                    };
                    let ratio_penalty =
                        (src / other_cost.max(1)).saturating_mul(2).min(64);
                    base.max(ratio_penalty)
                }
                None => 2,
            };
        } else if cand_info.is_heuristic_estimate || other_info.is_heuristic_estimate {
            required_factor = required_factor.max(2);
        }
        // When flipping an inexact Stage (e.g. grouped aggregate) onto build
        // over a non-stage side, require at least 2x savings so cross-stage
        // dynamic filters can prune or skip the stage scan when sizes are close.
        if cand_info.is_stage
            && !other_info.is_stage
            && cand_card.num_rows.is_exact() != Some(true)
        {
            required_factor = required_factor.max(2);
        }
        if required_factor <= 1 {
            true
        } else {
            other_cost >= cand_cost.saturating_mul(required_factor)
        }
    };

    if let (Some(l_cost), Some(r_cost)) =
        (build_cost_bytes(left), build_cost_bytes(right))
    {
        return match default_side {
            BuildSide::Right => {
                let tie_flip = l_cost == r_cost
                    && !left_info.has_nested_join
                    && !left_info.is_heuristic_estimate
                    && !right_info.is_heuristic_estimate
                    && matches!(
                        (left.num_rows.get_value(), right.num_rows.get_value()),
                        (Some(&lr), Some(&rr)) if lr < rr
                    );
                if should_flip(left, l_cost, left_info, r_cost, right_info) || tie_flip {
                    BuildSide::Left
                } else {
                    BuildSide::Right
                }
            }
            BuildSide::Left => {
                let tie_flip = l_cost == r_cost
                    && !right_info.has_nested_join
                    && !left_info.is_heuristic_estimate
                    && !right_info.is_heuristic_estimate
                    && matches!(
                        (left.num_rows.get_value(), right.num_rows.get_value()),
                        (Some(&lr), Some(&rr)) if rr < lr
                    );
                if should_flip(right, r_cost, right_info, l_cost, left_info) || tie_flip {
                    BuildSide::Right
                } else {
                    BuildSide::Left
                }
            }
        };
    }
    if let (Some(&l_rows), Some(&r_rows)) =
        (left.num_rows.get_value(), right.num_rows.get_value())
    {
        return match default_side {
            BuildSide::Right => {
                if should_flip(left, l_rows, left_info, r_rows, right_info) {
                    BuildSide::Left
                } else {
                    BuildSide::Right
                }
            }
            BuildSide::Left => {
                if should_flip(right, r_rows, right_info, l_rows, left_info) {
                    BuildSide::Right
                } else {
                    BuildSide::Left
                }
            }
        };
    }
    default_side
}

fn map_key_indices_through_ops(
    mut indices: Vec<usize>,
    operators: &[Operator],
) -> Option<Vec<usize>> {
    for op in operators.iter().rev() {
        match op {
            Operator::Filter {
                projection: Some(proj),
                ..
            } => {
                for idx in &mut indices {
                    *idx = *proj.get(*idx)?;
                }
            }
            Operator::Filter {
                projection: None, ..
            } => {}
            Operator::Projection(projector) => {
                let exprs = projector.projection().as_ref();
                for idx in &mut indices {
                    let col = exprs.get(*idx)?.expr.downcast_ref::<Column>()?;
                    *idx = col.index();
                }
            }
            Operator::HashProbe(_) => return None,
        }
    }
    Some(indices)
}

fn map_build_keys_to_source_cols(
    key_exprs: &[Arc<dyn PhysicalExpr>],
    operators: &[Operator],
) -> Option<Vec<usize>> {
    let mut indices = Vec::with_capacity(key_exprs.len());
    for expr in key_exprs {
        let col = expr.downcast_ref::<Column>()?;
        indices.push(col.index());
    }
    map_key_indices_through_ops(indices, operators)
}

fn memory_max_key_multiplicity(
    mem: &MemorySource,
    source_key_indices: &[usize],
    max_allowed: usize,
) -> Option<usize> {
    const MAX_INSPECT_ROWS: usize = 16_384;
    let total_rows: usize = mem.batches.iter().map(RecordBatch::num_rows).sum();
    if total_rows == 0 {
        return Some(0);
    }
    if total_rows > MAX_INSPECT_ROWS || source_key_indices.is_empty() {
        return None;
    }
    let batch_indices: Vec<usize> = match &mem.projection {
        Some(proj) => source_key_indices
            .iter()
            .map(|&idx| proj.get(idx).copied())
            .collect::<Option<Vec<_>>>()?,
        None => source_key_indices.to_vec(),
    };
    let sort_fields: Vec<SortField> = source_key_indices
        .iter()
        .map(|&idx| SortField::new(mem.schema.field(idx).data_type().clone()))
        .collect();
    let converter = RowConverter::new(sort_fields).ok()?;
    let mut counts: HashMap<OwnedRow, usize> = HashMap::new();
    let mut max_mult = 0usize;
    for batch in &mem.batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let cols: Vec<_> = batch_indices
            .iter()
            .map(|&i| Arc::clone(batch.column(i)))
            .collect();
        let rows = converter.convert_columns(&cols).ok()?;
        for row in rows.iter() {
            let c = counts.entry(row.owned()).or_insert(0);
            *c += 1;
            if *c > max_mult {
                max_mult = *c;
                if max_mult > max_allowed {
                    return None;
                }
            }
        }
    }
    Some(max_mult.max(1))
}

fn stage_keys_are_unique(stage: &StageSpec, source_key_indices: &[usize]) -> bool {
    match &stage.pipeline.sink {
        Sink::GroupCount {
            result_operators, ..
        } => map_key_indices_through_ops(source_key_indices.to_vec(), result_operators)
            .is_some_and(|mapped| mapped.contains(&0)),
        Sink::Aggregate {
            sink,
            result_operators,
            ..
        } if sink.is_grouped() => {
            let n_groups = sink.num_output_group_cols();
            map_key_indices_through_ops(source_key_indices.to_vec(), result_operators)
                .is_some_and(|mapped| (0..n_groups).all(|g| mapped.contains(&g)))
        }
        _ => false,
    }
}

/// Estimate `(raw_rows, filter_selectivity)` for a pipeline prefix up to its
/// first `HashProbe`.
#[cfg_attr(not(feature = "parquet"), expect(clippy::unused_async))]
async fn estimate_source_rows_and_selectivity(
    source: &Source,
    leading_filters: &[Arc<dyn PhysicalExpr>],
    stages: &[StageSpec],
    session: &dyn Session,
) -> Option<(f64, f64)> {
    let mut sel = 1.0_f64;
    let raw_rows = match source {
        Source::Memory(mem) => {
            for pred in leading_filters {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            mem.batches.iter().map(RecordBatch::num_rows).sum::<usize>() as f64
        }
        Source::MetadataValues(_) => {
            for pred in leading_filters {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            1.0
        }
        #[cfg(feature = "parquet")]
        Source::Parquet(pq) => {
            if pq.is_empty() {
                return Some((0.0, 0.0));
            }
            let stats = pq.effective_statistics(session).await?;
            let rows = *stats.num_rows.get_value()? as f64;
            let (interval_sel, remaining) =
                pq.analyze_interval_selectivity_inclusive(Some(&stats), leading_filters);
            if let Some(s) = interval_sel {
                sel *= s.clamp(1e-6, 1.0);
            }
            for pred in &remaining {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            rows
        }
        Source::Stage(stage_src) => {
            for pred in leading_filters {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            let stage = stages.get(stage_src.stage_id.0)?;
            if stage.estimate.is_definitely_empty() {
                0.0
            } else if let Some(&rows) = stage.estimate.num_rows.get_value() {
                rows as f64
            } else if let Some(&bytes) = stage.estimate.total_byte_size.get_value()
                && bytes > 0
            {
                let row_w =
                    estimate_schema_row_bytes(&stage.output_schema).max(1) as usize;
                (bytes / row_w).max(1) as f64
            } else {
                return None;
            }
        }
        Source::Union(union_src) => {
            for pred in leading_filters {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            let row_w = estimate_schema_row_bytes(&union_src.schema).max(1) as usize;
            let mut total_rows = 0.0_f64;
            for est in &union_src.branch_estimates {
                if est.is_definitely_empty() {
                    continue;
                }
                if let Some(&rows) = est.num_rows.get_value() {
                    total_rows += rows as f64;
                } else if let Some(&bytes) = est.total_byte_size.get_value()
                    && bytes > 0
                {
                    total_rows += (bytes / row_w).max(1) as f64;
                } else {
                    return None;
                }
            }
            total_rows
        }
    };
    #[cfg(not(feature = "parquet"))]
    let _ = session;
    Some((raw_rows, sel.clamp(1e-6, 1.0)))
}

/// Estimate `(filtered_build_rows, build_selectivity, per_key_fanout)` for an
/// equi-join build pipeline. When `require_exact_fanout` is true (Open-join
/// CSE), returns `None` if fan-out cannot be reliably bounded; when false
/// (input-selectivity estimation for Blocking `Aggregate` CSE), skips
/// planning-time key-column scans and assumes 1:1 fan-out.
async fn estimate_equijoin_build_fanout(
    build_pipeline: &Pipeline,
    build_sink: &HashJoinBuildSink,
    stages: &[StageSpec],
    session: &dyn Session,
    require_exact_fanout: bool,
) -> Option<(f64, f64, f64)> {
    let key_exprs = build_sink.key_exprs();
    if key_exprs.is_empty() {
        return None;
    }
    let source_key_indices = if require_exact_fanout {
        Some(map_build_keys_to_source_cols(
            key_exprs,
            &build_pipeline.operators,
        )?)
    } else {
        None
    };
    if !require_exact_fanout
        && build_pipeline
            .operators
            .iter()
            .any(|op| matches!(op, Operator::HashProbe(_)))
    {
        let (est_bytes, eff_sel) = estimate_open_cse_materialization_async(
            &build_pipeline.source,
            &build_pipeline.operators,
            build_pipeline.source.schema(),
            stages,
            session,
            false,
        )
        .await?;
        let row_bytes =
            estimate_schema_row_bytes(build_pipeline.source.schema()).max(1) as f64;
        let est_rows = (est_bytes as f64) / row_bytes;
        return Some((est_rows, eff_sel.clamp(1e-6, 1.0), 1.0));
    }

    let leading_filters: Vec<Arc<dyn PhysicalExpr>> = build_pipeline
        .operators
        .iter()
        .filter_map(|op| match op {
            Operator::Filter { predicate, .. } => Some(Arc::clone(predicate)),
            _ => None,
        })
        .collect();

    match &build_pipeline.source {
        Source::MetadataValues(_) => Some((1.0, 1.0, 1.0)),
        Source::Memory(mem) => {
            let (raw_rows, sel) = estimate_source_rows_and_selectivity(
                &build_pipeline.source,
                &leading_filters,
                stages,
                session,
            )
            .await?;
            if raw_rows == 0.0 {
                return Some((0.0, 0.0, 0.0));
            }
            let per_key_fanout = if let Some(ref key_indices) = source_key_indices {
                let max_mult = memory_max_key_multiplicity(
                    mem,
                    key_indices,
                    CSE_MAX_OPEN_JOIN_KEY_MULTIPLICITY,
                )?;
                (max_mult as f64).max(1.0)
            } else {
                1.0
            };
            Some((raw_rows * sel, sel, per_key_fanout))
        }
        #[cfg(feature = "parquet")]
        Source::Parquet(pq) => {
            if pq.is_empty() {
                return Some((0.0, 0.0, 0.0));
            }
            let stats = pq.effective_statistics(session).await?;
            let raw_rows = *stats.num_rows.get_value()? as f64;
            if raw_rows == 0.0 {
                return Some((0.0, 0.0, 0.0));
            }
            let mut sel = 1.0_f64;
            let (interval_sel, remaining) =
                pq.analyze_interval_selectivity_inclusive(Some(&stats), &leading_filters);
            if let Some(s) = interval_sel {
                sel *= s.clamp(1e-6, 1.0);
            }
            for pred in &remaining {
                for c in split_conjunction(pred) {
                    sel *= estimate_non_interval_conjunct_selectivity(c);
                }
            }
            sel = sel.clamp(1e-6, 1.0);
            let per_key_fanout = if let Some(ref key_indices) = source_key_indices {
                let key_names: Vec<&str> = key_indices
                    .iter()
                    .map(|&idx| pq.schema.field(idx).name().as_str())
                    .collect();
                let max_mult = pq
                    .bound_key_max_multiplicity(
                        session,
                        &stats,
                        &key_names,
                        CSE_MAX_OPEN_JOIN_KEY_MULTIPLICITY,
                    )
                    .await?;
                (max_mult as f64).max(1.0)
            } else {
                1.0
            };
            Some((raw_rows * sel, sel, per_key_fanout))
        }
        Source::Stage(stage_src) => {
            let stage = stages.get(stage_src.stage_id.0)?;
            if let Some(ref key_indices) = source_key_indices
                && !stage_keys_are_unique(stage, key_indices)
            {
                return None;
            }
            let (raw_rows, sel) = estimate_source_rows_and_selectivity(
                &build_pipeline.source,
                &leading_filters,
                stages,
                session,
            )
            .await?;
            Some((raw_rows * sel, sel, 1.0))
        }
        Source::Union(_) => {
            if require_exact_fanout {
                return None;
            }
            let (raw_rows, sel) = estimate_source_rows_and_selectivity(
                &build_pipeline.source,
                &leading_filters,
                stages,
                session,
            )
            .await?;
            Some((raw_rows * sel, sel, 1.0))
        }
    }
}

/// Estimate `(materialized_output_bytes, effective_selectivity)` for an open
/// pipeline (accounting for join fan-out on equi-joins and rejecting CROSS JOINs
/// and unbounded many-to-many joins when `require_exact_fanout` is true).
fn estimate_open_cse_materialization_async<'a>(
    source: &'a Source,
    operators: &'a [Operator],
    output_schema: &'a SchemaRef,
    stages: &'a [StageSpec],
    session: &'a dyn Session,
    require_exact_fanout: bool,
) -> BoxFuture<'a, Option<(u64, f64)>> {
    Box::pin(async move {
        let mut leading_filters: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        let mut first_join_idx = operators.len();
        for (idx, op) in operators.iter().enumerate() {
            match op {
                Operator::Filter { predicate, .. } => {
                    leading_filters.push(Arc::clone(predicate));
                }
                Operator::HashProbe(_) => {
                    first_join_idx = idx;
                    break;
                }
                Operator::Projection(_) => {}
            }
        }

        let (base_rows, probe_sel) = estimate_source_rows_and_selectivity(
            source,
            &leading_filters,
            stages,
            session,
        )
        .await?;
        if base_rows == 0.0 {
            return Some((0, 0.0));
        }

        let mut est_rows = base_rows * probe_sel;
        let mut eff_sel = probe_sel;

        for op in &operators[first_join_idx..] {
            match op {
                Operator::Filter { predicate, .. } => {
                    for c in split_conjunction(predicate) {
                        let s = estimate_non_interval_conjunct_selectivity(c);
                        est_rows *= s;
                        eff_sel *= s;
                    }
                }
                Operator::Projection(_) => {}
                Operator::HashProbe(probe) => match probe.kind {
                    ProbeJoinKind::Cross => return None,
                    ProbeJoinKind::ProbeSemi => {
                        let (_, build_sel) = estimate_open_cse_materialization_async(
                            &probe.build_pipeline.source,
                            &probe.build_pipeline.operators,
                            probe.build_pipeline.source.schema(),
                            stages,
                            session,
                            false,
                        )
                        .await?;
                        let s = build_sel.clamp(1e-6, 1.0);
                        est_rows *= s;
                        eff_sel *= s;
                    }
                    ProbeJoinKind::ProbeAnti { .. } | ProbeJoinKind::ProbeMark { .. } => {
                    }
                    ProbeJoinKind::BuildSemi
                    | ProbeJoinKind::BuildAnti
                    | ProbeJoinKind::BuildMark => {
                        let (build_bytes, build_sel) =
                            estimate_open_cse_materialization_async(
                                &probe.build_pipeline.source,
                                &probe.build_pipeline.operators,
                                probe.build_pipeline.source.schema(),
                                stages,
                                session,
                                false,
                            )
                            .await?;
                        let build_row_w = estimate_schema_row_bytes(
                            probe.build_pipeline.source.schema(),
                        ) as f64;
                        let build_rows = (build_bytes as f64) / build_row_w.max(1.0);
                        est_rows = est_rows.min(build_rows);
                        eff_sel = (est_rows / base_rows).min(build_sel.clamp(1e-6, 1.0));
                    }
                    ProbeJoinKind::Inner
                    | ProbeJoinKind::ProbeOuter
                    | ProbeJoinKind::BuildOuter
                    | ProbeJoinKind::FullOuter => {
                        let Sink::HashJoinBuild(build_sink) = &probe.build_pipeline.sink
                        else {
                            return None;
                        };
                        let (build_rows_after_filter, build_sel, per_key_fanout) =
                            estimate_equijoin_build_fanout(
                                &probe.build_pipeline,
                                build_sink,
                                stages,
                                session,
                                require_exact_fanout,
                            )
                            .await?;
                        let join_factor = build_sel * per_key_fanout;
                        match probe.kind {
                            ProbeJoinKind::Inner => {
                                est_rows *= join_factor;
                                eff_sel *= join_factor;
                            }
                            ProbeJoinKind::ProbeOuter => {
                                let factor = join_factor.max(1.0);
                                est_rows *= factor;
                                eff_sel *= factor;
                            }
                            ProbeJoinKind::BuildOuter => {
                                est_rows =
                                    est_rows * join_factor + build_rows_after_filter;
                                eff_sel = est_rows / base_rows;
                            }
                            ProbeJoinKind::FullOuter => {
                                est_rows = est_rows * join_factor.max(1.0)
                                    + build_rows_after_filter;
                                eff_sel = est_rows / base_rows;
                            }
                            _ => unreachable!(),
                        }
                    }
                },
            }
        }

        let row_bytes = estimate_schema_row_bytes(output_schema) as f64;
        let est_bytes_f = (est_rows * row_bytes).round();
        let est_bytes = if !est_bytes_f.is_finite() || est_bytes_f >= u64::MAX as f64 {
            u64::MAX
        } else {
            est_bytes_f.max(0.0) as u64
        };
        Some((est_bytes, eff_sel.max(1e-6)))
    })
}

impl<'plan> DagBuilder<'_, 'plan> {
    async fn estimate_cse_materialization(
        &self,
        node: &LoweredNode,
    ) -> Option<(u64, f64)> {
        match node {
            LoweredNode::Open(open) => {
                estimate_open_cse_materialization_async(
                    &open.source,
                    &open.operators,
                    &open.schema,
                    &self.stages,
                    self.session,
                    true,
                )
                .await
            }
            LoweredNode::Blocking(blocking) => {
                if matches!(blocking.sink, Sink::Count { .. })
                    || matches!(&blocking.sink, Sink::Aggregate { sink, .. } if !sink.is_grouped())
                {
                    return Some((64, 0.0));
                }
                estimate_open_cse_materialization_async(
                    &blocking.source,
                    &blocking.operators,
                    blocking.source.schema(),
                    &self.stages,
                    self.session,
                    false,
                )
                .await
            }
        }
    }

    /// Decide whether to share `node` as a CSE stage. Returns `None` to reject
    /// sharing, or `Some(spill_budget_bytes)` to admit sharing (with an optional
    /// runtime spill threshold applied regardless of memory pool type).
    async fn should_share_cse_node(
        &self,
        node: &LoweredNode,
        occ: &CseOccurrence<'_>,
    ) -> Option<Option<usize>> {
        let finite_pool_cap = match self.session.runtime_env().memory_pool.memory_limit()
        {
            MemoryLimit::Finite(limit) => Some((limit as u64) / 4),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        };

        let widened_to_unfiltered = matches!(
            occ.kind,
            CseKind::FilterFactored {
                widened_to_unfiltered: true,
                ..
            }
        );

        match node {
            LoweredNode::Open(_) => {
                // Never materialize an Open (non-blocking) filter-factored
                // subplan widened to unfiltered (would materialize 100% of a
                // streaming pipeline to save a filtered branch).
                if widened_to_unfiltered {
                    return None;
                }
                // Non-blocking joins materialize into `MorselStageOutput`
                // (spill-backed when tmp files are enabled); require a known
                // estimated size, respect finite pool limits, and attach a
                // runtime spill budget based on the admitted estimate so
                // underestimated fan-out spills even under an unbounded pool.
                let (est_bytes, sel) = self.estimate_cse_materialization(node).await?;
                if let Some(pool_cap) = finite_pool_cap
                    && est_bytes > pool_cap
                {
                    return None;
                }
                let admitted_cap = if !occ.any_under_filtered_outer_join {
                    if est_bytes > CSE_MAX_OPEN_NO_OUTER_FILTER_BYTES {
                        return None;
                    }
                    CSE_MAX_OPEN_NO_OUTER_FILTER_BYTES
                } else {
                    if sel > CSE_MAX_SELECTIVITY_UNDER_FILTERED_JOIN {
                        return None;
                    }
                    let saved = occ.consumer_count.saturating_sub(1).max(1) as u64;
                    let max_bytes = CSE_PER_SAVED_CONSUMER_BYTES
                        .saturating_mul(saved)
                        .min(CSE_MAX_UNDER_FILTERED_JOIN_BYTES);
                    if est_bytes > max_bytes {
                        return None;
                    }
                    max_bytes
                };
                let budget_u64 =
                    admitted_cap.saturating_mul(CSE_OPEN_SPILL_BUDGET_MULTIPLIER);
                let spill_budget = usize::try_from(budget_u64).unwrap_or(usize::MAX);
                Some(Some(spill_budget))
            }
            LoweredNode::Blocking(_) => {
                if !occ.any_under_filtered_outer_join {
                    return Some(None);
                }
                let is_filter_factored =
                    matches!(occ.kind, CseKind::FilterFactored { .. });
                if is_filter_factored {
                    // Unlike exact Structural CSE (where an unjoined consumer
                    // already scans 100% of the identical subplan), a
                    // filter-factored subplan widens `P_1 OR ... OR P_k`. If
                    // only a subset of consumers sit under filtered outer joins,
                    // outer dynamic join filters cannot bind universally and
                    // sharing would destroy dynamic-filter pruning on the
                    // outer-joined consumers.
                    if !occ.all_under_filtered_outer_join || widened_to_unfiltered {
                        return None;
                    }
                    let (est_bytes, sel) =
                        self.estimate_cse_materialization(node).await?;
                    let saved = occ.consumer_count.saturating_sub(1).max(1) as u64;
                    let max_bytes = CSE_PER_SAVED_CONSUMER_BYTES
                        .saturating_mul(saved)
                        .min(CSE_MAX_UNDER_FILTERED_JOIN_BYTES);
                    return (sel <= CSE_MAX_SELECTIVITY_UNDER_FILTERED_JOIN
                        && est_bytes <= max_bytes)
                        .then_some(None);
                }
                // Structural CSE: when at least one consumer of a blocking
                // stage is unfiltered (e.g. TPC-DS Q1/Q30/Q81 `AVG` subquery),
                // that consumer already scans and materializes 100% of the
                // blocking result, so sharing never increases bytes scanned or
                // peak memory.
                if !occ.all_under_filtered_outer_join {
                    return Some(None);
                }
                let (est_bytes, sel) = self.estimate_cse_materialization(node).await?;
                if est_bytes <= CSE_TINY_BLOCKING_BYTES {
                    return Some(None);
                }
                let saved = occ.consumer_count.saturating_sub(1).max(1) as u64;
                let max_bytes = CSE_PER_SAVED_CONSUMER_BYTES
                    .saturating_mul(saved)
                    .min(CSE_MAX_UNDER_FILTERED_JOIN_BYTES);
                (sel <= CSE_MAX_SELECTIVITY_UNDER_FILTERED_JOIN && est_bytes <= max_bytes)
                    .then_some(None)
            }
        }
    }

    /// Cost, projection-bloat, RG-pruning, and memory guard for multi-consumer
    /// shared table scans. Returns `Some(Some(spill_budget))` to admit sharing,
    /// or `None` to reject and let each scan stream independently.
    async fn should_share_scan_node(
        &self,
        node: &LoweredNode,
        occ: &CseOccurrence<'_>,
        branch_specs: &[SharedScanBranchSpec],
        is_mem_table: bool,
    ) -> Option<Option<usize>> {
        let LoweredNode::Open(open) = node else {
            return None;
        };
        #[cfg(not(feature = "parquet"))]
        let _ = is_mem_table;
        let (est_bytes, _sel) = self.estimate_cse_materialization(node).await?;
        let finite_pool_cap = match self.session.runtime_env().memory_pool.memory_limit()
        {
            MemoryLimit::Finite(limit) => Some((limit as u64) / 4),
            MemoryLimit::Infinite | MemoryLimit::Unknown => None,
        };
        if let Some(pool_cap) = finite_pool_cap
            && est_bytes > pool_cap
        {
            return None;
        }
        let saved = occ.consumer_count.saturating_sub(1).max(1) as u64;
        let admitted_cap = CSE_SHARED_SCAN_PER_SAVED_CONSUMER_BYTES
            .saturating_mul(saved)
            .min(CSE_SHARED_SCAN_MAX_BYTES);
        if est_bytes > admitted_cap {
            return None;
        }

        let union_row_bytes = estimate_schema_row_bytes(&open.schema).max(1) as f64;
        match &open.source {
            #[cfg(feature = "parquet")]
            Source::Parquet(pq) if !is_mem_table => {
                let file_schema = Arc::clone(pq.file_schema());
                let full_df = DFSchema::try_from(Arc::clone(&file_schema)).ok()?;
                let mut preds: Vec<Option<Arc<dyn PhysicalExpr>>> =
                    Vec::with_capacity(branch_specs.len() + 1);
                for spec in branch_specs {
                    let phys = spec.predicate.as_ref().and_then(|canon| {
                        let resolved = resolve_canon_expr_to_dfschema(canon, &full_df)?;
                        create_physical_expr(
                            &resolved,
                            &full_df,
                            self.session.execution_props(),
                            &self.planning_ctx,
                        )
                        .ok()
                    });
                    preds.push(phys);
                }
                let shared_filters: Vec<Arc<dyn PhysicalExpr>> = open
                    .operators
                    .iter()
                    .filter_map(|op| match op {
                        Operator::Filter { predicate, .. } => Some(Arc::clone(predicate)),
                        _ => None,
                    })
                    .collect();
                let shared_pred = if shared_filters.is_empty() {
                    None
                } else {
                    Some(datafusion_physical_expr::conjunction(shared_filters))
                };
                preds.push(shared_pred);

                if let Some((total_rows, rg_rows)) = pq
                    .estimate_pruned_row_group_rows(self.session, &preds)
                    .await
                {
                    if total_rows > 0 {
                        let shared_rg_rows = *rg_rows.last()? as f64;
                        let shared_io = shared_rg_rows.max(1.0) * union_row_bytes;
                        let unshared_io: f64 = branch_specs
                            .iter()
                            .zip(rg_rows.iter())
                            .map(|(spec, &rows)| {
                                (rows as f64)
                                    * (estimate_projected_row_bytes(
                                        &file_schema,
                                        &spec.projection,
                                    ) as f64)
                            })
                            .sum();
                        if unshared_io < CSE_SHARED_SCAN_MIN_IO_SAVINGS_RATIO * shared_io
                        {
                            return None;
                        }
                    }
                } else {
                    let unshared_width: f64 = branch_specs
                        .iter()
                        .map(|spec| {
                            estimate_projected_row_bytes(&file_schema, &spec.projection)
                                as f64
                        })
                        .sum();
                    if unshared_width
                        < CSE_SHARED_SCAN_MIN_IO_SAVINGS_RATIO * union_row_bytes
                    {
                        return None;
                    }
                }
            }
            Source::Memory(_) => {
                let LogicalPlan::TableScan(rep_scan) = occ.representative else {
                    return None;
                };
                let full_schema = rep_scan.source.schema();
                let unshared_width: f64 = branch_specs
                    .iter()
                    .map(|spec| {
                        estimate_projected_row_bytes(&full_schema, &spec.projection)
                            as f64
                    })
                    .sum();
                if unshared_width < CSE_SHARED_SCAN_MIN_IO_SAVINGS_RATIO * union_row_bytes
                {
                    return None;
                }
            }
            _ => return None,
        }

        let budget_u64 = admitted_cap.saturating_mul(CSE_OPEN_SPILL_BUDGET_MULTIPLIER);
        let spill_budget = usize::try_from(budget_u64).unwrap_or(usize::MAX);
        Some(Some(spill_budget))
    }
    fn ensure_expr_scalar_subqueries<'b>(
        &'b mut self,
        expr: &'b Expr,
    ) -> BoxFuture<'b, Result<std::result::Result<(), String>>> {
        Box::pin(async move {
            let mut subqueries = Vec::new();
            let mut correlated = false;
            expr.apply(|e| {
                if let Expr::ScalarSubquery(sq) = e {
                    if !sq.outer_ref_columns.is_empty() {
                        correlated = true;
                        return Ok(TreeNodeRecursion::Stop);
                    }
                    subqueries.push(sq.clone());
                }
                Ok(TreeNodeRecursion::Continue)
            })?;
            if correlated {
                return Ok(Err(
                    "correlated scalar subquery is not supported in native morsels"
                        .into(),
                ));
            }
            for sq in subqueries {
                let Some(idx) = self.planning_ctx.index_of(&sq) else {
                    return internal_err!(
                        "Morsel planner missing SubqueryIndex for scalar subquery"
                    );
                };
                if idx.as_usize() >= self.lowered_subqueries.len() {
                    self.lowered_subqueries.resize(idx.as_usize() + 1, false);
                }
                if self.lowered_subqueries[idx.as_usize()] {
                    continue;
                }
                if sq.subquery.schema().fields().len() != 1 {
                    return Ok(Err(format!(
                        "scalar subquery must return 1 column, got {}",
                        sq.subquery.schema().fields().len()
                    )));
                }
                let lowered = match self.lower_node(&sq.subquery, false).await? {
                    Ok(node) => node,
                    Err(reason) => return Ok(Err(reason)),
                };
                let binding = self.seal_into_stage(
                    lowered,
                    Some(format!("scalar_sq_{}", idx.as_usize())),
                )?;
                if binding.schema.fields().len() != 1 {
                    return internal_err!(
                        "Morsel scalar subquery stage produced {} columns",
                        binding.schema.fields().len()
                    );
                }
                let data_type = binding.schema.field(0).data_type().clone();
                self.lowered_subqueries[idx.as_usize()] = true;
                self.scalar_subquery_specs.push(ScalarSubquerySpec {
                    stage_id: binding.stage_id,
                    index: idx,
                    data_type,
                });
            }
            Ok(Ok(()))
        })
    }

    fn lower_cse_occurrence<'b>(
        &'b mut self,
        node: &'b LogicalPlan,
        node_ptr: usize,
        occ: CseOccurrence<'plan>,
        post_nodes: Vec<&'b LogicalPlan>,
    ) -> BoxFuture<'b, Result<std::result::Result<LoweredNode, String>>> {
        Box::pin(async move {
            match occ.kind.clone() {
                CseKind::Structural { col_mapping } => {
                    let binding = if let Some(existing) =
                        self.cse_stages.get(&occ.group_id).cloned()
                    {
                        existing
                    } else {
                        let stages_before = self.stages.len();
                        let sq_before = self.scalar_subquery_specs.len();
                        let prev_bypass = self.bypass_cse_ptr.replace(node_ptr);
                        let lowered_res = self.lower_node(node, false).await?;
                        self.bypass_cse_ptr = prev_bypass;
                        let lowered_node = match lowered_res {
                            Ok(n) => n,
                            Err(reason) => return Ok(Err(reason)),
                        };

                        let Some(mut spill_budget) =
                            self.should_share_cse_node(&lowered_node, &occ).await
                        else {
                            self.rejected_cse_groups.insert(occ.group_id);
                            return self.apply_post_nodes(lowered_node, post_nodes).await;
                        };

                        let rep_node = if std::ptr::eq(node, occ.representative) {
                            lowered_node
                        } else if self.stages.len() == stages_before
                            && self.scalar_subquery_specs.len() == sq_before
                        {
                            let prev_bypass = self
                                .bypass_cse_ptr
                                .replace(std::ptr::from_ref(occ.representative).addr());
                            let rep_res =
                                self.lower_node(occ.representative, false).await?;
                            self.bypass_cse_ptr = prev_bypass;
                            let candidate = match rep_res {
                                Ok(n) => n,
                                Err(reason) => return Ok(Err(reason)),
                            };
                            let Some(rep_budget) =
                                self.should_share_cse_node(&candidate, &occ).await
                            else {
                                self.rejected_cse_groups.insert(occ.group_id);
                                return self
                                    .apply_post_nodes(lowered_node, post_nodes)
                                    .await;
                            };
                            spill_budget = rep_budget;
                            candidate
                        } else {
                            self.rejected_cse_groups.insert(occ.group_id);
                            return self.apply_post_nodes(lowered_node, post_nodes).await;
                        };
                        let sealed = self.seal_into_stage_with_budget(
                            rep_node,
                            Some(format!("cse_{}", occ.group_id)),
                            spill_budget,
                        )?;
                        self.cse_stages.insert(occ.group_id, sealed.clone());
                        sealed
                    };

                    let source = Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    });
                    let mut operators = Vec::new();
                    let mut out_schema = Arc::clone(&binding.schema);
                    let target_arrow = node.schema().as_arrow();
                    let rep_arrow = occ.representative.schema().as_arrow();
                    if let Some(indices) = col_mapping {
                        let expressions: ProjectionExprs = indices
                            .iter()
                            .enumerate()
                            .map(|(out_idx, &src_idx)| {
                                let src_field = binding.schema.field(src_idx);
                                let dst_field = target_arrow.field(out_idx);
                                ProjectionExpr {
                                    expr: Arc::new(Column::new(
                                        src_field.name(),
                                        src_idx,
                                    )),
                                    alias: dst_field.name().clone(),
                                }
                            })
                            .collect();
                        let projector = expressions.make_projector_with_schema_metadata(
                            &binding.schema,
                            target_arrow,
                        )?;
                        out_schema = Arc::clone(projector.output_schema());
                        operators.push(Operator::Projection(projector));
                    } else if target_arrow != rep_arrow
                        && target_arrow.fields().len() == binding.schema.fields().len()
                    {
                        let expressions: ProjectionExprs = binding
                            .schema
                            .fields()
                            .iter()
                            .enumerate()
                            .map(|(idx, src_field)| {
                                let dst_field = target_arrow.field(idx);
                                ProjectionExpr {
                                    expr: Arc::new(Column::new(src_field.name(), idx)),
                                    alias: dst_field.name().clone(),
                                }
                            })
                            .collect();
                        let projector = expressions.make_projector_with_schema_metadata(
                            &binding.schema,
                            target_arrow,
                        )?;
                        out_schema = Arc::clone(projector.output_schema());
                        operators.push(Operator::Projection(projector));
                    }
                    let ordering =
                        project_ordering(&binding.schema, binding.ordering, &operators)?;
                    let base = LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema: out_schema,
                        ordering,
                    }));
                    return self.apply_post_nodes(base, post_nodes).await;
                }
                CseKind::FilterFactored {
                    shared_plan,
                    residual_filter,
                    ..
                } => {
                    let binding = if let Some(existing) =
                        self.cse_stages.get(&occ.group_id).cloned()
                    {
                        existing
                    } else {
                        let stages_before = self.stages.len();
                        let sq_before = self.scalar_subquery_specs.len();
                        let cse_before = self.cse_stages.len();
                        let candidate_res =
                            self.lower_node(shared_plan.as_ref(), false).await?;
                        let candidate = match candidate_res {
                            Ok(n) => n,
                            Err(reason) => return Ok(Err(reason)),
                        };
                        match self.should_share_cse_node(&candidate, &occ).await {
                            Some(spill_budget) => {
                                let sealed = self.seal_into_stage_with_budget(
                                    candidate,
                                    Some(format!("cse_{}", occ.group_id)),
                                    spill_budget,
                                )?;
                                self.cse_stages.insert(occ.group_id, sealed.clone());
                                sealed
                            }
                            None => {
                                self.rejected_cse_groups.insert(occ.group_id);
                                if self.scalar_subquery_specs.len() == sq_before
                                    && self.cse_stages.len() == cse_before
                                {
                                    self.stages.truncate(stages_before);
                                    let prev_bypass =
                                        self.bypass_cse_ptr.replace(node_ptr);
                                    let fallback_res =
                                        self.lower_node(node, false).await?;
                                    self.bypass_cse_ptr = prev_bypass;
                                    let fallback = match fallback_res {
                                        Ok(n) => n,
                                        Err(reason) => return Ok(Err(reason)),
                                    };
                                    return self
                                        .apply_post_nodes(fallback, post_nodes)
                                        .await;
                                }
                                let sealed = self.seal_into_stage_with_budget(
                                    candidate,
                                    Some(format!("cse_{}", occ.group_id)),
                                    None,
                                )?;
                                self.cse_stages.insert(occ.group_id, sealed.clone());
                                sealed
                            }
                        }
                    };

                    let source = Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    });
                    let mut operators = Vec::new();
                    let mut out_schema = Arc::clone(&binding.schema);

                    if let Some(ref canon_pred) = residual_filter {
                        let shared_df = shared_plan.schema();
                        let Some(resolved) =
                            resolve_canon_expr_to_dfschema(canon_pred, shared_df)
                        else {
                            return internal_err!(
                                "failed to resolve filter-factored residual predicate"
                            );
                        };
                        let predicate = create_physical_expr(
                            &resolved,
                            shared_df,
                            self.session.execution_props(),
                            &self.planning_ctx,
                        )?;
                        operators.push(Operator::Filter {
                            predicate,
                            projection: None,
                        });
                    }

                    let target_arrow = node.schema().as_arrow();
                    if target_arrow != binding.schema.as_ref()
                        && target_arrow.fields().len() == binding.schema.fields().len()
                    {
                        let expressions: ProjectionExprs = binding
                            .schema
                            .fields()
                            .iter()
                            .enumerate()
                            .map(|(idx, src_field)| {
                                let dst_field = target_arrow.field(idx);
                                ProjectionExpr {
                                    expr: Arc::new(Column::new(src_field.name(), idx)),
                                    alias: dst_field.name().clone(),
                                }
                            })
                            .collect();
                        let projector = expressions.make_projector_with_schema_metadata(
                            &binding.schema,
                            target_arrow,
                        )?;
                        out_schema = Arc::clone(projector.output_schema());
                        operators.push(Operator::Projection(projector));
                    }

                    let ordering =
                        project_ordering(&binding.schema, binding.ordering, &operators)?;
                    let base = LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema: out_schema,
                        ordering,
                    }));
                    return self.apply_post_nodes(base, post_nodes).await;
                }
                CseKind::SharedScan {
                    shared_scan_plan,
                    col_mapping,
                    branch_specs,
                    redundant_filter_ptrs,
                    is_mem_table,
                } => {
                    let binding = if let Some(existing) =
                        self.cse_stages.get(&occ.group_id).cloned()
                    {
                        existing
                    } else {
                        let candidate_res =
                            self.lower_node(shared_scan_plan.as_ref(), false).await?;
                        let candidate = match candidate_res {
                            Ok(n) => n,
                            Err(reason) => return Ok(Err(reason)),
                        };
                        let Some(spill_budget) = self
                            .should_share_scan_node(
                                &candidate,
                                &occ,
                                &branch_specs,
                                is_mem_table,
                            )
                            .await
                        else {
                            self.rejected_cse_groups.insert(occ.group_id);
                            let prev_bypass = self.bypass_cse_ptr.replace(node_ptr);
                            let fallback_res = self.lower_node(node, false).await?;
                            self.bypass_cse_ptr = prev_bypass;
                            let fallback = match fallback_res {
                                Ok(n) => n,
                                Err(reason) => return Ok(Err(reason)),
                            };
                            return self.apply_post_nodes(fallback, post_nodes).await;
                        };
                        let sealed = self.seal_into_stage_with_budget(
                            candidate,
                            Some(format!("cse_scan_{}", occ.group_id)),
                            spill_budget,
                        )?;
                        self.cse_stages.insert(occ.group_id, sealed.clone());
                        sealed
                    };

                    let source = Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    });
                    let mut operators = Vec::new();
                    let mut out_schema = Arc::clone(&binding.schema);
                    let target_arrow = node.schema().as_arrow();
                    let is_identity = col_mapping.len() == binding.schema.fields().len()
                        && col_mapping.iter().enumerate().all(|(i, &src)| i == src)
                        && target_arrow == binding.schema.as_ref();
                    if !is_identity {
                        let expressions: ProjectionExprs = col_mapping
                            .iter()
                            .enumerate()
                            .map(|(out_idx, &src_idx)| {
                                let src_field = binding.schema.field(src_idx);
                                let dst_field = target_arrow.field(out_idx);
                                ProjectionExpr {
                                    expr: Arc::new(Column::new(
                                        src_field.name(),
                                        src_idx,
                                    )),
                                    alias: dst_field.name().clone(),
                                }
                            })
                            .collect();
                        let projector = expressions.make_projector_with_schema_metadata(
                            &binding.schema,
                            target_arrow,
                        )?;
                        out_schema = Arc::clone(projector.output_schema());
                        operators.push(Operator::Projection(projector));
                    }
                    let ordering =
                        project_ordering(&binding.schema, binding.ordering, &operators)?;
                    let base = LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema: out_schema,
                        ordering,
                    }));
                    let remaining_post: Vec<&LogicalPlan> =
                        if redundant_filter_ptrs.is_empty() {
                            post_nodes
                        } else {
                            post_nodes
                                .into_iter()
                                .filter(|p| {
                                    !redundant_filter_ptrs
                                        .contains(&std::ptr::from_ref(*p).addr())
                                })
                                .collect()
                        };
                    return self.apply_post_nodes(base, remaining_post).await;
                }
            }
        })
    }

    fn lower_node<'b>(
        &'b mut self,
        plan: &'b LogicalPlan,
        count_only: bool,
    ) -> BoxFuture<'b, Result<std::result::Result<LoweredNode, String>>> {
        Box::pin(async move {
            let mut post_nodes: Vec<&'b LogicalPlan> = Vec::new();
            let mut node = plan;
            loop {
                let node_ptr = std::ptr::from_ref(node).addr();
                if self.bypass_cse_ptr != Some(node_ptr)
                    && let Some(occ) = self.cse_plan.lookup(node).cloned()
                    && !self.rejected_cse_groups.contains(&occ.group_id)
                {
                    return self
                        .lower_cse_occurrence(node, node_ptr, occ, post_nodes)
                        .await;
                }

                match node {
                    LogicalPlan::SubqueryAlias(alias) => {
                        node = &alias.input;
                    }
                    LogicalPlan::Filter(filter) => {
                        if !supported_expr(&filter.predicate)? {
                            return Ok(Err(format!(
                                "unsupported filter predicate: {}",
                                filter.predicate
                            )));
                        }
                        post_nodes.push(node);
                        node = &filter.input;
                    }
                    LogicalPlan::Projection(projection) => {
                        for expr in &projection.expr {
                            if !supported_expr(expr)? {
                                return Ok(Err(format!(
                                    "unsupported projection expression: {expr}"
                                )));
                            }
                        }
                        post_nodes.push(node);
                        node = &projection.input;
                    }
                    _ => break,
                }
            }

            match node {
                LogicalPlan::TableScan(scan) => {
                    if scan.fetch.is_some() || scan.skip.is_some() {
                        let skip = scan.skip.unwrap_or(0);
                        let fetch = scan.fetch;
                        let mut open =
                            match self.lower_scan_open(scan, Vec::new()).await? {
                                Ok(v) => v,
                                Err(reason) => return Ok(Err(reason)),
                            };
                        self.optimize_open_pipeline(
                            &mut open,
                            OpenOptimizeHint::default(),
                        )?;
                        return self
                            .finish_limit_plan(open, skip, fetch, post_nodes)
                            .await;
                    }
                    let open = match self.lower_scan_open(scan, post_nodes).await? {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    Ok(Ok(LoweredNode::Open(Box::new(open))))
                }
                LogicalPlan::EmptyRelation(empty) => {
                    let source = self.lower_empty_relation(empty)?;
                    let (operators, schema) = match self
                        .lower_operators(post_nodes, Arc::clone(source.schema()))
                        .await?
                    {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    Ok(Ok(LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema,
                        ordering: None,
                    }))))
                }
                LogicalPlan::Values(values) => {
                    let source = match self.lower_values(values)? {
                        Ok(s) => s,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    let (operators, schema) = match self
                        .lower_operators(post_nodes, Arc::clone(source.schema()))
                        .await?
                    {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    Ok(Ok(LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema,
                        ordering: None,
                    }))))
                }
                LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) => {
                    let cont_count_only = count_only && post_nodes.is_empty();
                    if cte.scans()?.is_empty() {
                        let inner = match self
                            .lower_node(cte.continuation(), cont_count_only)
                            .await?
                        {
                            Ok(n) => n,
                            Err(reason) => return Ok(Err(reason)),
                        };
                        return self.apply_post_nodes(inner, post_nodes).await;
                    }
                    let body_node = match self.lower_node(cte.body(), false).await? {
                        Ok(n) => n,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    let binding = match body_node {
                        LoweredNode::Open(open)
                            if open.operators.is_empty()
                                && matches!(open.source, Source::Stage(_)) =>
                        {
                            let Source::Stage(src) = open.source else {
                                unreachable!()
                            };
                            StageBinding {
                                stage_id: src.stage_id,
                                schema: open.schema,
                                ordered: src.ordered,
                                ordering: open.ordering,
                            }
                        }
                        other => self
                            .seal_into_stage(other, Some(format!("cte_{}", cte.name)))?,
                    };
                    let prev = self.cte_stages.insert(
                        cte.id,
                        CteBinding {
                            stage_id: binding.stage_id,
                            schema: binding.schema,
                            ordered: binding.ordered,
                            ordering: binding.ordering,
                        },
                    );
                    let cont_res =
                        self.lower_node(cte.continuation(), cont_count_only).await?;
                    match prev {
                        Some(old) => {
                            self.cte_stages.insert(cte.id, old);
                        }
                        None => {
                            self.cte_stages.remove(&cte.id);
                        }
                    }
                    let cont_node = match cont_res {
                        Ok(n) => n,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    self.apply_post_nodes(cont_node, post_nodes).await
                }
                LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(scan)) => {
                    let Some(binding) = self.cte_stages.get(&scan.id).cloned() else {
                        return Ok(Err(format!(
                            "unbound MaterializedCteScan '{}' in native morsels",
                            scan.name
                        )));
                    };
                    let source = Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    });
                    let (operators, schema) = match self
                        .lower_operators(post_nodes, Arc::clone(&binding.schema))
                        .await?
                    {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                    let ordering =
                        project_ordering(&binding.schema, binding.ordering, &operators)?;
                    Ok(Ok(LoweredNode::Open(Box::new(OpenPipeline {
                        source,
                        #[cfg(feature = "parquet")]
                        parquet_scan_meta: None,
                        operators,
                        schema,
                        ordering,
                    }))))
                }
                LogicalPlan::Join(join) => {
                    let join_count_only = count_only && post_nodes.is_empty();
                    self.lower_join_plan(join, post_nodes, join_count_only)
                        .await
                }
                LogicalPlan::Distinct(distinct) => {
                    self.lower_distinct_plan(distinct, post_nodes).await
                }
                LogicalPlan::Aggregate(aggregate) => {
                    self.lower_aggregate_plan(aggregate, post_nodes).await
                }
                LogicalPlan::Window(window) => {
                    self.lower_window_plan(window, post_nodes).await
                }
                LogicalPlan::Sort(sort) => {
                    self.lower_sort_plan(sort, 0, sort.fetch, post_nodes).await
                }
                LogicalPlan::Limit(limit) => {
                    self.lower_limit_plan(limit, post_nodes).await
                }
                LogicalPlan::Union(union) => {
                    self.lower_union_plan(union, post_nodes, count_only).await
                }
                _ => Ok(Err(format!(
                    "unsupported logical operator: {}",
                    node.display()
                ))),
            }
        })
    }

    async fn lower_union_plan(
        &mut self,
        union: &Union,
        post_nodes: Vec<&LogicalPlan>,
        count_only: bool,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if union.inputs.is_empty() {
            return plan_err!("Union requires at least one input");
        }
        if union.inputs.len() == 1 {
            let inner = match self
                .lower_node(&union.inputs[0], count_only && post_nodes.is_empty())
                .await?
            {
                Ok(node) => node,
                Err(reason) => return Ok(Err(reason)),
            };
            return self.apply_post_nodes(inner, post_nodes).await;
        }

        let mut lowered = Vec::with_capacity(union.inputs.len());
        let mut top_schemas = Vec::with_capacity(union.inputs.len());
        for input in &union.inputs {
            let node = match self.lower_node(input, false).await? {
                Ok(n) => n,
                Err(reason) => return Ok(Err(reason)),
            };
            top_schemas.push(Arc::clone(node.schema()));
            lowered.push(node);
        }

        let target_schema = compute_union_schema(&top_schemas)?;

        let mut branches = Vec::with_capacity(lowered.len());
        let mut branch_schemas = Vec::with_capacity(lowered.len());
        let mut branch_estimates = Vec::with_capacity(lowered.len());
        let mut branch_col_domains = Vec::with_capacity(lowered.len());
        for node in lowered {
            match node {
                LoweredNode::Open(mut open) => {
                    self.optimize_open_pipeline(&mut open, OpenOptimizeHint::default())?;
                    self.finalize_pipeline_joins(&mut open.source, &mut open.operators)?;
                    if open.operators.is_empty()
                        && let Source::Union(inner) = open.source
                    {
                        branches.extend(inner.branches);
                        branch_schemas.extend(inner.branch_schemas);
                        branch_estimates.extend(inner.branch_estimates);
                        branch_col_domains.extend(inner.branch_col_domains);
                    } else {
                        let details = estimate_pipeline_details(
                            &open.source,
                            &open.operators,
                            &self.stages,
                            self.default_filter_selectivity(),
                        );
                        let sink_capacity =
                            source_result_capacity(&open.source, self.workers);
                        let pipeline = Arc::new(Pipeline {
                            source: open.source,
                            operators: open.operators,
                            workers: self.workers,
                            sink: Sink::Result,
                            sink_capacity,
                        });
                        branches.push(pipeline);
                        branch_schemas.push(open.schema);
                        branch_estimates.push(details.cardinality);
                        branch_col_domains.push(details.col_domains);
                    }
                }
                LoweredNode::Blocking(mut blocking) => {
                    self.finalize_pipeline_joins(
                        &mut blocking.source,
                        &mut blocking.operators,
                    )?;
                    let sink_capacity =
                        sink_result_capacity(&blocking.sink, self.workers);
                    let pipeline = Arc::new(Pipeline {
                        source: blocking.source,
                        operators: blocking.operators,
                        workers: self.workers,
                        sink: blocking.sink,
                        sink_capacity,
                    });
                    branches.push(pipeline);
                    branch_schemas.push(blocking.schema);
                    branch_estimates.push(blocking.estimate);
                    branch_col_domains.push(blocking.col_domains);
                }
            }
        }

        let source = Source::Union(UnionSource {
            branches,
            branch_schemas,
            branch_estimates,
            branch_col_domains,
            schema: Arc::clone(&target_schema),
        });
        let (operators, schema) = match self
            .lower_operators(post_nodes, Arc::clone(&target_schema))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        Ok(Ok(LoweredNode::Open(Box::new(OpenPipeline {
            source,
            #[cfg(feature = "parquet")]
            parquet_scan_meta: None,
            operators,
            schema,
            ordering: None,
        }))))
    }

    async fn lower_scan_open(
        &mut self,
        scan: &TableScan,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<OpenPipeline, String>> {
        let source = match self.lower_scan_source(scan).await? {
            Ok(s) => s,
            Err(reason) => return Ok(Err(reason)),
        };
        #[cfg(feature = "parquet")]
        let parquet_scan_meta =
            matches!(source, Source::Parquet(_)).then(|| ParquetScanMeta {
                filters: scan.filters.clone(),
                projected_schema: Arc::clone(&scan.projected_schema),
            });
        let (operators, schema) = match self
            .lower_operators(post_nodes, Arc::clone(source.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        Ok(Ok(OpenPipeline {
            source,
            #[cfg(feature = "parquet")]
            parquet_scan_meta,
            operators,
            schema,
            ordering: None,
        }))
    }

    async fn lower_as_open(
        &mut self,
        plan: &LogicalPlan,
        count_only: bool,
    ) -> Result<std::result::Result<OpenPipeline, String>> {
        self.lower_as_open_with_hint(plan, count_only, OpenOptimizeHint::default())
            .await
    }

    async fn lower_as_open_with_hint(
        &mut self,
        plan: &LogicalPlan,
        count_only: bool,
        hint: OpenOptimizeHint,
    ) -> Result<std::result::Result<OpenPipeline, String>> {
        let node = match self.lower_node(plan, count_only).await? {
            Ok(n) => n,
            Err(reason) => return Ok(Err(reason)),
        };
        match node {
            LoweredNode::Open(mut open) => {
                self.optimize_open_pipeline(&mut open, hint)?;
                Ok(Ok(*open))
            }
            LoweredNode::Blocking(blocking) => {
                let binding =
                    self.seal_into_stage(LoweredNode::Blocking(blocking), None)?;
                Ok(Ok(OpenPipeline {
                    source: Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    }),
                    #[cfg(feature = "parquet")]
                    parquet_scan_meta: None,
                    operators: Vec::new(),
                    schema: binding.schema,
                    ordering: binding.ordering,
                }))
            }
        }
    }

    async fn apply_post_nodes(
        &mut self,
        node: LoweredNode,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if post_nodes.is_empty() {
            return Ok(Ok(node));
        }
        let in_schema = Arc::clone(node.schema());
        let (ops, out_schema) = match self.lower_operators(post_nodes, in_schema).await? {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        match node {
            LoweredNode::Open(mut open) => {
                let ordering = project_ordering(&open.schema, open.ordering, &ops)?;
                open.operators.extend(ops);
                open.schema = out_schema;
                open.ordering = ordering;
                Ok(Ok(LoweredNode::Open(open)))
            }
            LoweredNode::Blocking(mut blocking) => {
                let ordering =
                    project_ordering(&blocking.schema, blocking.ordering, &ops)?;
                let updated = apply_operators_to_estimate(
                    PipelineEstimate {
                        cardinality: blocking.estimate,
                        selectivity: 1.0,
                        col_domains: blocking.col_domains,
                        schema: Arc::clone(&blocking.schema),
                        source_is_stage: false,
                        has_nested_join: false,
                        is_heuristic_estimate: blocking.is_heuristic_estimate,
                        has_scalar_subquery_filter: false,
                        probe_source_cost: None,
                    },
                    &ops,
                    &self.stages,
                    self.default_filter_selectivity(),
                );
                blocking.sink.extend_result_operators(ops)?;
                blocking.schema = out_schema;
                blocking.ordering = ordering;
                blocking.estimate = updated.cardinality;
                blocking.col_domains = updated.col_domains;
                blocking.is_heuristic_estimate = updated.is_heuristic_estimate;
                Ok(Ok(LoweredNode::Blocking(blocking)))
            }
        }
    }

    fn default_filter_selectivity(&self) -> f64 {
        (self
            .session
            .config_options()
            .optimizer
            .default_filter_selectivity
            .get() as f64)
            / 100.0
    }

    fn seal_into_stage(
        &mut self,
        node: LoweredNode,
        label_hint: Option<String>,
    ) -> Result<StageBinding> {
        self.seal_into_stage_with_budget(node, label_hint, None)
    }

    fn seal_into_stage_with_budget(
        &mut self,
        node: LoweredNode,
        label_hint: Option<String>,
        spill_budget_bytes: Option<usize>,
    ) -> Result<StageBinding> {
        let (
            pipeline,
            output_schema,
            ordering,
            estimate,
            col_domains,
            is_heuristic_estimate,
        ) = match node {
            LoweredNode::Open(mut open) => {
                self.optimize_open_pipeline(&mut open, OpenOptimizeHint::default())?;
                self.finalize_pipeline_joins(&mut open.source, &mut open.operators)?;
                let details = estimate_pipeline_details(
                    &open.source,
                    &open.operators,
                    &self.stages,
                    self.default_filter_selectivity(),
                );
                let sink_capacity = source_result_capacity(&open.source, self.workers);
                let pipeline = Arc::new(Pipeline {
                    source: open.source,
                    operators: open.operators,
                    workers: self.workers,
                    sink: Sink::Result,
                    sink_capacity,
                });
                (
                    pipeline,
                    open.schema,
                    open.ordering,
                    details.cardinality,
                    details.col_domains,
                    details.is_heuristic_estimate,
                )
            }
            LoweredNode::Blocking(mut blocking) => {
                self.finalize_pipeline_joins(
                    &mut blocking.source,
                    &mut blocking.operators,
                )?;
                let sink_capacity = sink_result_capacity(&blocking.sink, self.workers);
                let pipeline = Arc::new(Pipeline {
                    source: blocking.source,
                    operators: blocking.operators,
                    workers: self.workers,
                    sink: blocking.sink,
                    sink_capacity,
                });
                (
                    pipeline,
                    blocking.schema,
                    blocking.ordering,
                    blocking.estimate,
                    blocking.col_domains,
                    blocking.is_heuristic_estimate,
                )
            }
        };

        let ordered = ordering.is_some();
        let dependencies = collect_pipeline_stage_deps(&pipeline);
        let id = StageId(self.stages.len());
        let label = label_hint.unwrap_or_else(|| format!("stage_{}", id.0));
        self.stages.push(StageSpec {
            id,
            label,
            pipeline,
            output_schema: Arc::clone(&output_schema),
            estimate,
            col_domains,
            is_heuristic_estimate,
            dependencies,
            spill_budget_bytes,
        });
        Ok(StageBinding {
            stage_id: id,
            schema: output_schema,
            ordered,
            ordering,
        })
    }

    fn finalize_pipeline_joins(
        &mut self,
        _source: &mut Source,
        operators: &mut [Operator],
    ) -> Result<()> {
        assign_join_build_ids(operators, &mut self.next_filter_id)
    }

    fn optimize_open_pipeline(
        &self,
        open: &mut OpenPipeline,
        hint: OpenOptimizeHint,
    ) -> Result<()> {
        #[cfg(not(feature = "parquet"))]
        let _ = hint.is_count_star;
        #[cfg(feature = "parquet")]
        if let Source::Parquet(ref mut parquet_scan) = open.source
            && let Some(meta) = open.parquet_scan_meta.take()
        {
            parquet_scan.pushdown_operators(
                &mut open.operators,
                hint.is_count_star,
                &meta.filters,
                &meta.projected_schema,
                self.session,
            )?;
        }
        let has_join = open
            .operators
            .iter()
            .any(|op| matches!(op, Operator::HashProbe(_)));
        if !hint.skip_filter_pruning && !has_join {
            let prune_filter = match open.source {
                Source::Memory(_)
                | Source::MetadataValues(_)
                | Source::Stage(_)
                | Source::Union(_) => {
                    self.workers == NonZeroUsize::MIN
                        || hint.is_general_agg
                        || hint.has_sort
                        || hint.always_prune_filter
                }
                #[cfg(feature = "parquet")]
                Source::Parquet(_) => true,
            };
            if prune_filter {
                prune_filter_input(&mut open.operators, open.source.schema());
            }
        }
        Ok(())
    }

    async fn lower_scan_source(
        &self,
        scan: &TableScan,
    ) -> Result<std::result::Result<Source, String>> {
        if !scan.statistics_requests.is_empty() {
            return Ok(Err(format!(
                "native morsel scan of {} does not support statistics requests",
                scan.table_name
            )));
        }
        let Ok(provider) = source_as_provider(&scan.source) else {
            return Ok(Err(format!(
                "unsupported table source for {}",
                scan.table_name
            )));
        };
        if let Some(table) = provider.downcast_ref::<MemTable>() {
            if !table.sort_order.lock().is_empty() || !scan.filters.is_empty() {
                return Ok(Err(format!(
                    "MemTable scan of {} has advertised ordering or scan filters",
                    scan.table_name
                )));
            }
            let mut batches = Vec::new();
            for partition in &table.batches {
                batches.extend(partition.read().await.iter().cloned());
            }
            Ok(Ok(Source::Memory(MemorySource {
                table: scan.table_name.to_string(),
                batches,
                projection: scan.projection.clone(),
                schema: project_schema(&provider.schema(), scan.projection.as_deref())?,
            })))
        } else {
            #[cfg(feature = "parquet")]
            if let Some(table) =
                provider.downcast_ref::<crate::datasource::listing::ListingTable>()
            {
                ParquetScan::lower(table, scan, self.session)
                    .await
                    .map(|res| res.map(Source::Parquet))
            } else {
                Ok(Err(unsupported_provider_reason(&scan.table_name)))
            }
            #[cfg(not(feature = "parquet"))]
            Ok(Err(unsupported_provider_reason(&scan.table_name)))
        }
    }

    fn lower_empty_relation(&self, empty: &EmptyRelation) -> Result<Source> {
        let schema = Arc::clone(empty.schema.inner());
        let batches = if empty.produce_one_row {
            let columns = schema
                .fields()
                .iter()
                .map(|f| new_null_array(f.data_type(), 1))
                .collect();
            let batch = RecordBatch::try_new_with_options(
                Arc::clone(&schema),
                columns,
                &RecordBatchOptions::new().with_row_count(Some(1)),
            )?;
            vec![batch]
        } else {
            Vec::new()
        };
        Ok(Source::Memory(MemorySource {
            table: "EmptyRelation".to_owned(),
            batches,
            projection: None,
            schema,
        }))
    }

    fn lower_values(
        &self,
        values: &Values,
    ) -> Result<std::result::Result<Source, String>> {
        let schema = Arc::clone(values.schema.inner());
        if values.values.is_empty() {
            return Ok(Ok(Source::Memory(MemorySource {
                table: "Values".to_owned(),
                batches: Vec::new(),
                projection: None,
                schema,
            })));
        }
        for row in &values.values {
            for expr in row {
                if !supported_expr(expr)? {
                    return Ok(Err(format!("unsupported VALUES expression: {expr}")));
                }
                if expr.exists(|e| Ok(matches!(e, Expr::ScalarSubquery(_))))? {
                    return Ok(Err(format!(
                        "scalar subquery in VALUES is not supported in native morsels: {expr}"
                    )));
                }
            }
        }
        let props = self.session.execution_props();
        let placeholder_batch = RecordBatch::try_new_with_options(
            Arc::new(Schema::empty()),
            vec![],
            &RecordBatchOptions::new().with_row_count(Some(1)),
        )?;
        let n_rows = values.values.len();
        let n_cols = schema.fields().len();
        let mut arrays = Vec::with_capacity(n_cols);
        for col_idx in 0..n_cols {
            let mut scalars = Vec::with_capacity(n_rows);
            for row in &values.values {
                let phys = create_physical_expr(
                    &row[col_idx],
                    &values.schema,
                    props,
                    &self.planning_ctx,
                )?;
                let scalar = match phys.evaluate(&placeholder_batch)? {
                    ColumnarValue::Scalar(s) => s,
                    ColumnarValue::Array(arr) if arr.len() == 1 => {
                        ScalarValue::try_from_array(&arr, 0)?
                    }
                    ColumnarValue::Array(_) => {
                        return plan_err!("Cannot have array values in a values list");
                    }
                };
                scalars.push(scalar);
            }
            arrays.push(ScalarValue::iter_to_array(scalars)?);
        }
        let batch = RecordBatch::try_new_with_options(
            Arc::clone(&schema),
            arrays,
            &RecordBatchOptions::new().with_row_count(Some(n_rows)),
        )?;
        Ok(Ok(Source::Memory(MemorySource {
            table: "Values".to_owned(),
            batches: vec![batch],
            projection: None,
            schema,
        })))
    }

    async fn lower_distinct_plan(
        &mut self,
        distinct: &Distinct,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        let Distinct::All(input) = distinct else {
            return Ok(Err(
                "DISTINCT ON is not supported in native morsel execution".into(),
            ));
        };
        let open = match self.lower_as_open(input, false).await? {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let sink = match AggregateSink::try_new_distinct(&open.schema)? {
            Ok(s) => s,
            Err(reason) => return Ok(Err(reason)),
        };
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(sink.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let distinct_est = PipelineEstimate {
            cardinality: input_details.cardinality.scale(0.5),
            selectivity: 1.0,
            col_domains: input_details.col_domains,
            schema: Arc::clone(sink.schema()),
            source_is_stage: false,
            has_nested_join: false,
            is_heuristic_estimate: true,
            has_scalar_subquery_filter: false,
            probe_source_cost: None,
        };
        let post_est = apply_operators_to_estimate(
            distinct_est,
            &result_operators,
            &self.stages,
            default_sel,
        );
        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::Aggregate {
                sink,
                result_operators,
                post_sort: None,
            },
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_limited_distinct_plan(
        &mut self,
        distinct: &Distinct,
        skip: usize,
        fetch: usize,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        let Distinct::All(input) = distinct else {
            return Ok(Err(
                "DISTINCT ON is not supported in native morsel execution".into(),
            ));
        };
        let open = match self.lower_as_open(input, false).await? {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let sink = match LimitedDistinctSink::try_new_from_distinct(
            &open.schema,
            skip,
            fetch,
        )? {
            Ok(s) => s,
            Err(reason) => return Ok(Err(reason)),
        };
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(sink.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let limited_card = input_details.cardinality.scale(0.5).apply_limit(
            skip,
            Some(fetch),
            sink.schema(),
        );
        let post_est = apply_operators_to_estimate(
            PipelineEstimate {
                cardinality: limited_card,
                selectivity: 1.0,
                col_domains: input_details.col_domains,
                schema: Arc::clone(sink.schema()),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: limited_card.num_rows.is_exact() != Some(true),
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            },
            &result_operators,
            &self.stages,
            default_sel,
        );
        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::LimitedDistinct {
                sink,
                result_operators,
            },
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_limited_distinct_aggregate_plan(
        &mut self,
        aggregate: &Aggregate,
        skip: usize,
        fetch: usize,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if let Err(reason) = aggregate::validate_aggregate(aggregate)? {
            return Ok(Err(reason));
        }
        for expr in &aggregate.group_expr {
            if let Err(reason) = self.ensure_expr_scalar_subqueries(expr).await? {
                return Ok(Err(reason));
            }
        }
        let child = match self.lower_node(&aggregate.input, false).await? {
            Ok(n) => n,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut open = match child {
            LoweredNode::Open(open) => *open,
            LoweredNode::Blocking(blocking) => {
                let binding =
                    self.seal_into_stage(LoweredNode::Blocking(blocking), None)?;
                OpenPipeline {
                    source: Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    }),
                    #[cfg(feature = "parquet")]
                    parquet_scan_meta: None,
                    operators: Vec::new(),
                    schema: binding.schema,
                    ordering: binding.ordering,
                }
            }
        };
        self.optimize_open_pipeline(
            &mut open,
            OpenOptimizeHint {
                is_general_agg: true,
                ..Default::default()
            },
        )?;
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let sink = match LimitedDistinctSink::try_new_from_aggregate(
            aggregate,
            &open.schema,
            self.session,
            &self.planning_ctx,
            skip,
            fetch,
        )? {
            Ok(s) => s,
            Err(reason) => return Ok(Err(reason)),
        };
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(sink.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let limited_card = input_details.cardinality.scale(0.25).apply_limit(
            skip,
            Some(fetch),
            sink.schema(),
        );
        let post_est = apply_operators_to_estimate(
            PipelineEstimate {
                cardinality: limited_card,
                selectivity: 1.0,
                col_domains: vec![None; sink.schema().fields().len()],
                schema: Arc::clone(sink.schema()),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: limited_card.num_rows.is_exact() != Some(true),
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            },
            &result_operators,
            &self.stages,
            default_sel,
        );
        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::LimitedDistinct {
                sink,
                result_operators,
            },
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_limited_aggregate_plan(
        &mut self,
        aggregate: &Aggregate,
        skip: usize,
        fetch: usize,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if let Err(reason) = aggregate::validate_aggregate(aggregate)? {
            return Ok(Err(reason));
        }
        for expr in aggregate.group_expr.iter().chain(&aggregate.aggr_expr) {
            if let Err(reason) = self.ensure_expr_scalar_subqueries(expr).await? {
                return Ok(Err(reason));
            }
        }
        let child = match self.lower_node(&aggregate.input, false).await? {
            Ok(n) => n,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut open = match child {
            LoweredNode::Open(open) => *open,
            LoweredNode::Blocking(blocking) => {
                let binding =
                    self.seal_into_stage(LoweredNode::Blocking(blocking), None)?;
                OpenPipeline {
                    source: Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    }),
                    #[cfg(feature = "parquet")]
                    parquet_scan_meta: None,
                    operators: Vec::new(),
                    schema: binding.schema,
                    ordering: binding.ordering,
                }
            }
        };
        self.optimize_open_pipeline(
            &mut open,
            OpenOptimizeHint {
                is_general_agg: true,
                ..Default::default()
            },
        )?;
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let sink = match LimitedAggregateSink::try_new_with_context(
            aggregate,
            &open.schema,
            self.session,
            &self.planning_ctx,
            skip,
            fetch,
        )? {
            Ok(Some(s)) => s,
            Ok(None) => {
                // Physical key types could not be frozen (e.g. float); fall back
                // to a regular blocking AggregateSink + Limit.
                let agg_sink = match AggregateSink::try_new_with_context(
                    aggregate,
                    &open.schema,
                    self.session,
                    &self.planning_ctx,
                )? {
                    Ok(s) => s,
                    Err(reason) => return Ok(Err(reason)),
                };
                let agg_schema = Arc::clone(agg_sink.schema());
                let agg_est = estimate_grouped_aggregate(
                    &input_details,
                    agg_sink.group_exprs(),
                    agg_sink.grouping_set_count(),
                    agg_sink.has_empty_grouping_set(),
                    &agg_schema,
                );
                let blocking = LoweredNode::Blocking(Box::new(BlockingPipeline {
                    source: open.source,
                    operators: open.operators,
                    sink: Sink::Aggregate {
                        sink: agg_sink,
                        result_operators: Vec::new(),
                        post_sort: None,
                    },
                    schema: Arc::clone(&agg_schema),
                    ordering: None,
                    estimate: agg_est.cardinality,
                    col_domains: agg_est.col_domains,
                    is_heuristic_estimate: agg_est.is_heuristic_estimate,
                }));
                let binding = self.seal_into_stage(blocking, None)?;
                let stage_open = OpenPipeline {
                    source: Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    }),
                    #[cfg(feature = "parquet")]
                    parquet_scan_meta: None,
                    operators: Vec::new(),
                    schema: binding.schema,
                    ordering: binding.ordering,
                };
                return self
                    .finish_limit_plan(stage_open, skip, Some(fetch), post_nodes)
                    .await;
            }
            Err(reason) => return Ok(Err(reason)),
        };
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(sink.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let limited_card = input_details.cardinality.scale(0.25).apply_limit(
            skip,
            Some(fetch),
            sink.schema(),
        );
        let post_est = apply_operators_to_estimate(
            PipelineEstimate {
                cardinality: limited_card,
                selectivity: 1.0,
                col_domains: vec![None; sink.schema().fields().len()],
                schema: Arc::clone(sink.schema()),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: limited_card.num_rows.is_exact() != Some(true),
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            },
            &result_operators,
            &self.stages,
            default_sel,
        );
        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::LimitedAggregate {
                sink,
                result_operators,
            },
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    #[cfg(feature = "parquet")]
    async fn try_fold_parquet_metadata_aggregate(
        &mut self,
        aggregate: &Aggregate,
        open: &OpenPipeline,
        post_nodes: &[&LogicalPlan],
    ) -> Result<Option<std::result::Result<LoweredNode, String>>> {
        if !aggregate.group_expr.is_empty() || aggregate.aggr_expr.is_empty() {
            return Ok(None);
        }
        let Source::Parquet(ref parquet_scan) = open.source else {
            return Ok(None);
        };
        if open
            .parquet_scan_meta
            .as_ref()
            .is_some_and(|meta| !meta.filters.is_empty())
        {
            return Ok(None);
        }
        let collect_stats = self.session.config_options().execution.collect_statistics;
        let Some(mut stats) = parquet_scan.exact_statistics(collect_stats)? else {
            return Ok(None);
        };
        let mut cur_schema = Arc::clone(&parquet_scan.schema);
        for op in &open.operators {
            match op {
                Operator::Projection(projector) => {
                    let next_schema = Arc::clone(projector.output_schema());
                    stats = projector
                        .projection()
                        .project_statistics_with_input_schema(
                            stats,
                            &cur_schema,
                            &next_schema,
                        )?;
                    cur_schema = next_schema;
                }
                Operator::Filter { .. } | Operator::HashProbe(_) => return Ok(None),
            }
        }
        let Precision::Exact(num_rows) = stats.num_rows else {
            return Ok(None);
        };

        let logical_input_schema = aggregate.input.schema();
        let props = self.session.execution_props();
        let mut fields = Vec::with_capacity(aggregate.aggr_expr.len());
        let mut columns = Vec::with_capacity(aggregate.aggr_expr.len());

        for expr in &aggregate.aggr_expr {
            let lowered = LoweredAggregateBuilder::new(
                expr,
                logical_input_schema,
                &open.schema,
                props,
                &self.planning_ctx,
            )
            .build()?;
            let aggr = &lowered.aggregate;
            if lowered.filter.is_some()
                || !lowered.order_bys.is_empty()
                || aggr.is_distinct()
                || aggr.ignore_nulls()
            {
                return Ok(None);
            }
            let field = aggr.field();
            // Parquet min/max statistics exclude NaN, while Arrow's total order
            // for MIN/MAX includes NaN. Guard non-empty floating-point MIN/MAX.
            if num_rows > 0
                && (aggr
                    .fun()
                    .inner()
                    .is::<datafusion_functions_aggregate::min_max::Min>()
                    || aggr
                        .fun()
                        .inner()
                        .is::<datafusion_functions_aggregate::min_max::Max>())
                && matches!(
                    field.data_type(),
                    DataType::Float16 | DataType::Float32 | DataType::Float64
                )
            {
                return Ok(None);
            }
            let args = aggr.expressions();
            let stats_args = datafusion_physical_plan::udaf::StatisticsArgs {
                statistics: &stats,
                return_type: field.data_type(),
                is_distinct: aggr.is_distinct(),
                exprs: args.as_slice(),
            };
            let Some(mut val) = aggr.fun().value_from_stats(&stats_args) else {
                return Ok(None);
            };
            if val.data_type() != *field.data_type() {
                let lossless_str_or_bin = matches!(
                    (val.data_type(), field.data_type()),
                    (
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View,
                        DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View
                    ) | (
                        DataType::Binary | DataType::LargeBinary | DataType::BinaryView,
                        DataType::Binary | DataType::LargeBinary | DataType::BinaryView
                    )
                );
                if lossless_str_or_bin {
                    let Ok(casted) = val.cast_to(field.data_type()) else {
                        return Ok(None);
                    };
                    val = casted;
                } else {
                    return Ok(None);
                }
            }
            if val.is_null() && !field.is_nullable() {
                return Ok(None);
            }
            columns.push(val.to_array_of_size(1)?);
            fields.push(field);
        }

        let agg_schema = Arc::new(Schema::new_with_metadata(
            fields,
            open.schema.metadata().clone(),
        ));
        let batch = RecordBatch::try_new(Arc::clone(&agg_schema), columns)?;
        let (result_operators, result_schema) = match self
            .lower_operators(post_nodes.to_vec(), Arc::clone(&agg_schema))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Some(Err(reason))),
        };
        Ok(Some(Ok(LoweredNode::Open(Box::new(OpenPipeline {
            source: Source::MetadataValues(MetadataValuesSource {
                table: parquet_scan.table.clone(),
                batch,
                schema: agg_schema,
            }),
            parquet_scan_meta: None,
            operators: result_operators,
            schema: result_schema,
            ordering: None,
        })))))
    }

    async fn lower_aggregate_plan(
        &mut self,
        aggregate: &Aggregate,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        enum AggKind<'x> {
            Count {
                count_expr: &'x Expr,
            },
            GroupCount {
                key_expr: &'x Expr,
                key_index: usize,
                key_type: IntKeyType,
                count_expr: &'x Expr,
            },
            General,
        }

        let kind = if let Some(count_expr) = count::count_star_aggr_expr(aggregate) {
            if aggregate.group_expr.is_empty() {
                AggKind::Count { count_expr }
            } else if let Ok(key) = group_count::group_by_integer_column(aggregate)? {
                AggKind::GroupCount {
                    key_expr: key.expr,
                    key_index: key.column_index,
                    key_type: key.key_type,
                    count_expr,
                }
            } else {
                match aggregate::validate_aggregate(aggregate)? {
                    Ok(()) => AggKind::General,
                    Err(reason) => return Ok(Err(reason)),
                }
            }
        } else {
            match aggregate::validate_aggregate(aggregate)? {
                Ok(()) => AggKind::General,
                Err(reason) => return Ok(Err(reason)),
            }
        };

        for expr in aggregate.group_expr.iter().chain(&aggregate.aggr_expr) {
            if let Err(reason) = self.ensure_expr_scalar_subqueries(expr).await? {
                return Ok(Err(reason));
            }
        }

        let is_count_star = matches!(kind, AggKind::Count { .. });
        let skip_filter_pruning =
            matches!(kind, AggKind::Count { .. } | AggKind::GroupCount { .. });
        let is_general_agg = matches!(kind, AggKind::General);

        let child = match self.lower_node(&aggregate.input, is_count_star).await? {
            Ok(n) => n,
            Err(reason) => return Ok(Err(reason)),
        };
        let mut open = match child {
            LoweredNode::Open(open) => *open,
            LoweredNode::Blocking(blocking) => {
                let binding =
                    self.seal_into_stage(LoweredNode::Blocking(blocking), None)?;
                OpenPipeline {
                    source: Source::Stage(StageSource {
                        stage_id: binding.stage_id,
                        schema: Arc::clone(&binding.schema),
                        ordered: binding.ordered,
                    }),
                    #[cfg(feature = "parquet")]
                    parquet_scan_meta: None,
                    operators: Vec::new(),
                    schema: binding.schema,
                    ordering: binding.ordering,
                }
            }
        };
        #[cfg(feature = "parquet")]
        if let Some(folded) = self
            .try_fold_parquet_metadata_aggregate(aggregate, &open, &post_nodes)
            .await?
        {
            return Ok(folded);
        }
        self.optimize_open_pipeline(
            &mut open,
            OpenOptimizeHint {
                is_count_star,
                skip_filter_pruning,
                is_general_agg,
                ..Default::default()
            },
        )?;
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let input_schema = open.schema;

        let (sink, out_schema, post_est) = match kind {
            AggKind::Count { count_expr } => {
                let field = LoweredAggregateBuilder::new(
                    count_expr,
                    aggregate.input.schema(),
                    &input_schema,
                    self.session.execution_props(),
                    &self.planning_ctx,
                )
                .build()?
                .aggregate
                .field();
                let count_schema = Arc::new(Schema::new_with_metadata(
                    vec![field],
                    input_schema.metadata().clone(),
                ));
                let sink = CountSink::new(Arc::clone(&count_schema));
                let (result_operators, result_schema) = match self
                    .lower_operators(post_nodes, Arc::clone(&count_schema))
                    .await?
                {
                    Ok(v) => v,
                    Err(reason) => return Ok(Err(reason)),
                };
                let row_bytes = estimate_schema_row_bytes(&count_schema) as usize;
                let base_est = PipelineEstimate {
                    cardinality: EstimatedCardinality::exact(1, row_bytes),
                    selectivity: 1.0,
                    col_domains: vec![Some(1); count_schema.fields().len()],
                    schema: count_schema,
                    source_is_stage: false,
                    has_nested_join: false,
                    is_heuristic_estimate: false,
                    has_scalar_subquery_filter: false,
                    probe_source_cost: None,
                };
                let est = apply_operators_to_estimate(
                    base_est,
                    &result_operators,
                    &self.stages,
                    default_sel,
                );
                (
                    Sink::Count {
                        sink,
                        result_operators,
                        post_sort: None,
                    },
                    result_schema,
                    est,
                )
            }
            AggKind::GroupCount {
                key_expr,
                key_index,
                key_type,
                count_expr,
            } => {
                let Some(input_field) = input_schema.fields().get(key_index) else {
                    return internal_err!(
                        "Morsel GROUP BY key index {key_index} out of bounds for schema"
                    );
                };
                let Some(physical_key_type) =
                    IntKeyType::from_data_type(input_field.data_type())
                else {
                    return Ok(Err(format!(
                        "unsupported GROUP BY key type {}: only a single integer column is supported",
                        input_field.data_type()
                    )));
                };
                if physical_key_type != key_type {
                    return internal_err!(
                        "Morsel GROUP BY key type mismatch between logical and physical schemas"
                    );
                }
                let key_name = physical_name(key_expr)?;
                let key_field = Arc::new(
                    Field::new(
                        &key_name,
                        input_field.data_type().clone(),
                        input_field.is_nullable(),
                    )
                    .with_metadata(input_field.metadata().clone()),
                );
                let count_field = LoweredAggregateBuilder::new(
                    count_expr,
                    aggregate.input.schema(),
                    &input_schema,
                    self.session.execution_props(),
                    &self.planning_ctx,
                )
                .build()?
                .aggregate
                .field();
                let agg_schema = Arc::new(Schema::new_with_metadata(
                    vec![key_field, count_field],
                    input_schema.metadata().clone(),
                ));
                let sink = GroupCountSink::new(
                    Arc::clone(&agg_schema),
                    key_index,
                    physical_key_type,
                    key_name,
                );
                let (result_operators, result_schema) = match self
                    .lower_operators(post_nodes, Arc::clone(&agg_schema))
                    .await?
                {
                    Ok(v) => v,
                    Err(reason) => return Ok(Err(reason)),
                };
                let key_col: Arc<dyn PhysicalExpr> =
                    Arc::new(Column::new(input_field.name(), key_index));
                let base_est = estimate_grouped_aggregate(
                    &input_details,
                    &[key_col],
                    1,
                    false,
                    &agg_schema,
                );
                let est = apply_operators_to_estimate(
                    base_est,
                    &result_operators,
                    &self.stages,
                    default_sel,
                );
                (
                    Sink::GroupCount {
                        sink,
                        result_operators,
                        post_sort: None,
                    },
                    result_schema,
                    est,
                )
            }
            AggKind::General => {
                let sink = match AggregateSink::try_new_with_context(
                    aggregate,
                    &input_schema,
                    self.session,
                    &self.planning_ctx,
                )? {
                    Ok(sink) => sink,
                    Err(reason) => return Ok(Err(reason)),
                };
                let agg_schema = Arc::clone(sink.schema());
                let base_est = if sink.is_grouped() {
                    estimate_grouped_aggregate(
                        &input_details,
                        sink.group_exprs(),
                        sink.grouping_set_count(),
                        sink.has_empty_grouping_set(),
                        &agg_schema,
                    )
                } else {
                    let row_bytes = estimate_schema_row_bytes(&agg_schema) as usize;
                    PipelineEstimate {
                        cardinality: EstimatedCardinality {
                            num_rows: Precision::Exact(1),
                            total_byte_size: Precision::Inexact(row_bytes),
                        },
                        selectivity: 1.0,
                        col_domains: vec![Some(1); agg_schema.fields().len()],
                        schema: Arc::clone(&agg_schema),
                        source_is_stage: false,
                        has_nested_join: false,
                        is_heuristic_estimate: false,
                        has_scalar_subquery_filter: false,
                        probe_source_cost: None,
                    }
                };
                let (result_operators, result_schema) =
                    match self.lower_operators(post_nodes, agg_schema).await? {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                let est = apply_operators_to_estimate(
                    base_est,
                    &result_operators,
                    &self.stages,
                    default_sel,
                );
                (
                    Sink::Aggregate {
                        sink,
                        result_operators,
                        post_sort: None,
                    },
                    result_schema,
                    est,
                )
            }
        };

        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink,
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_window_plan(
        &mut self,
        window: &Window,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        for expr in &window.window_expr {
            if let Err(reason) = self.ensure_expr_scalar_subqueries(expr).await? {
                return Ok(Err(reason));
            }
        }

        let open = match self.lower_as_open(&window.input, false).await? {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };

        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let sink = match WindowSink::try_new_with_post_nodes(
            window,
            &open.schema,
            self.session,
            &self.planning_ctx,
            &post_nodes,
        )? {
            Ok(sink) => sink,
            Err(reason) => return Ok(Err(reason)),
        };

        let top_n = sink.top_n();
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(sink.schema()))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };

        let mut win_domains = input_details.col_domains;
        win_domains.resize(sink.schema().fields().len(), None);
        let mut win_card = input_details
            .cardinality
            .project(&open.schema, sink.schema());
        if let Some(tn) = top_n {
            if tn.limit == 0 {
                win_card = EstimatedCardinality {
                    num_rows: Precision::Exact(0),
                    total_byte_size: Precision::Exact(0),
                };
            } else if window.window_expr.first().is_some_and(|e| {
                matches!(
                    e.clone().unalias_nested().data,
                    Expr::WindowFunction(wf) if wf.params.partition_by.is_empty()
                )
            }) && tn.kind == WindowTopNKind::RowNumber
            {
                win_card = win_card.apply_limit(0, Some(tn.limit), sink.schema());
            }
        }
        let win_est = PipelineEstimate {
            cardinality: win_card,
            selectivity: 1.0,
            col_domains: win_domains,
            schema: Arc::clone(sink.schema()),
            source_is_stage: false,
            has_nested_join: false,
            is_heuristic_estimate: input_details.is_heuristic_estimate,
            has_scalar_subquery_filter: false,
            probe_source_cost: None,
        };
        let post_est = apply_operators_to_estimate(
            win_est,
            &result_operators,
            &self.stages,
            default_sel,
        );

        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::Window {
                sink,
                result_operators,
                post_sort: None,
            },
            schema: out_schema,
            ordering: None,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_sort_plan(
        &mut self,
        sort: &Sort,
        skip: usize,
        fetch: Option<usize>,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if sort.expr.is_empty() {
            return Ok(Err("Sort requires at least one sort expression".into()));
        }
        for sort_expr in &sort.expr {
            if !supported_expr(&sort_expr.expr)? {
                return Ok(Err(format!(
                    "unsupported sort expression: {}",
                    sort_expr.expr
                )));
            }
            if let Err(reason) =
                self.ensure_expr_scalar_subqueries(&sort_expr.expr).await?
            {
                return Ok(Err(reason));
            }
        }

        let child = match self.lower_node(&sort.input, false).await? {
            Ok(n) => n,
            Err(reason) => return Ok(Err(reason)),
        };

        let sort_input_schema = Arc::clone(child.schema());
        let sort_exprs = create_physical_sort_exprs(
            &sort.expr,
            sort.input.schema(),
            self.session.execution_props(),
            &self.planning_ctx,
        )?;
        let Some(ordering) = LexOrdering::new(sort_exprs) else {
            return Ok(Err("Sort requires at least one sort expression".into()));
        };
        let (sort_result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(&sort_input_schema))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let out_ordering = project_ordering(
            &sort_input_schema,
            Some(ordering.clone()),
            &sort_result_operators,
        )?;

        let post_sort = if let Some(k) = fetch
            && (k == 0 || skip.checked_add(k).is_some())
        {
            let topn_sink = match TopNSink::try_new(
                Arc::clone(&sort_input_schema),
                ordering,
                skip,
                k,
            )? {
                Ok(s) => s,
                Err(reason) => return Ok(Err(reason)),
            };
            PostSort::TopN {
                sink: topn_sink,
                result_operators: sort_result_operators,
            }
        } else {
            let sort_sink = match SortSink::try_new(
                Arc::clone(&sort_input_schema),
                ordering,
                skip,
                fetch,
            )? {
                Ok(s) => s,
                Err(reason) => return Ok(Err(reason)),
            };
            PostSort::Sort {
                sink: sort_sink,
                result_operators: sort_result_operators,
            }
        };

        let default_sel = self.default_filter_selectivity();
        match child {
            LoweredNode::Blocking(mut blocking)
                if blocking.sink.can_attach_post_sort() =>
            {
                let limited =
                    blocking
                        .estimate
                        .apply_limit(skip, fetch, &sort_input_schema);
                let result_ops_ref: &[Operator] = match &post_sort {
                    PostSort::TopN {
                        result_operators, ..
                    }
                    | PostSort::Sort {
                        result_operators, ..
                    } => result_operators,
                };
                let post_est = apply_operators_to_estimate(
                    PipelineEstimate {
                        cardinality: limited,
                        selectivity: 1.0,
                        col_domains: blocking.col_domains,
                        schema: Arc::clone(&sort_input_schema),
                        source_is_stage: false,
                        has_nested_join: false,
                        is_heuristic_estimate: blocking.is_heuristic_estimate
                            && limited.num_rows.is_exact() != Some(true),
                        has_scalar_subquery_filter: false,
                        probe_source_cost: None,
                    },
                    result_ops_ref,
                    &self.stages,
                    default_sel,
                );
                blocking.sink.attach_post_sort(post_sort);
                blocking.schema = out_schema;
                blocking.ordering = out_ordering;
                blocking.estimate = post_est.cardinality;
                blocking.col_domains = post_est.col_domains;
                blocking.is_heuristic_estimate = post_est.is_heuristic_estimate;
                Ok(Ok(LoweredNode::Blocking(blocking)))
            }
            other => {
                let mut open = match other {
                    LoweredNode::Open(mut open) => {
                        self.optimize_open_pipeline(
                            &mut open,
                            OpenOptimizeHint {
                                has_sort: true,
                                ..Default::default()
                            },
                        )?;
                        *open
                    }
                    LoweredNode::Blocking(blocking) => {
                        let binding =
                            self.seal_into_stage(LoweredNode::Blocking(blocking), None)?;
                        OpenPipeline {
                            source: Source::Stage(StageSource {
                                stage_id: binding.stage_id,
                                schema: Arc::clone(&binding.schema),
                                ordered: binding.ordered,
                            }),
                            #[cfg(feature = "parquet")]
                            parquet_scan_meta: None,
                            operators: Vec::new(),
                            schema: binding.schema,
                            ordering: binding.ordering,
                        }
                    }
                };
                let input_details = estimate_pipeline_details(
                    &open.source,
                    &open.operators,
                    &self.stages,
                    default_sel,
                );
                let limited = input_details.cardinality.apply_limit(
                    skip,
                    fetch,
                    &sort_input_schema,
                );
                let (sink, post_est) = match post_sort {
                    PostSort::TopN {
                        sink,
                        result_operators,
                    } => {
                        let post_est = apply_operators_to_estimate(
                            PipelineEstimate {
                                cardinality: limited,
                                selectivity: 1.0,
                                col_domains: input_details.col_domains,
                                schema: Arc::clone(&sort_input_schema),
                                source_is_stage: false,
                                has_nested_join: false,
                                is_heuristic_estimate: input_details
                                    .is_heuristic_estimate
                                    && limited.num_rows.is_exact() != Some(true),
                                has_scalar_subquery_filter: false,
                                probe_source_cost: None,
                            },
                            &result_operators,
                            &self.stages,
                            default_sel,
                        );
                        (
                            Sink::TopN {
                                sink,
                                result_operators,
                            },
                            post_est,
                        )
                    }
                    PostSort::Sort {
                        sink,
                        result_operators,
                    } => {
                        let post_est = apply_operators_to_estimate(
                            PipelineEstimate {
                                cardinality: limited,
                                selectivity: 1.0,
                                col_domains: input_details.col_domains,
                                schema: Arc::clone(&sort_input_schema),
                                source_is_stage: false,
                                has_nested_join: false,
                                is_heuristic_estimate: input_details
                                    .is_heuristic_estimate
                                    && limited.num_rows.is_exact() != Some(true),
                                has_scalar_subquery_filter: false,
                                probe_source_cost: None,
                            },
                            &result_operators,
                            &self.stages,
                            default_sel,
                        );
                        (
                            Sink::Sort {
                                sink,
                                result_operators,
                            },
                            post_est,
                        )
                    }
                };
                open.ordering = out_ordering;
                Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
                    source: open.source,
                    operators: open.operators,
                    sink,
                    schema: out_schema,
                    ordering: open.ordering,
                    estimate: post_est.cardinality,
                    col_domains: post_est.col_domains,
                    is_heuristic_estimate: post_est.is_heuristic_estimate,
                }))))
            }
        }
    }

    async fn finish_limit_plan(
        &mut self,
        open: OpenPipeline,
        skip: usize,
        fetch: Option<usize>,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        let default_sel = self.default_filter_selectivity();
        let input_details = estimate_pipeline_details(
            &open.source,
            &open.operators,
            &self.stages,
            default_sel,
        );
        let (result_operators, out_schema) = match self
            .lower_operators(post_nodes, Arc::clone(&open.schema))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let out_ordering =
            project_ordering(&open.schema, open.ordering, &result_operators)?;
        let limited = input_details
            .cardinality
            .apply_limit(skip, fetch, &open.schema);
        let post_est = apply_operators_to_estimate(
            PipelineEstimate {
                cardinality: limited,
                selectivity: 1.0,
                col_domains: input_details.col_domains,
                schema: Arc::clone(&open.schema),
                source_is_stage: false,
                has_nested_join: false,
                is_heuristic_estimate: input_details.is_heuristic_estimate
                    && limited.num_rows.is_exact() != Some(true),
                has_scalar_subquery_filter: false,
                probe_source_cost: None,
            },
            &result_operators,
            &self.stages,
            default_sel,
        );
        Ok(Ok(LoweredNode::Blocking(Box::new(BlockingPipeline {
            source: open.source,
            operators: open.operators,
            sink: Sink::Limit {
                skip,
                fetch,
                result_operators,
            },
            schema: out_schema,
            ordering: out_ordering,
            estimate: post_est.cardinality,
            col_domains: post_est.col_domains,
            is_heuristic_estimate: post_est.is_heuristic_estimate,
        }))))
    }

    async fn lower_limit_plan(
        &mut self,
        first_limit: &Limit,
        post_nodes: Vec<&LogicalPlan>,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        let mut combined_skip = 0usize;
        let mut combined_fetch: Option<usize> = None;
        let mut cur_limit = first_limit;
        let mut between_projections: Vec<&LogicalPlan> = Vec::new();
        let (below_limit, all_post_nodes) = loop {
            let SkipType::Literal(skip) = cur_limit.get_skip_type()? else {
                return Ok(Err(format!(
                    "unsupported non-literal OFFSET expression in native morsels: {}",
                    cur_limit.input.display()
                )));
            };
            let FetchType::Literal(fetch) = cur_limit.get_fetch_type()? else {
                return Ok(Err(format!(
                    "unsupported non-literal LIMIT expression in native morsels: {}",
                    cur_limit.input.display()
                )));
            };
            (combined_skip, combined_fetch) =
                combine_limit(combined_skip, combined_fetch, skip, fetch);

            let mut next = cur_limit.input.as_ref();
            let mut projs = Vec::new();
            loop {
                if let Some(occ) = self.cse_plan.lookup(next)
                    && !self.rejected_cse_groups.contains(&occ.group_id)
                {
                    break;
                }
                match next {
                    LogicalPlan::SubqueryAlias(alias) => next = &alias.input,
                    LogicalPlan::Projection(p) => {
                        for expr in &p.expr {
                            if !supported_expr(expr)? {
                                return Ok(Err(format!(
                                    "unsupported projection expression: {expr}"
                                )));
                            }
                        }
                        projs.push(next);
                        next = &p.input;
                    }
                    _ => break,
                }
            }
            if let Some(occ) = self.cse_plan.lookup(next)
                && !self.rejected_cse_groups.contains(&occ.group_id)
            {
                let mut all_post = post_nodes;
                all_post.extend(between_projections);
                break (cur_limit.input.as_ref(), all_post);
            }
            match next {
                LogicalPlan::Limit(inner_limit) => {
                    between_projections.extend(projs);
                    cur_limit = inner_limit;
                }
                LogicalPlan::Sort(sort) => {
                    // Fold Limit(+Projection*) directly into Sort -> TopN fast path!
                    let mut all_post = post_nodes;
                    all_post.extend(between_projections);
                    all_post.extend(projs);
                    let (skip, fetch) =
                        combine_limit(combined_skip, combined_fetch, 0, sort.fetch);
                    return self.lower_sort_plan(sort, skip, fetch, all_post).await;
                }
                LogicalPlan::Distinct(distinct) if combined_fetch.is_some() => {
                    let fetch = combined_fetch.unwrap();
                    if let Some(target) = combined_skip.checked_add(fetch)
                        && target <= MAX_LIMITED_DISTINCT_TARGET
                    {
                        let mut all_post = post_nodes;
                        all_post.extend(between_projections);
                        all_post.extend(projs);
                        return self
                            .lower_limited_distinct_plan(
                                distinct,
                                combined_skip,
                                fetch,
                                all_post,
                            )
                            .await;
                    }
                    let mut all_post = post_nodes;
                    all_post.extend(between_projections);
                    break (cur_limit.input.as_ref(), all_post);
                }
                LogicalPlan::Aggregate(aggregate)
                    if combined_fetch.is_some()
                        && !aggregate.group_expr.is_empty()
                        && !matches!(
                            aggregate.group_expr.as_slice(),
                            [Expr::GroupingSet(_)]
                        ) =>
                {
                    let fetch = combined_fetch.unwrap();
                    if let Some(target) = combined_skip.checked_add(fetch) {
                        if aggregate.aggr_expr.is_empty()
                            && target <= MAX_LIMITED_DISTINCT_TARGET
                        {
                            let mut all_post = post_nodes;
                            all_post.extend(between_projections);
                            all_post.extend(projs);
                            return self
                                .lower_limited_distinct_aggregate_plan(
                                    aggregate,
                                    combined_skip,
                                    fetch,
                                    all_post,
                                )
                                .await;
                        }
                        if !aggregate.aggr_expr.is_empty()
                            && (fetch == 0 || target <= MAX_LIMITED_AGG_TARGET)
                        {
                            let group_fields = &aggregate.schema.as_arrow().fields()
                                [..aggregate.group_expr.len()];
                            let logical_group_schema =
                                Arc::new(Schema::new(group_fields.to_vec()));
                            if fetch == 0
                                || aggregate::can_freeze_group_schema(
                                    &logical_group_schema,
                                )
                            {
                                let mut all_post = post_nodes;
                                all_post.extend(between_projections);
                                all_post.extend(projs);
                                return self
                                    .lower_limited_aggregate_plan(
                                        aggregate,
                                        combined_skip,
                                        fetch,
                                        all_post,
                                    )
                                    .await;
                            }
                        }
                    }
                    let mut all_post = post_nodes;
                    all_post.extend(between_projections);
                    break (cur_limit.input.as_ref(), all_post);
                }
                LogicalPlan::TableScan(scan) => {
                    // Fold scan.skip/scan.fetch into the enclosing Limit so scan+LIMIT
                    // stays a single streaming Sink::Limit over an open scan with no stage.
                    let (skip, fetch) = combine_limit(
                        combined_skip,
                        combined_fetch,
                        scan.skip.unwrap_or(0),
                        scan.fetch,
                    );
                    between_projections.extend(projs);
                    let mut open =
                        match self.lower_scan_open(scan, between_projections).await? {
                            Ok(v) => v,
                            Err(reason) => return Ok(Err(reason)),
                        };
                    self.optimize_open_pipeline(&mut open, OpenOptimizeHint::default())?;
                    return self.finish_limit_plan(open, skip, fetch, post_nodes).await;
                }
                _ => {
                    let mut all_post = post_nodes;
                    all_post.extend(between_projections);
                    break (cur_limit.input.as_ref(), all_post);
                }
            }
        };

        // Standalone Limit (without Sort or direct TableScan underneath).
        let open = match self.lower_as_open(below_limit, false).await? {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        self.finish_limit_plan(open, combined_skip, combined_fetch, all_post_nodes)
            .await
    }

    async fn lower_join_plan(
        &mut self,
        join: &Join,
        post_nodes: Vec<&LogicalPlan>,
        count_only: bool,
    ) -> Result<std::result::Result<LoweredNode, String>> {
        if !matches!(
            join.join_type,
            JoinType::Inner
                | JoinType::Left
                | JoinType::Right
                | JoinType::Full
                | JoinType::LeftSemi
                | JoinType::RightSemi
                | JoinType::LeftAnti
                | JoinType::RightAnti
                | JoinType::LeftMark
                | JoinType::RightMark
        ) {
            return Ok(Err(format!(
                "unsupported join type {:?} in native morsel hash join",
                join.join_type
            )));
        }

        let is_cross = join.on.is_empty();
        if is_cross {
            if join.join_type != JoinType::Inner {
                return Ok(Err(format!(
                    "non-equi {:?} join without equi-join keys is not supported in native morsel join",
                    join.join_type
                )));
            }
            if join.null_aware {
                return Ok(Err(
                    "null-aware join without equi-join keys is not supported in native morsel join"
                        .into(),
                ));
            }
        }

        if join.null_aware {
            if !matches!(
                join.join_type,
                JoinType::LeftAnti
                    | JoinType::RightAnti
                    | JoinType::LeftMark
                    | JoinType::RightMark
            ) {
                return Ok(Err(format!(
                    "null-aware {:?} join is not supported in native morsel hash join",
                    join.join_type
                )));
            }
            if join.null_equality != NullEquality::NullEqualsNothing {
                return Ok(Err(
                    "null-aware join with IS NOT DISTINCT FROM is not supported in native morsel hash join"
                        .into(),
                ));
            }
            if join.on.len() != 1 || join.filter.is_some() {
                return Ok(Err(
                    "correlated, multi-key, or filtered null-aware NOT IN join is not supported in native morsel hash join"
                        .into(),
                ));
            }
        }

        for (l_expr, r_expr) in &join.on {
            if !supported_expr(l_expr)? {
                return Ok(Err(format!(
                    "unsupported left join key expression: {l_expr}"
                )));
            }
            if !supported_expr(r_expr)? {
                return Ok(Err(format!(
                    "unsupported right join key expression: {r_expr}"
                )));
            }
            if let Err(reason) = self.ensure_expr_scalar_subqueries(l_expr).await? {
                return Ok(Err(reason));
            }
            if let Err(reason) = self.ensure_expr_scalar_subqueries(r_expr).await? {
                return Ok(Err(reason));
            }
        }
        if let Some(filter) = &join.filter {
            if !supported_expr(filter)? {
                return Ok(Err(format!("unsupported join filter expression: {filter}")));
            }
            if let Err(reason) = self.ensure_expr_scalar_subqueries(filter).await? {
                return Ok(Err(reason));
            }
        }

        let join_side_hint = OpenOptimizeHint {
            always_prune_filter: true,
            ..Default::default()
        };
        let left_open = match self
            .lower_as_open_with_hint(&join.left, false, join_side_hint)
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let right_open = match self
            .lower_as_open_with_hint(&join.right, false, join_side_hint)
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        let (left_source, left_ops, left_schema) =
            (left_open.source, left_open.operators, left_open.schema);
        let (right_source, right_ops, right_schema) =
            (right_open.source, right_open.operators, right_open.schema);

        let props = self.session.execution_props();
        let mut left_key_exprs = Vec::with_capacity(join.on.len());
        let mut right_key_exprs = Vec::with_capacity(join.on.len());
        let mut left_key_names = Vec::with_capacity(join.on.len());
        let mut right_key_names = Vec::with_capacity(join.on.len());
        let mut key_types = Vec::with_capacity(join.on.len());

        for (l_expr, r_expr) in &join.on {
            let l_phys = create_physical_expr(
                l_expr,
                join.left.schema(),
                props,
                &self.planning_ctx,
            )?;
            let r_phys = create_physical_expr(
                r_expr,
                join.right.schema(),
                props,
                &self.planning_ctx,
            )?;
            let l_type = l_phys.data_type(&left_schema)?;
            let r_type = r_phys.data_type(&right_schema)?;
            if l_type != r_type {
                return Ok(Err(format!(
                    "mismatched join key types: left={l_type}, right={r_type}"
                )));
            }
            if !is_supported_join_key_type(&l_type) {
                return Ok(Err(format!(
                    "unsupported join key type {l_type} in native morsel hash join"
                )));
            }
            left_key_names.push(physical_name(l_expr)?);
            right_key_names.push(physical_name(r_expr)?);
            left_key_exprs.push(l_phys);
            right_key_exprs.push(r_phys);
            key_types.push(l_type);
        }

        let left_len = left_schema.fields().len();
        let join_output_schema =
            Arc::new(build_join_schema(&left_schema, &right_schema, &join.join_type).0);

        let inner_post_filter = !is_cross && join.join_type == JoinType::Inner;
        let mut post_ops = Vec::new();
        if inner_post_filter && let Some(filter_expr) = &join.filter {
            let predicate = create_physical_expr(
                filter_expr,
                &join.schema,
                props,
                &self.planning_ctx,
            )?;
            if predicate.data_type(&join_output_schema)? != DataType::Boolean {
                return plan_err!(
                    "Morsel join filter predicate must return Boolean: {predicate}"
                );
            }
            post_ops.push(Operator::Filter {
                predicate,
                projection: None,
            });
        }
        let (extra_post_ops, mut final_schema) = match self
            .lower_operators(post_nodes, Arc::clone(&join_output_schema))
            .await?
        {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        post_ops.extend(extra_post_ops);

        let default_sel = self.default_filter_selectivity();
        let build_side = if join.null_aware {
            match join.join_type {
                JoinType::LeftAnti | JoinType::LeftMark => BuildSide::Right,
                JoinType::RightAnti | JoinType::RightMark => BuildSide::Left,
                _ => unreachable!(),
            }
        } else if !self.session.config_options().optimizer.join_reordering {
            match join.join_type {
                JoinType::Right
                | JoinType::RightSemi
                | JoinType::RightAnti
                | JoinType::RightMark => BuildSide::Left,
                _ => BuildSide::Right,
            }
        } else {
            let left_details = estimate_pipeline_details(
                &left_source,
                &left_ops,
                &self.stages,
                default_sel,
            );
            let right_details = estimate_pipeline_details(
                &right_source,
                &right_ops,
                &self.stages,
                default_sel,
            );
            choose_build_side(
                left_details.cardinality,
                right_details.cardinality,
                left_details.build_info(),
                right_details.build_info(),
            )
        };
        let kind = ProbeJoinKind::from_logical(
            join.join_type,
            build_side,
            join.null_aware,
            is_cross,
        )?;

        let (
            mut build_source,
            mut build_ops,
            build_schema,
            build_key_exprs,
            build_key_names,
            probe_source,
            mut probe_ops,
            probe_key_exprs,
            probe_key_names,
        ) = match build_side {
            BuildSide::Left => (
                left_source,
                left_ops,
                Arc::clone(&left_schema),
                left_key_exprs,
                left_key_names,
                right_source,
                right_ops,
                right_key_exprs,
                right_key_names,
            ),
            BuildSide::Right => (
                right_source,
                right_ops,
                Arc::clone(&right_schema),
                right_key_exprs,
                right_key_names,
                left_source,
                left_ops,
                left_key_exprs,
                left_key_names,
            ),
        };

        let right_len = right_schema.fields().len();
        let map_join_col = |join_col: usize,
                            payload_cols: &mut Vec<usize>|
         -> JoinOutputCol {
            let (col_side, side_idx) = match join.join_type {
                JoinType::LeftSemi | JoinType::LeftAnti => (BuildSide::Left, join_col),
                JoinType::RightSemi | JoinType::RightAnti => (BuildSide::Right, join_col),
                JoinType::LeftMark => {
                    if join_col == left_len {
                        return JoinOutputCol::Mark;
                    }
                    (BuildSide::Left, join_col)
                }
                JoinType::RightMark => {
                    if join_col == right_len {
                        return JoinOutputCol::Mark;
                    }
                    (BuildSide::Right, join_col)
                }
                JoinType::Inner | JoinType::Left | JoinType::Right | JoinType::Full => {
                    if join_col < left_len {
                        (BuildSide::Left, join_col)
                    } else {
                        (BuildSide::Right, join_col - left_len)
                    }
                }
            };
            if col_side == build_side {
                let pos = payload_cols
                    .iter()
                    .position(|&c| c == side_idx)
                    .unwrap_or_else(|| {
                        payload_cols.push(side_idx);
                        payload_cols.len() - 1
                    });
                JoinOutputCol::Build(pos)
            } else {
                JoinOutputCol::Probe(side_idx)
            }
        };

        let (mut build_payload_columns, output_projection, probe_output_schema) =
            if count_only && post_ops.is_empty() {
                let empty = Arc::new(Schema::new_with_metadata(
                    Vec::<Field>::new(),
                    join_output_schema.metadata().clone(),
                ));
                final_schema = Arc::clone(&empty);
                (Vec::new(), Vec::new(), empty)
            } else if let Some(Operator::Projection(projector)) = post_ops.first()
                && projector
                    .projection()
                    .as_ref()
                    .iter()
                    .all(|p| p.expr.is::<Column>())
            {
                let mut payload_cols: Vec<usize> = Vec::new();
                let mut output_proj =
                    Vec::with_capacity(projector.projection().as_ref().len());
                for p in projector.projection().as_ref() {
                    let join_col = p.expr.downcast_ref::<Column>().unwrap().index();
                    output_proj.push(map_join_col(join_col, &mut payload_cols));
                }
                let out_schema = Arc::clone(projector.output_schema());
                post_ops.remove(0);
                (payload_cols, output_proj, out_schema)
            } else if let Some(Operator::Projection(projector)) = post_ops.first_mut()
                && projector.projection().column_indices().len()
                    < join_output_schema.fields().len()
            {
                let needed = projector.projection().column_indices();
                let narrow = ProjectionExprs::from_indices(&needed, &join_output_schema);
                let narrowed_schema = Arc::new(join_output_schema.project(&needed)?);
                let remapped = projector
                    .projection()
                    .clone()
                    .try_map_exprs(|expr| narrow.project_expr(&expr))?
                    .make_projector_with_schema_metadata(
                        &narrowed_schema,
                        projector.output_schema(),
                    )?;
                let mut payload_cols: Vec<usize> = Vec::new();
                if remapped.output_schema() == projector.output_schema() {
                    let mut output_proj = Vec::with_capacity(needed.len());
                    for &join_col in &needed {
                        output_proj.push(map_join_col(join_col, &mut payload_cols));
                    }
                    *projector = remapped;
                    (payload_cols, output_proj, narrowed_schema)
                } else {
                    let out_len = join_output_schema.fields().len();
                    let mut output_proj = Vec::with_capacity(out_len);
                    for join_col in 0..out_len {
                        output_proj.push(map_join_col(join_col, &mut payload_cols));
                    }
                    (payload_cols, output_proj, Arc::clone(&join_output_schema))
                }
            } else {
                let mut payload_cols: Vec<usize> = Vec::new();
                let out_len = join_output_schema.fields().len();
                let mut output_proj = Vec::with_capacity(out_len);
                for join_col in 0..out_len {
                    output_proj.push(map_join_col(join_col, &mut payload_cols));
                }
                (payload_cols, output_proj, Arc::clone(&join_output_schema))
            };

        let compiled_filter = if !inner_post_filter
            && let Some(filter_expr) = &join.filter
        {
            let left_df_schema = join.left.schema();
            let right_df_schema = join.right.schema();
            let cols = filter_expr.column_refs();

            let mut left_field_indices: Vec<usize> = cols
                .iter()
                .filter_map(|c| left_df_schema.index_of_column(c).ok())
                .collect();
            left_field_indices.sort_unstable();
            left_field_indices.dedup();

            let mut right_field_indices: Vec<usize> = cols
                .iter()
                .filter_map(|c| right_df_schema.index_of_column(c).ok())
                .collect();
            right_field_indices.sort_unstable();
            right_field_indices.dedup();

            let (filter_df_fields, filter_fields): (Vec<_>, Vec<_>) = left_field_indices
                .iter()
                .map(|&i| {
                    let (q, f) = left_df_schema.qualified_field(i);
                    ((q.cloned(), Arc::clone(f)), left_schema.field(i).clone())
                })
                .chain(right_field_indices.iter().map(|&i| {
                    let (q, f) = right_df_schema.qualified_field(i);
                    ((q.cloned(), Arc::clone(f)), right_schema.field(i).clone())
                }))
                .unzip();

            let metadata: HashMap<_, _> = left_df_schema
                .metadata()
                .clone()
                .into_iter()
                .chain(right_df_schema.metadata().clone())
                .collect();
            let filter_df_schema =
                DFSchema::new_with_metadata(filter_df_fields, metadata.clone())?;
            let filter_schema =
                Arc::new(Schema::new_with_metadata(filter_fields, metadata));

            let filter_phys = create_physical_expr(
                filter_expr,
                &filter_df_schema,
                props,
                &self.planning_ctx,
            )?;
            if filter_phys.data_type(&filter_schema)? != DataType::Boolean {
                return plan_err!(
                    "Morsel join filter predicate must return Boolean: {filter_phys}"
                );
            }

            let mut filter_columns =
                Vec::with_capacity(left_field_indices.len() + right_field_indices.len());
            for left_idx in left_field_indices {
                let col = if build_side == BuildSide::Left {
                    let pos = build_payload_columns
                        .iter()
                        .position(|&c| c == left_idx)
                        .unwrap_or_else(|| {
                            build_payload_columns.push(left_idx);
                            build_payload_columns.len() - 1
                        });
                    JoinOutputCol::Build(pos)
                } else {
                    JoinOutputCol::Probe(left_idx)
                };
                filter_columns.push(col);
            }
            for right_idx in right_field_indices {
                let col = if build_side == BuildSide::Right {
                    let pos = build_payload_columns
                        .iter()
                        .position(|&c| c == right_idx)
                        .unwrap_or_else(|| {
                            build_payload_columns.push(right_idx);
                            build_payload_columns.len() - 1
                        });
                    JoinOutputCol::Build(pos)
                } else {
                    JoinOutputCol::Probe(right_idx)
                };
                filter_columns.push(col);
            }

            Some(CompiledJoinFilter {
                expr: filter_phys,
                schema: filter_schema,
                columns: filter_columns,
            })
        } else {
            None
        };

        prune_filter_input(&mut post_ops, &probe_output_schema);

        let payload_schema = Arc::new(build_schema.project(&build_payload_columns)?);
        let build_sink = match HashJoinBuildSink::try_new(HashJoinBuildConfig {
            key_exprs: build_key_exprs,
            key_names: build_key_names,
            key_types: key_types.clone(),
            null_equality: join.null_equality,
            keep_null_key_rows: kind.keep_null_key_build_rows(),
            track_null_keys: kind.is_null_aware(),
            needs_matched_bitset: kind.needs_matched_bitset(),
            payload_columns: build_payload_columns,
            payload_schema,
            dynamic_filter: None,
        })? {
            Ok(sink) => Arc::new(sink),
            Err(reason) => return Ok(Err(reason)),
        };

        self.finalize_pipeline_joins(&mut build_source, &mut build_ops)?;
        let build_pipeline = Arc::new(Pipeline {
            source: build_source,
            operators: build_ops,
            workers: self.workers,
            sink: Sink::HashJoinBuild(build_sink),
            sink_capacity: 1,
        });

        let probe = Arc::new(HashJoinProbe::new(HashJoinProbeConfig {
            build_pipeline,
            build_side,
            kind,
            join_type: join.join_type,
            null_equality: join.null_equality,
            probe_key_exprs,
            probe_key_names,
            key_types,
            filter: compiled_filter,
            output_projection,
            output_schema: probe_output_schema,
            build_id: 0,
        }));
        probe_ops.push(Operator::HashProbe(probe));
        probe_ops.extend(post_ops);
        Ok(Ok(LoweredNode::Open(Box::new(OpenPipeline {
            source: probe_source,
            #[cfg(feature = "parquet")]
            parquet_scan_meta: None,
            operators: probe_ops,
            schema: final_schema,
            ordering: None,
        }))))
    }

    async fn lower_operators(
        &mut self,
        nodes: Vec<&LogicalPlan>,
        mut schema: SchemaRef,
    ) -> Result<std::result::Result<(Vec<Operator>, SchemaRef), String>> {
        let mut operators = Vec::with_capacity(nodes.len());
        let props = self.session.execution_props();
        for node in nodes.into_iter().rev() {
            match node {
                LogicalPlan::Filter(filter) => {
                    if let Err(reason) = self
                        .ensure_expr_scalar_subqueries(&filter.predicate)
                        .await?
                    {
                        return Ok(Err(reason));
                    }
                    let predicate = create_physical_expr(
                        &filter.predicate,
                        filter.input.schema(),
                        props,
                        &self.planning_ctx,
                    )?;
                    if predicate.data_type(&schema)? != DataType::Boolean {
                        return plan_err!(
                            "Morsel filter predicate must return Boolean: {predicate}"
                        );
                    }
                    operators.push(Operator::Filter {
                        predicate,
                        projection: None,
                    });
                }
                LogicalPlan::Projection(projection) => {
                    for expr in &projection.expr {
                        if let Err(reason) =
                            self.ensure_expr_scalar_subqueries(expr).await?
                        {
                            return Ok(Err(reason));
                        }
                    }
                    let input = projection.input.schema();
                    let expressions = projection
                        .expr
                        .iter()
                        .map(|expr| {
                            let alias = match expr {
                                Expr::Column(column) => schema
                                    .field(input.index_of_column(column)?)
                                    .name()
                                    .clone(),
                                _ => physical_name(expr)?,
                            };
                            Ok(ProjectionExpr {
                                expr: create_physical_expr(
                                    expr,
                                    input,
                                    props,
                                    &self.planning_ctx,
                                )?,
                                alias,
                            })
                        })
                        .collect::<Result<ProjectionExprs>>()?;
                    let projector = expressions.make_projector_with_schema_metadata(
                        &schema,
                        projection.schema.as_arrow(),
                    )?;
                    schema = Arc::clone(projector.output_schema());
                    operators.push(Operator::Projection(projector));
                }
                _ => unreachable!(),
            }
        }
        Ok(Ok((operators, schema)))
    }
}

fn compute_union_schema(schemas: &[SchemaRef]) -> Result<SchemaRef> {
    let Some(first_schema) = schemas.first() else {
        return plan_err!("Union requires at least one input");
    };
    if schemas.len() == 1 {
        return Ok(Arc::clone(first_schema));
    }
    let first_field_count = first_schema.fields().len();
    for (idx, schema) in schemas.iter().enumerate().skip(1) {
        let field_count = schema.fields().len();
        if field_count != first_field_count {
            return plan_err!(
                "Union requires all inputs to have the same number of fields. \
                 Input 0 has {first_field_count} fields, but input {idx} has {field_count} fields"
            );
        }
    }
    let fields = (0..first_field_count)
        .map(|i| {
            let base_field = first_schema.field(i);
            for (idx, schema) in schemas.iter().enumerate().skip(1) {
                let f = schema.field(i);
                if f.data_type() != base_field.data_type() {
                    return plan_err!(
                        "Union requires all inputs to have the same data type per column; \
                         column {i} has type {} in input 0, but input {idx} has type {}",
                        base_field.data_type(),
                        f.data_type()
                    );
                }
            }
            let nullable = schemas.iter().any(|s| s.field(i).is_nullable());
            let metadata =
                merge_metadata_for_union(schemas.iter().map(|s| s.field(i).metadata()));
            Ok(Field::new(
                base_field.name().clone(),
                base_field.data_type().clone(),
                nullable,
            )
            .with_metadata(metadata))
        })
        .collect::<Result<Vec<_>>>()?;
    let metadata = merge_metadata_for_union(schemas.iter().map(|s| s.metadata()));
    Ok(Arc::new(Schema::new_with_metadata(fields, metadata)))
}
