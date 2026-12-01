// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Native parallel radix-partitioned `Window` stage (`WindowSink` -> parallel
//! per-partition evaluate -> `FinalizedWindow` source) for the experimental
//! morsel execution engine.

use std::collections::{BTreeMap, BinaryHeap};
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{
    Array, ArrayRef, BinaryViewArray, RecordBatch, RecordBatchOptions, StringViewArray,
    UInt32Array,
};
use arrow::compute::{
    SortColumn, SortOptions, concat, interleave_record_batch, lexsort_to_indices,
    take as arrow_take, take_record_batch,
};
use arrow::datatypes::{DataType, SchemaBuilder, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, Rows, SortField};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::evaluate_partition_ranges;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{
    DFSchemaRef, DataFusionError, HashMap, Result, ScalarValue, exec_datafusion_err,
    internal_err, resources_datafusion_err,
};
use datafusion_common_runtime::JoinSet;
use datafusion_execution::memory_pool::{MemoryConsumer, MemoryPool, MemoryReservation};
use datafusion_execution::spill_file::SpillFile;
use datafusion_expr::expr::{
    Between, BinaryExpr, Cast, InList, TryCast, WindowFunction, WindowFunctionParams,
};
use datafusion_expr::logical_plan::{LogicalPlan, Window};
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::utils::generate_sort_key;
use datafusion_expr::{
    Expr, LimitEffect, Operator as ExprOperator, WindowFrameBound, WindowFrameUnits,
    WindowFunctionDefinition, WindowUDFImpl,
};
use datafusion_functions_window::rank::Rank;
use datafusion_functions_window::row_number::RowNumber;
use datafusion_physical_expr::window::{
    PlainAggregateWindowExpr, SlidingAggregateWindowExpr, StandardWindowExpr,
    StandardWindowFunctionExpr, WindowExpr,
};
use datafusion_physical_expr::{LexOrdering, PhysicalExpr, PhysicalSortExpr};
use datafusion_physical_plan::metrics::{BaselineMetrics, ExecutionPlanMetricsSet};
use datafusion_physical_plan::sorts::streaming_merge::{
    SortedSpillFile, StreamingMergeBuilder,
};
use datafusion_physical_plan::windows::WindowUDFExpr;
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
const LOCAL_TOPK_PARTITIONED_MAX_K: usize = 128;
const LOCAL_TOPK_UNPARTITIONED_MAX_K: usize = 65_536;
const LOCAL_TOPK_MAX_GROUPS: usize = 16_384;
const LOCAL_TOPK_FLUSH_BYTES: usize = 4 * 1024 * 1024;
const LOCAL_TOPK_ADAPTIVE_MIN_ROWS: usize = 1_024;

#[cfg(test)]
pub(super) static TEST_INGEST_SPILL_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_RECURSIVE_SPLIT_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_SORTED_FALLBACK_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_TOPN_EXEC_COUNT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_TOPN_ROWS_IN: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_TOPN_ROWS_KEPT: AtomicUsize = AtomicUsize::new(0);
#[cfg(test)]
pub(super) static TEST_LOCAL_TOPK_PRUNED_ROWS: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WindowTopNKind {
    RowNumber,
    Rank,
    DenseRank,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct WindowTopN {
    pub(super) kind: WindowTopNKind,
    pub(super) limit: usize,
}

impl WindowTopN {
    fn merge_tighter(self, other: Self) -> Self {
        if self.limit == 0 || other.limit == 0 {
            return Self {
                kind: WindowTopNKind::RowNumber,
                limit: 0,
            };
        }
        match self.limit.cmp(&other.limit) {
            std::cmp::Ordering::Less => self,
            std::cmp::Ordering::Greater => other,
            std::cmp::Ordering::Equal => {
                let rank_tightness = |k: WindowTopNKind| match k {
                    WindowTopNKind::RowNumber => 0u8,
                    WindowTopNKind::Rank => 1u8,
                    WindowTopNKind::DenseRank => 2u8,
                };
                if rank_tightness(self.kind) <= rank_tightness(other.kind) {
                    self
                } else {
                    other
                }
            }
        }
    }
}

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
    top_n: Option<WindowTopN>,
    part_sort_fields: Vec<SortField>,
    order_sort_fields: Vec<SortField>,
}

impl WindowSinkInner {
    fn evaluate_partition_keys(&self, batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
        let num_rows = batch.num_rows();
        self.partition_by
            .iter()
            .map(|expr| expr.evaluate(batch)?.into_array(num_rows))
            .collect()
    }

    fn evaluate_order_keys(&self, batch: &RecordBatch) -> Result<Vec<ArrayRef>> {
        let num_rows = batch.num_rows();
        self.order_by
            .iter()
            .map(|sort| sort.expr.evaluate(batch)?.into_array(num_rows))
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

    fn make_part_converter(&self) -> Result<Option<RowConverter>> {
        if self.part_sort_fields.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RowConverter::new(self.part_sort_fields.clone())?))
        }
    }

    fn make_order_converter(&self) -> Result<Option<RowConverter>> {
        if self.order_sort_fields.is_empty() {
            Ok(None)
        } else {
            Ok(Some(RowConverter::new(self.order_sort_fields.clone())?))
        }
    }

    fn local_top_n_enabled(&self) -> Option<WindowTopN> {
        let top_n = self.top_n?;
        if top_n.limit == 0 {
            return None;
        }
        let max_k = if self.partition_by.is_empty() {
            LOCAL_TOPK_UNPARTITIONED_MAX_K
        } else {
            LOCAL_TOPK_PARTITIONED_MAX_K
        };
        (top_n.limit <= max_k).then_some(top_n)
    }
}

fn classify_ranking_window_expr(expr: &Expr) -> Option<WindowTopNKind> {
    let unaliased = expr.clone().unalias_nested().data;
    let Expr::WindowFunction(wf) = unaliased else {
        return None;
    };
    let WindowFunctionDefinition::WindowUDF(udwf) = &wf.fun else {
        return None;
    };
    if udwf.inner().is::<RowNumber>() {
        return Some(WindowTopNKind::RowNumber);
    }
    if let Some(rank_fn) = udwf.inner().downcast_ref::<Rank>() {
        return match rank_fn.name() {
            "rank" => Some(WindowTopNKind::Rank),
            "dense_rank" => Some(WindowTopNKind::DenseRank),
            _ => None,
        };
    }
    None
}

fn is_ranking_physical_window_expr(expr: &Arc<dyn WindowExpr>) -> bool {
    let Some(std_expr) = expr.as_any().downcast_ref::<StandardWindowExpr>() else {
        return false;
    };
    let Some(udf) = std_expr
        .get_standard_func_expr()
        .as_any()
        .downcast_ref::<WindowUDFExpr>()
    else {
        return false;
    };
    if udf.fun().inner().is::<RowNumber>() {
        return true;
    }
    udf.fun()
        .inner()
        .downcast_ref::<Rank>()
        .is_some_and(|r| matches!(r.name(), "rank" | "dense_rank"))
}

fn physical_window_limit_effect(expr: &Arc<dyn WindowExpr>) -> LimitEffect {
    if expr.as_any().is::<PlainAggregateWindowExpr>()
        || expr.as_any().is::<SlidingAggregateWindowExpr>()
    {
        return LimitEffect::None;
    }
    expr.as_any()
        .downcast_ref::<StandardWindowExpr>()
        .and_then(|e| {
            e.get_standard_func_expr()
                .as_any()
                .downcast_ref::<WindowUDFExpr>()
        })
        .map_or(LimitEffect::Unknown, |udf| udf.limit_effect())
}

fn is_prefix_safe_for_top_n(
    window_exprs: &[Arc<dyn WindowExpr>],
    kind: WindowTopNKind,
    limit: usize,
    order_by: &[PhysicalSortExpr],
) -> bool {
    if limit == 0 {
        return true;
    }
    if kind != WindowTopNKind::RowNumber && order_by.is_empty() {
        return false;
    }
    for expr in window_exprs {
        if is_ranking_physical_window_expr(expr) {
            continue;
        }
        if !matches!(physical_window_limit_effect(expr), LimitEffect::None) {
            return false;
        }
        let frame = expr.get_window_frame();
        let end_safe = matches!(
            frame.end_bound,
            WindowFrameBound::Preceding(_) | WindowFrameBound::CurrentRow
        );
        if !end_safe {
            return false;
        }
        match frame.units {
            WindowFrameUnits::Rows => {}
            WindowFrameUnits::Range | WindowFrameUnits::Groups
                if kind != WindowTopNKind::RowNumber => {}
            _ => return false,
        }
    }
    true
}

fn extract_int_literal(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::Alias(alias) => extract_int_literal(&alias.expr),
        Expr::Cast(Cast { expr, field }) | Expr::TryCast(TryCast { expr, field }) => {
            if matches!(
                field.data_type(),
                DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
            ) {
                extract_int_literal(expr)
            } else {
                None
            }
        }
        Expr::Literal(sv, _) => match sv {
            ScalarValue::Int8(Some(v)) => Some(i128::from(*v)),
            ScalarValue::Int16(Some(v)) => Some(i128::from(*v)),
            ScalarValue::Int32(Some(v)) => Some(i128::from(*v)),
            ScalarValue::Int64(Some(v)) => Some(i128::from(*v)),
            ScalarValue::UInt8(Some(v)) => Some(i128::from(*v)),
            ScalarValue::UInt16(Some(v)) => Some(i128::from(*v)),
            ScalarValue::UInt32(Some(v)) => Some(i128::from(*v)),
            ScalarValue::UInt64(Some(v)) => Some(i128::from(*v)),
            _ => None,
        },
        _ => None,
    }
}

fn resolve_rank_column(
    expr: &Expr,
    schema: &DFSchemaRef,
    col_map: &[Option<usize>],
    rank_cols: &HashMap<usize, WindowTopNKind>,
) -> Option<WindowTopNKind> {
    match expr {
        Expr::Alias(alias) => {
            resolve_rank_column(&alias.expr, schema, col_map, rank_cols)
        }
        Expr::Column(col) => {
            let idx = schema.index_of_column(col).ok()?;
            let win_col_idx = (*col_map.get(idx)?)?;
            rank_cols.get(&win_col_idx).copied()
        }
        Expr::Cast(Cast { expr, field }) | Expr::TryCast(TryCast { expr, field })
            if matches!(field.data_type(), DataType::UInt64 | DataType::Int64) =>
        {
            resolve_rank_column(expr, schema, col_map, rank_cols)
        }
        _ => None,
    }
}

fn upper_bound_from_cmp(op: ExprOperator, rhs: i128) -> Option<usize> {
    match op {
        ExprOperator::LtEq | ExprOperator::Eq => {
            if rhs <= 0 {
                Some(0)
            } else {
                usize::try_from(rhs).ok()
            }
        }
        ExprOperator::Lt => {
            if rhs <= 1 {
                Some(0)
            } else {
                usize::try_from(rhs - 1).ok()
            }
        }
        _ => None,
    }
}

fn collect_conjunct_rank_bounds(
    expr: &Expr,
    schema: &DFSchemaRef,
    col_map: &[Option<usize>],
    rank_cols: &HashMap<usize, WindowTopNKind>,
    out: &mut Vec<WindowTopN>,
) {
    match expr {
        Expr::Alias(alias) => {
            collect_conjunct_rank_bounds(&alias.expr, schema, col_map, rank_cols, out);
        }
        Expr::BinaryExpr(BinaryExpr {
            left,
            op: ExprOperator::And,
            right,
        }) => {
            collect_conjunct_rank_bounds(left, schema, col_map, rank_cols, out);
            collect_conjunct_rank_bounds(right, schema, col_map, rank_cols, out);
        }
        Expr::BinaryExpr(BinaryExpr { left, op, right }) => {
            if let Some(kind) = resolve_rank_column(left, schema, col_map, rank_cols)
                && let Some(val) = extract_int_literal(right)
                && let Some(limit) = upper_bound_from_cmp(*op, val)
            {
                out.push(WindowTopN { kind, limit });
            } else if let Some(kind) =
                resolve_rank_column(right, schema, col_map, rank_cols)
                && let Some(val) = extract_int_literal(left)
            {
                let flipped = match op {
                    ExprOperator::GtEq => Some(ExprOperator::LtEq),
                    ExprOperator::Gt => Some(ExprOperator::Lt),
                    ExprOperator::Eq => Some(ExprOperator::Eq),
                    _ => None,
                };
                if let Some(fop) = flipped
                    && let Some(limit) = upper_bound_from_cmp(fop, val)
                {
                    out.push(WindowTopN { kind, limit });
                }
            }
        }
        Expr::Between(Between {
            expr,
            negated: false,
            high,
            ..
        }) => {
            if let Some(kind) = resolve_rank_column(expr, schema, col_map, rank_cols)
                && let Some(val) = extract_int_literal(high)
                && let Some(limit) = upper_bound_from_cmp(ExprOperator::LtEq, val)
            {
                out.push(WindowTopN { kind, limit });
            }
        }
        Expr::InList(InList {
            expr,
            list,
            negated: false,
        }) if !list.is_empty() => {
            if let Some(kind) = resolve_rank_column(expr, schema, col_map, rank_cols) {
                let mut max_val: Option<i128> = None;
                let mut all_int = true;
                for item in list {
                    if let Some(v) = extract_int_literal(item) {
                        max_val = Some(max_val.map_or(v, |m| m.max(v)));
                    } else {
                        all_int = false;
                        break;
                    }
                }
                if all_int
                    && let Some(v) = max_val
                    && let Some(limit) = upper_bound_from_cmp(ExprOperator::LtEq, v)
                {
                    out.push(WindowTopN { kind, limit });
                }
            }
        }
        _ => {}
    }
}

fn extract_window_top_n(
    window: &Window,
    window_exprs: &[Arc<dyn WindowExpr>],
    order_by: &[PhysicalSortExpr],
    post_nodes: &[&LogicalPlan],
) -> Option<WindowTopN> {
    if post_nodes.is_empty() {
        return None;
    }
    let input_len = window.input.schema().fields().len();
    let mut rank_cols: HashMap<usize, WindowTopNKind> = HashMap::new();
    for (w_idx, expr) in window.window_expr.iter().enumerate() {
        if let Some(kind) = classify_ranking_window_expr(expr)
            && window_exprs[w_idx].order_by() == order_by
        {
            rank_cols.insert(input_len + w_idx, kind);
        }
    }
    if rank_cols.is_empty() {
        return None;
    }

    let mut col_map: Vec<Option<usize>> =
        (0..window.schema.fields().len()).map(Some).collect();
    let mut candidates: Vec<WindowTopN> = Vec::new();

    for node in post_nodes.iter().rev() {
        match node {
            LogicalPlan::Filter(filter) => {
                collect_conjunct_rank_bounds(
                    &filter.predicate,
                    filter.input.schema(),
                    &col_map,
                    &rank_cols,
                    &mut candidates,
                );
            }
            LogicalPlan::Projection(proj) => {
                let in_schema = proj.input.schema();
                let mut next_map = Vec::with_capacity(proj.expr.len());
                for e in &proj.expr {
                    let unaliased = match e {
                        Expr::Alias(a) => a.expr.as_ref(),
                        other => other,
                    };
                    let mapped = match unaliased {
                        Expr::Column(c) => in_schema
                            .index_of_column(c)
                            .ok()
                            .and_then(|idx| col_map.get(idx).copied().flatten()),
                        _ => None,
                    };
                    next_map.push(mapped);
                }
                col_map = next_map;
            }
            _ => break,
        }
    }

    let mut best: Option<WindowTopN> = None;
    for cand in candidates {
        if !is_prefix_safe_for_top_n(window_exprs, cand.kind, cand.limit, order_by) {
            continue;
        }
        best = Some(match best {
            Some(prev) => prev.merge_tighter(cand),
            None => cand,
        });
    }
    best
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
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) fn try_new_with_context(
        window: &Window,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<std::result::Result<Self, String>> {
        Self::try_new_with_post_nodes(window, input_schema, session, planning_ctx, &[])
    }

    pub(super) fn try_new_with_post_nodes(
        window: &Window,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
        post_nodes: &[&LogicalPlan],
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

        let part_sort_fields: Vec<SortField> = partition_sort_exprs
            .iter()
            .map(|s| {
                Ok(SortField::new_with_options(
                    s.expr.data_type(input_schema)?,
                    s.options,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        let order_sort_fields: Vec<SortField> = order_by
            .iter()
            .map(|s| {
                Ok(SortField::new_with_options(
                    s.expr.data_type(input_schema)?,
                    s.options,
                ))
            })
            .collect::<Result<Vec<_>>>()?;

        let mut top_n =
            extract_window_top_n(window, &window_exprs, &order_by, post_nodes);
        if let Some(tn) = top_n
            && tn.limit > 0
        {
            let part_ok = part_sort_fields.is_empty()
                || RowConverter::new(part_sort_fields.clone()).is_ok();
            let order_ok = order_sort_fields.is_empty()
                || RowConverter::new(order_sort_fields.clone()).is_ok();
            if !part_ok || !order_ok {
                top_n = None;
            }
        }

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
                top_n,
                part_sort_fields,
                order_sort_fields,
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

    pub(super) fn top_n(&self) -> Option<WindowTopN> {
        self.inner.top_n
    }

    pub(super) fn new_state_with_spill(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> WindowState {
        let store = WindowPartitionStore::new(self.inner.radix_bits, self.inner.shift);
        let local_top_n = self
            .inner
            .local_top_n_enabled()
            .and_then(|tn| LocalWindowTopN::try_new(&self.inner, tn).ok());
        WindowState {
            inner: Arc::clone(&self.inner),
            store,
            local_top_n,
            reservation,
            spill,
            hash_scratch: Vec::new(),
        }
    }

    pub(super) fn finalize(&self, state: WindowState) -> FinalizedWindow {
        FinalizedWindow {
            inner: state.inner,
            store: state.store,
            local_top_n: state.local_top_n,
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
        write!(f, "]")?;
        if let Some(top_n) = self.inner.top_n {
            let kind_str = match top_n.kind {
                WindowTopNKind::RowNumber => "row_number",
                WindowTopNKind::Rank => "rank",
                WindowTopNKind::DenseRank => "dense_rank",
            };
            write!(f, ", top_n={kind_str}({})", top_n.limit)?;
        }
        write!(f, "]")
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
        extra_bytes: usize,
        reservation: &MemoryReservation,
        spill: Option<&SpillContext>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let num_rows = permuted.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let batch_bytes = batch_slice_memory_size(&permuted);
        let target_bytes = self
            .total_mem_bytes
            .saturating_add(batch_bytes)
            .saturating_add(extra_bytes);

        let in_spill_mode = self.spilled || spill.is_some_and(SpillContext::is_spilled);
        let mut should_spill = in_spill_mode
            && self.total_mem_bytes.saturating_add(batch_bytes)
                >= SPILLED_FLUSH_CAP_BYTES;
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
                    reservation.resize(extra_bytes);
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
            reservation.resize(extra_bytes);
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RowCoord {
    batch_idx: u32,
    row_idx: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct RowNumberEntry {
    key: Box<[u8]>,
    coord: RowCoord,
}

impl Ord for RowNumberEntry {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key
            .cmp(&other.key)
            .then_with(|| self.coord.batch_idx.cmp(&other.coord.batch_idx))
            .then_with(|| self.coord.row_idx.cmp(&other.coord.row_idx))
    }
}

impl PartialOrd for RowNumberEntry {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

struct PushOutcome {
    accepted: bool,
    evicted: usize,
    bytes_delta: isize,
}

enum PartitionTopK {
    UnorderedRowNumber {
        limit: usize,
        coords: Vec<RowCoord>,
    },
    RowNumber {
        limit: usize,
        heap: BinaryHeap<RowNumberEntry>,
    },
    Rank {
        limit: usize,
        map: BTreeMap<Box<[u8]>, Vec<RowCoord>>,
        total_rows: usize,
    },
    DenseRank {
        limit: usize,
        map: BTreeMap<Box<[u8]>, Vec<RowCoord>>,
        total_rows: usize,
    },
}

impl PartitionTopK {
    fn new(top_n: WindowTopN, has_order_by: bool) -> Self {
        match top_n.kind {
            WindowTopNKind::RowNumber if !has_order_by => Self::UnorderedRowNumber {
                limit: top_n.limit,
                coords: Vec::new(),
            },
            WindowTopNKind::RowNumber => Self::RowNumber {
                limit: top_n.limit,
                heap: BinaryHeap::new(),
            },
            WindowTopNKind::Rank => Self::Rank {
                limit: top_n.limit,
                map: BTreeMap::new(),
                total_rows: 0,
            },
            WindowTopNKind::DenseRank => Self::DenseRank {
                limit: top_n.limit,
                map: BTreeMap::new(),
                total_rows: 0,
            },
        }
    }

    fn push(&mut self, order_key: &[u8], coord: RowCoord) -> PushOutcome {
        match self {
            Self::UnorderedRowNumber { limit, coords } => {
                if coords.len() >= *limit {
                    return PushOutcome {
                        accepted: false,
                        evicted: 0,
                        bytes_delta: 0,
                    };
                }
                coords.push(coord);
                PushOutcome {
                    accepted: true,
                    evicted: 0,
                    bytes_delta: size_of::<RowCoord>() as isize,
                }
            }
            Self::RowNumber { limit, heap } => {
                if *limit == 0 {
                    return PushOutcome {
                        accepted: false,
                        evicted: 0,
                        bytes_delta: 0,
                    };
                }
                if heap.len() < *limit {
                    let key = Box::<[u8]>::from(order_key);
                    let delta = (key.len() + size_of::<RowNumberEntry>()) as isize;
                    heap.push(RowNumberEntry { key, coord });
                    return PushOutcome {
                        accepted: true,
                        evicted: 0,
                        bytes_delta: delta,
                    };
                }
                let mut top = heap.peek_mut().expect("non-empty heap");
                if order_key >= top.key.as_ref() {
                    return PushOutcome {
                        accepted: false,
                        evicted: 0,
                        bytes_delta: 0,
                    };
                }
                let old_len = top.key.len() as isize;
                let new_key = Box::<[u8]>::from(order_key);
                let new_len = new_key.len() as isize;
                *top = RowNumberEntry {
                    key: new_key,
                    coord,
                };
                PushOutcome {
                    accepted: true,
                    evicted: 1,
                    bytes_delta: new_len - old_len,
                }
            }
            Self::Rank {
                limit,
                map,
                total_rows,
            } => {
                if *limit == 0 {
                    return PushOutcome {
                        accepted: false,
                        evicted: 0,
                        bytes_delta: 0,
                    };
                }
                if *total_rows >= *limit {
                    let max_key = map.last_key_value().expect("non-empty map").0;
                    match order_key.cmp(max_key.as_ref()) {
                        std::cmp::Ordering::Greater => {
                            return PushOutcome {
                                accepted: false,
                                evicted: 0,
                                bytes_delta: 0,
                            };
                        }
                        std::cmp::Ordering::Equal => {
                            map.last_entry()
                                .expect("non-empty map")
                                .get_mut()
                                .push(coord);
                            *total_rows += 1;
                            return PushOutcome {
                                accepted: true,
                                evicted: 0,
                                bytes_delta: size_of::<RowCoord>() as isize,
                            };
                        }
                        std::cmp::Ordering::Less => {}
                    }
                }
                let mut delta: isize = size_of::<RowCoord>() as isize;
                if let Some(vec) = map.get_mut(order_key) {
                    vec.push(coord);
                } else {
                    let key = Box::<[u8]>::from(order_key);
                    delta += (key.len() + 64) as isize;
                    map.insert(key, vec![coord]);
                }
                *total_rows += 1;
                let mut evicted = 0usize;
                if *total_rows > *limit {
                    let max_tie_len =
                        map.last_key_value().expect("non-empty map").1.len();
                    if *total_rows - max_tie_len >= *limit {
                        let (evicted_key, evicted_vec) =
                            map.pop_last().expect("non-empty map");
                        evicted = evicted_vec.len();
                        *total_rows -= evicted;
                        delta -=
                            (evicted_key.len() + 64 + evicted * size_of::<RowCoord>())
                                as isize;
                    }
                }
                PushOutcome {
                    accepted: true,
                    evicted,
                    bytes_delta: delta,
                }
            }
            Self::DenseRank {
                limit,
                map,
                total_rows,
            } => {
                if *limit == 0 {
                    return PushOutcome {
                        accepted: false,
                        evicted: 0,
                        bytes_delta: 0,
                    };
                }
                if map.len() >= *limit {
                    let max_key = map.last_key_value().expect("non-empty map").0;
                    match order_key.cmp(max_key.as_ref()) {
                        std::cmp::Ordering::Greater => {
                            return PushOutcome {
                                accepted: false,
                                evicted: 0,
                                bytes_delta: 0,
                            };
                        }
                        std::cmp::Ordering::Equal => {
                            map.last_entry()
                                .expect("non-empty map")
                                .get_mut()
                                .push(coord);
                            *total_rows += 1;
                            return PushOutcome {
                                accepted: true,
                                evicted: 0,
                                bytes_delta: size_of::<RowCoord>() as isize,
                            };
                        }
                        std::cmp::Ordering::Less => {}
                    }
                }
                if let Some(vec) = map.get_mut(order_key) {
                    vec.push(coord);
                    *total_rows += 1;
                    return PushOutcome {
                        accepted: true,
                        evicted: 0,
                        bytes_delta: size_of::<RowCoord>() as isize,
                    };
                }
                let mut delta: isize = 0;
                let mut evicted = 0usize;
                if map.len() >= *limit {
                    let (evicted_key, evicted_vec) =
                        map.pop_last().expect("non-empty map");
                    evicted = evicted_vec.len();
                    *total_rows -= evicted;
                    delta -= (evicted_key.len() + 64 + evicted * size_of::<RowCoord>())
                        as isize;
                }
                let key = Box::<[u8]>::from(order_key);
                delta += (key.len() + 64 + size_of::<RowCoord>()) as isize;
                map.insert(key, vec![coord]);
                *total_rows += 1;
                PushOutcome {
                    accepted: true,
                    evicted,
                    bytes_delta: delta,
                }
            }
        }
    }

    fn into_sorted_coords(self, out: &mut Vec<RowCoord>) {
        match self {
            Self::UnorderedRowNumber { coords, .. } => out.extend(coords),
            Self::RowNumber { heap, .. } => {
                out.extend(heap.into_sorted_vec().into_iter().map(|e| e.coord));
            }
            Self::Rank { map, .. } | Self::DenseRank { map, .. } => {
                for (_, vec) in map {
                    out.extend(vec);
                }
            }
        }
    }

    fn remap_coords(&mut self, mut map_coord: impl FnMut(RowCoord) -> RowCoord) {
        match self {
            Self::UnorderedRowNumber { coords, .. } => {
                for c in coords.iter_mut() {
                    *c = map_coord(*c);
                }
            }
            Self::RowNumber { heap, .. } => {
                let mut entries = heap.drain().collect::<Vec<_>>();
                for e in &mut entries {
                    e.coord = map_coord(e.coord);
                }
                *heap = BinaryHeap::from(entries);
            }
            Self::Rank { map, .. } | Self::DenseRank { map, .. } => {
                for vec in map.values_mut() {
                    for c in vec.iter_mut() {
                        *c = map_coord(*c);
                    }
                }
            }
        }
    }
}

enum PartitionTopKGroups {
    Single(PartitionTopK),
    Partitioned(HashMap<Box<[u8]>, PartitionTopK>),
}

impl PartitionTopKGroups {
    fn new(top_n: WindowTopN, partitioned: bool, has_order_by: bool) -> Self {
        if partitioned {
            Self::Partitioned(HashMap::new())
        } else {
            Self::Single(PartitionTopK::new(top_n, has_order_by))
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Partitioned(m) => m.len(),
        }
    }

    fn push(
        &mut self,
        top_n: WindowTopN,
        has_order_by: bool,
        part_key: &[u8],
        order_key: &[u8],
        coord: RowCoord,
    ) -> PushOutcome {
        match self {
            Self::Single(g) => g.push(order_key, coord),
            Self::Partitioned(map) => {
                if let Some(g) = map.get_mut(part_key) {
                    return g.push(order_key, coord);
                }
                let mut g = PartitionTopK::new(top_n, has_order_by);
                let mut outcome = g.push(order_key, coord);
                let key = Box::<[u8]>::from(part_key);
                outcome.bytes_delta += (key.len() + 96) as isize;
                map.insert(key, g);
                outcome
            }
        }
    }
}

fn empty_col_batch(schema: &SchemaRef, num_rows: usize) -> Result<RecordBatch> {
    Ok(RecordBatch::try_new_with_options(
        Arc::clone(schema),
        Vec::new(),
        &RecordBatchOptions::new().with_row_count(Some(num_rows)),
    )?)
}

fn take_batch_rows(batch: &RecordBatch, indices: &UInt32Array) -> Result<RecordBatch> {
    if batch.num_columns() == 0 {
        return empty_col_batch(&batch.schema(), indices.len());
    }
    Ok(take_record_batch(batch, indices)?)
}

fn gather_coords(
    schema: &SchemaRef,
    batches: &[RecordBatch],
    coords: &[RowCoord],
) -> Result<RecordBatch> {
    if coords.is_empty() {
        return Ok(RecordBatch::new_empty(Arc::clone(schema)));
    }
    if schema.fields().is_empty() {
        return empty_col_batch(schema, coords.len());
    }
    if batches.len() == 1 {
        let idx = UInt32Array::from_iter_values(coords.iter().map(|c| c.row_idx));
        return Ok(take_record_batch(&batches[0], &idx)?);
    }
    let refs: Vec<&RecordBatch> = batches.iter().collect();
    let pairs: Vec<(usize, usize)> = coords
        .iter()
        .map(|c| (c.batch_idx as usize, c.row_idx as usize))
        .collect();
    Ok(interleave_record_batch(&refs, &pairs)?)
}

fn apply_bytes_delta(acc: &mut usize, delta: isize) {
    if delta >= 0 {
        *acc = acc.saturating_add(delta as usize);
    } else {
        *acc = acc.saturating_sub(delta.unsigned_abs());
    }
}

struct LocalWindowTopN {
    top_n: WindowTopN,
    has_order_by: bool,
    part_converter: Option<RowConverter>,
    order_converter: Option<RowConverter>,
    groups: PartitionTopKGroups,
    kept_batches: Vec<RecordBatch>,
    kept_batches_bytes: usize,
    map_bytes: usize,
    live_rows: usize,
    stored_rows: usize,
    rows_seen: usize,
    rows_pruned: usize,
    bypassed: bool,
}

impl LocalWindowTopN {
    fn try_new(inner: &WindowSinkInner, top_n: WindowTopN) -> Result<Self> {
        let part_converter = inner.make_part_converter()?;
        let order_converter = inner.make_order_converter()?;
        let partitioned = part_converter.is_some();
        let has_order_by = order_converter.is_some();
        Ok(Self {
            top_n,
            has_order_by,
            part_converter,
            order_converter,
            groups: PartitionTopKGroups::new(top_n, partitioned, has_order_by),
            kept_batches: Vec::new(),
            kept_batches_bytes: 0,
            map_bytes: 0,
            live_rows: 0,
            stored_rows: 0,
            rows_seen: 0,
            rows_pruned: 0,
            bypassed: false,
        })
    }

    fn is_partitioned(&self) -> bool {
        self.part_converter.is_some()
    }

    fn total_bytes(&self) -> usize {
        self.kept_batches_bytes.saturating_add(self.map_bytes)
    }

    fn is_empty(&self) -> bool {
        self.live_rows == 0
    }

    fn reset(&mut self) {
        let partitioned = self.is_partitioned();
        self.groups =
            PartitionTopKGroups::new(self.top_n, partitioned, self.has_order_by);
        self.kept_batches.clear();
        self.kept_batches_bytes = 0;
        self.map_bytes = 0;
        self.live_rows = 0;
        self.stored_rows = 0;
    }

    fn should_bypass(&self) -> bool {
        if self.is_partitioned() {
            if self.rows_seen < LOCAL_TOPK_ADAPTIVE_MIN_ROWS {
                return false;
            }
            let g = self.groups.len();
            // When partitions look large relative to `rows_seen` (avg >= 4 rows
            // per seen partition), wait until we have seen ~3 * G * K rows so
            // partitions have a chance to exceed K before judging pruning.
            // High-cardinality tiny partitions (e.g., 1M keys x ~2.5 rows) fail
            // `g * 4 <= rows_seen` and bypass immediately at 1,024 rows.
            if g.saturating_mul(4) <= self.rows_seen {
                let min_rows = g
                    .saturating_mul(self.top_n.limit)
                    .saturating_mul(3)
                    .clamp(LOCAL_TOPK_ADAPTIVE_MIN_ROWS, 65_536);
                if self.rows_seen < min_rows {
                    return false;
                }
            }
            self.rows_pruned.saturating_mul(2) < self.rows_seen
        } else if self.top_n.kind != WindowTopNKind::RowNumber {
            let min_rows = self
                .top_n
                .limit
                .saturating_mul(4)
                .max(LOCAL_TOPK_ADAPTIVE_MIN_ROWS);
            self.rows_seen >= min_rows
                && self.rows_pruned.saturating_mul(2) < self.rows_seen
        } else {
            false
        }
    }

    fn push_batch(&mut self, inner: &WindowSinkInner, batch: RecordBatch) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }
        let part_rows: Option<Rows> = if let Some(conv) = &self.part_converter {
            let cols = inner.evaluate_partition_keys(&batch)?;
            Some(conv.convert_columns(&cols)?)
        } else {
            None
        };
        let order_rows: Option<Rows> = if let Some(conv) = &self.order_converter {
            let cols = inner.evaluate_order_keys(&batch)?;
            Some(conv.convert_columns(&cols)?)
        } else {
            None
        };

        let next_batch_idx = self.kept_batches.len() as u32;
        let mut accepted_rows: Vec<u32> = Vec::new();
        let mut batch_pruned = 0usize;

        for r in 0..num_rows {
            let p_row = part_rows.as_ref().map(|rows| rows.row(r));
            let o_row = order_rows.as_ref().map(|rows| rows.row(r));
            let p_key: &[u8] = p_row.as_ref().map_or(&[][..], AsRef::as_ref);
            let o_key: &[u8] = o_row.as_ref().map_or(&[][..], AsRef::as_ref);
            let coord = RowCoord {
                batch_idx: next_batch_idx,
                row_idx: accepted_rows.len() as u32,
            };
            let outcome =
                self.groups
                    .push(self.top_n, self.has_order_by, p_key, o_key, coord);
            apply_bytes_delta(&mut self.map_bytes, outcome.bytes_delta);
            if outcome.accepted {
                accepted_rows.push(r as u32);
                self.live_rows = self.live_rows + 1 - outcome.evicted;
                batch_pruned += outcome.evicted;
            } else {
                batch_pruned += 1;
            }
        }
        drop(part_rows);
        drop(order_rows);

        self.rows_seen = self.rows_seen.saturating_add(num_rows);
        self.rows_pruned = self.rows_pruned.saturating_add(batch_pruned);
        #[cfg(test)]
        if batch_pruned > 0 {
            TEST_LOCAL_TOPK_PRUNED_ROWS.fetch_add(batch_pruned, Ordering::Relaxed);
        }

        if !accepted_rows.is_empty() {
            let compact = if accepted_rows.len() == num_rows {
                batch
            } else {
                let idx = UInt32Array::from(accepted_rows);
                take_batch_rows(&batch, &idx)?
            };
            let b_bytes = batch_slice_memory_size(&compact);
            self.stored_rows = self.stored_rows.saturating_add(compact.num_rows());
            self.kept_batches_bytes = self.kept_batches_bytes.saturating_add(b_bytes);
            self.kept_batches.push(compact);
        }
        Ok(())
    }

    fn compact_in_place(&mut self, schema: &SchemaRef) -> Result<()> {
        if self.live_rows == 0 {
            self.reset();
            return Ok(());
        }
        let mut live_coords: Vec<RowCoord> = Vec::with_capacity(self.live_rows);
        let mut assign_new = |coord: RowCoord| -> RowCoord {
            let new_idx = live_coords.len() as u32;
            live_coords.push(coord);
            RowCoord {
                batch_idx: 0,
                row_idx: new_idx,
            }
        };
        match &mut self.groups {
            PartitionTopKGroups::Single(g) => g.remap_coords(&mut assign_new),
            PartitionTopKGroups::Partitioned(map) => {
                for g in map.values_mut() {
                    g.remap_coords(&mut assign_new);
                }
            }
        }
        let compacted = gather_coords(schema, &self.kept_batches, &live_coords)?;
        self.kept_batches.clear();
        self.stored_rows = compacted.num_rows();
        self.kept_batches_bytes = batch_slice_memory_size(&compacted);
        self.kept_batches.push(compacted);
        Ok(())
    }

    fn drain_to_batch(&mut self, schema: &SchemaRef) -> Result<Option<RecordBatch>> {
        if self.live_rows == 0 {
            self.reset();
            return Ok(None);
        }
        let partitioned = self.is_partitioned();
        let groups = std::mem::replace(
            &mut self.groups,
            PartitionTopKGroups::new(self.top_n, partitioned, self.has_order_by),
        );
        let mut coords: Vec<RowCoord> = Vec::with_capacity(self.live_rows);
        match groups {
            PartitionTopKGroups::Single(g) => g.into_sorted_coords(&mut coords),
            PartitionTopKGroups::Partitioned(map) => {
                for (_, g) in map {
                    g.into_sorted_coords(&mut coords);
                }
            }
        }
        let batch = gather_coords(schema, &self.kept_batches, &coords)?;
        self.kept_batches.clear();
        self.kept_batches_bytes = 0;
        self.map_bytes = 0;
        self.live_rows = 0;
        self.stored_rows = 0;
        Ok(Some(batch))
    }
}

pub(super) struct WindowState {
    inner: Arc<WindowSinkInner>,
    store: WindowPartitionStore,
    local_top_n: Option<LocalWindowTopN>,
    reservation: MemoryReservation,
    spill: Option<SpillContext>,
    hash_scratch: Vec<u64>,
}

impl WindowState {
    fn local_bytes(&self) -> usize {
        self.local_top_n
            .as_ref()
            .map_or(0, LocalWindowTopN::total_bytes)
    }

    fn push_batch_to_store(
        &mut self,
        batch: RecordBatch,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        if num_rows == 0 || tx.is_closed() {
            return Ok(());
        }
        let extra = self.local_bytes();
        if self.inner.radix_bits == 0 {
            self.store.push_permuted_batch(
                batch,
                &[(0, num_rows)],
                extra,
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
            let permuted = take_batch_rows(&batch, &perm)?;
            drop(batch);
            self.store.push_permuted_batch(
                permuted,
                &ranges,
                extra,
                &self.reservation,
                self.spill.as_ref(),
                tx,
            )
        }
    }

    fn flush_local_top_n(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let batch = if let Some(local) = self.local_top_n.as_mut() {
            if local.is_empty() {
                local.reset();
                None
            } else {
                local.drain_to_batch(&self.inner.input_schema)?
            }
        } else {
            None
        };
        if let Some(b) = batch {
            self.push_batch_to_store(b, tx)?;
        } else {
            self.reservation.resize(self.store.total_mem_bytes);
        }
        Ok(())
    }

    pub(super) fn add_view_spillable(
        &mut self,
        view: BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if view.is_empty() || tx.is_closed() {
            return Ok(());
        }
        if self.inner.top_n.is_some_and(|tn| tn.limit == 0) {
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
        if self.inner.top_n.is_some_and(|tn| tn.limit == 0) {
            return Ok(());
        }
        if let Some(mut local) = self.local_top_n.take() {
            if !local.bypassed {
                let can_bypass = local.is_partitioned()
                    || local.top_n.kind != WindowTopNKind::RowNumber;
                let probe_min_rows = if local.is_partitioned() {
                    LOCAL_TOPK_ADAPTIVE_MIN_ROWS
                } else {
                    local
                        .top_n
                        .limit
                        .saturating_mul(4)
                        .max(LOCAL_TOPK_ADAPTIVE_MIN_ROWS)
                };

                // On the initial adaptive probe batch, probe only a small prefix
                // first so low-prune inputs (many small partitions or heavy-tie
                // unpartitioned RANK/DENSE_RANK) bypass without allocating heaps
                // for the full 8K batch.
                if can_bypass
                    && local.rows_seen < probe_min_rows
                    && local.rows_seen.saturating_add(num_rows) > probe_min_rows
                {
                    let probe_len = probe_min_rows - local.rows_seen;
                    let prefix = batch.slice(0, probe_len);
                    let rest = batch.slice(probe_len, num_rows - probe_len);
                    let res = local.push_batch(&self.inner, prefix);
                    if let Err(err) = res {
                        self.local_top_n = Some(local);
                        return Err(err);
                    }
                    if local.should_bypass() {
                        local.bypassed = true;
                        self.local_top_n = Some(local);
                        self.flush_local_top_n(tx)?;
                        return self.push_batch_to_store(rest, tx);
                    }
                    let res2 = local.push_batch(&self.inner, rest);
                    if let Err(err) = res2 {
                        self.local_top_n = Some(local);
                        return Err(err);
                    }
                } else {
                    let res = local.push_batch(&self.inner, batch);
                    if let Err(err) = res {
                        self.local_top_n = Some(local);
                        return Err(err);
                    }
                }

                // Compact dead evicted rows only when meaningful dead space has
                // accumulated; never compact when nearly all stored rows are live
                // (e.g., heavy ties).
                let has_significant_dead_rows = local.stored_rows
                    > local.live_rows.saturating_mul(2).max(4_096)
                    || (local.kept_batches.len() >= 32
                        && local.stored_rows
                            > local.live_rows.saturating_add(local.live_rows / 4));
                if has_significant_dead_rows
                    && let Err(err) = local.compact_in_place(&self.inner.input_schema)
                {
                    self.local_top_n = Some(local);
                    return Err(err);
                }

                let need = self
                    .store
                    .total_mem_bytes
                    .saturating_add(local.total_bytes());
                let hit_oom = if let Err(err) = self.reservation.try_resize(need) {
                    if self.spill.is_none() {
                        self.local_top_n = Some(local);
                        return Err(err);
                    }
                    true
                } else {
                    false
                };

                let should_bypass = local.should_bypass();
                let too_big = local.is_partitioned()
                    && (local.groups.len() >= LOCAL_TOPK_MAX_GROUPS
                        || local.total_bytes() >= LOCAL_TOPK_FLUSH_BYTES);

                if should_bypass {
                    local.bypassed = true;
                }
                self.local_top_n = Some(local);
                if hit_oom || should_bypass || too_big {
                    self.flush_local_top_n(tx)?;
                }
                return Ok(());
            }
            self.local_top_n = Some(local);
        }
        self.push_batch_to_store(batch, tx)
    }

    pub(super) fn merge(
        &mut self,
        mut other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        if tx.is_closed() {
            return Ok(false);
        }
        self.flush_local_top_n(tx)?;
        other.flush_local_top_n(tx)?;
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
    local_top_n: Option<LocalWindowTopN>,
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
            mut local_top_n,
            reservation: input_reservation,
            spill,
        } = self;

        if inner.top_n.is_some_and(|tn| tn.limit == 0) {
            drop(local_top_n);
            drop(store);
            drop(input_reservation);
            return Ok(());
        }

        if let Some(mut local) = local_top_n.take()
            && !local.is_empty()
            && !tx.is_closed()
            && let Some(batch) = local.drain_to_batch(&inner.input_schema)?
        {
            let num_rows = batch.num_rows();
            if inner.radix_bits == 0 {
                store.push_permuted_batch(
                    batch,
                    &[(0, num_rows)],
                    0,
                    &input_reservation,
                    spill.as_ref(),
                    &tx,
                )?;
            } else {
                let mut hashes = Vec::new();
                inner.hash_partition_keys(&batch, &mut hashes)?;
                let (perm, ranges) =
                    radix_permute_indices(&hashes, inner.shift, inner.radix_bits);
                let permuted = take_batch_rows(&batch, &perm)?;
                drop(batch);
                store.push_permuted_batch(
                    permuted,
                    &ranges,
                    0,
                    &input_reservation,
                    spill.as_ref(),
                    &tx,
                )?;
            }
        }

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
                        0,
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

fn should_try_top_n_heap(
    inner: &WindowSinkInner,
    top_n: WindowTopN,
    total_rows: usize,
) -> bool {
    if top_n.limit == 0 || top_n.limit >= total_rows {
        return false;
    }
    if inner.partition_by.is_empty() {
        top_n.limit <= LOCAL_TOPK_UNPARTITIONED_MAX_K
            && top_n.limit.saturating_mul(8) < total_rows
    } else {
        top_n.limit.saturating_mul(3) < total_rows
    }
}

#[expect(clippy::too_many_arguments)]
async fn evaluate_partition_batches(
    inner: &WindowSinkInner,
    batches: Vec<RecordBatch>,
    base_res_bytes: usize,
    result_ops: &[Operator],
    batch_size: usize,
    reservation: &MemoryReservation,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    if batches.is_empty() || tx.is_closed() {
        return Ok(());
    }

    if let Some(top_n) = inner.top_n {
        if top_n.limit == 0 {
            return Ok(());
        }
        let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        if total_rows == 0 {
            return Ok(());
        }
        if should_try_top_n_heap(inner, top_n, total_rows) {
            let chunk_target = batch_size.max(4_096);
            match build_top_n_groups(
                inner,
                &batches,
                top_n,
                total_rows,
                base_res_bytes,
                chunk_target,
                reservation,
                tx,
            )? {
                TopNBuildOutcome::Built(built) => {
                    return emit_built_top_n_groups(
                        inner,
                        batches,
                        built,
                        chunk_target,
                        result_ops,
                        batch_size,
                        tx,
                        measurement,
                    )
                    .await;
                }
                TopNBuildOutcome::Cancelled => return Ok(()),
                TopNBuildOutcome::FallbackToSort => {
                    reservation.resize(base_res_bytes);
                }
            }
        }
    }

    evaluate_partition_batches_sorted(
        inner,
        batches,
        base_res_bytes,
        result_ops,
        batch_size,
        reservation,
        tx,
        measurement,
    )
    .await
}

#[expect(clippy::too_many_arguments)]
async fn evaluate_partition_batches_sorted(
    inner: &WindowSinkInner,
    mut batches: Vec<RecordBatch>,
    base_res_bytes: usize,
    result_ops: &[Operator],
    batch_size: usize,
    reservation: &MemoryReservation,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    let batch = if batches.len() == 1 {
        batches.pop().unwrap()
    } else {
        let est_bytes: usize = batches.iter().map(batch_slice_memory_size).sum();
        reservation.try_resize(base_res_bytes.max(est_bytes))?;
        concat_batches_compact_views(&inner.input_schema, &batches)?
    };
    drop(batches);
    if batch.num_rows() == 0 {
        return Ok(());
    }

    let unpart_rn_limit = inner.partition_by.is_empty().then_some(()).and_then(|()| {
        inner
            .top_n
            .filter(|tn| tn.kind == WindowTopNKind::RowNumber)
            .map(|tn| tn.limit)
    });

    let batch_bytes = batch_slice_memory_size(&batch);
    let sorted = if inner.full_sort_exprs.is_empty() {
        reservation.try_resize(batch_bytes)?;
        if let Some(limit) = unpart_rn_limit {
            batch.slice(0, batch.num_rows().min(limit))
        } else {
            batch
        }
    } else {
        // Reserve working space for input + sorted copy during lexsort/take.
        reservation.try_resize(batch_bytes.saturating_mul(2))?;
        let sort_cols: Vec<SortColumn> = inner
            .full_sort_exprs
            .iter()
            .map(|e| e.evaluate_to_sort_column(&batch))
            .collect::<Result<Vec<_>>>()?;
        let indices = lexsort_to_indices(&sort_cols, unpart_rn_limit)?;
        let taken = take_batch_rows(&batch, &indices)?;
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

struct BuiltTopNGroups {
    groups: PartitionTopKGroups,
    total_in: usize,
    kept_rows: usize,
}

enum TopNBuildOutcome {
    Built(BuiltTopNGroups),
    FallbackToSort,
    Cancelled,
}

#[expect(clippy::too_many_arguments)]
fn build_top_n_groups(
    inner: &WindowSinkInner,
    batches: &[RecordBatch],
    top_n: WindowTopN,
    total_rows: usize,
    base_res_bytes: usize,
    chunk_target: usize,
    reservation: &MemoryReservation,
    tx: &mpsc::Sender<RecordBatch>,
) -> Result<TopNBuildOutcome> {
    let part_converter = inner.make_part_converter()?;
    let order_converter = inner.make_order_converter()?;
    let partitioned = part_converter.is_some();
    let has_order_by = order_converter.is_some();

    let mut groups = PartitionTopKGroups::new(top_n, partitioned, has_order_by);
    let mut map_bytes = 0usize;
    let mut total_in = 0usize;
    let mut kept_rows = 0usize;
    let mut total_batch_bytes = 0usize;
    let probe_at = (total_rows / 16).clamp(256, 512);
    let unpart_probe_at = top_n.limit.saturating_mul(4).clamp(1_024, 4_096);

    for (b_idx, batch) in batches.iter().enumerate() {
        if tx.is_closed() {
            return Ok(TopNBuildOutcome::Cancelled);
        }
        let n = batch.num_rows();
        if n == 0 {
            continue;
        }
        total_batch_bytes =
            total_batch_bytes.saturating_add(batch_slice_memory_size(batch));
        let part_rows: Option<Rows> = if let Some(conv) = &part_converter {
            let cols = inner.evaluate_partition_keys(batch)?;
            Some(conv.convert_columns(&cols)?)
        } else {
            None
        };
        let order_rows: Option<Rows> = if let Some(conv) = &order_converter {
            let cols = inner.evaluate_order_keys(batch)?;
            Some(conv.convert_columns(&cols)?)
        } else {
            None
        };
        for r in 0..n {
            let p_row = part_rows.as_ref().map(|rows| rows.row(r));
            let o_row = order_rows.as_ref().map(|rows| rows.row(r));
            let p_key: &[u8] = p_row.as_ref().map_or(&[][..], AsRef::as_ref);
            let o_key: &[u8] = o_row.as_ref().map_or(&[][..], AsRef::as_ref);
            let coord = RowCoord {
                batch_idx: b_idx as u32,
                row_idx: r as u32,
            };
            let outcome = groups.push(top_n, has_order_by, p_key, o_key, coord);
            apply_bytes_delta(&mut map_bytes, outcome.bytes_delta);
            if outcome.accepted {
                kept_rows = kept_rows + 1 - outcome.evicted;
            }
            total_in += 1;

            // Adaptive finalize cost guard: abort early into the fast vectorized
            // `lexsort_to_indices` path when pruning is too low (small groups,
            // large K, or heavy ties on either partitioned or unpartitioned
            // `RANK`/`DENSE_RANK`).
            if partitioned
                && total_in >= probe_at
                && total_in < total_rows
                && (total_in == probe_at || total_in.is_multiple_of(1_024))
            {
                let g = groups.len();
                let min_total_kept = g.saturating_mul(top_n.limit);
                let high_kept_floor = min_total_kept.saturating_mul(3) >= total_rows;
                let high_discovery_low_prune = kept_rows.saturating_mul(5)
                    >= total_in.saturating_mul(2)
                    && g.saturating_mul(4) >= total_in;
                let heavy_ties_low_prune = total_in
                    >= min_total_kept.saturating_mul(2).max(512)
                    && kept_rows.saturating_mul(4) >= total_in.saturating_mul(3);
                if high_kept_floor || high_discovery_low_prune || heavy_ties_low_prune {
                    drop(part_rows);
                    drop(order_rows);
                    drop(groups);
                    reservation.resize(base_res_bytes);
                    return Ok(TopNBuildOutcome::FallbackToSort);
                }
            } else if !partitioned
                && top_n.kind != WindowTopNKind::RowNumber
                && total_in >= unpart_probe_at
                && total_in < total_rows
                && (total_in == unpart_probe_at || total_in.is_multiple_of(1_024))
                && kept_rows.saturating_mul(2) >= total_in
            {
                drop(part_rows);
                drop(order_rows);
                drop(groups);
                reservation.resize(base_res_bytes);
                return Ok(TopNBuildOutcome::FallbackToSort);
            }
        }
        drop(part_rows);
        drop(order_rows);
        reservation.try_resize(base_res_bytes.saturating_add(map_bytes))?;
    }

    // Reserve estimated chunk materialization headroom BEFORE emitting any row
    // so OOM triggers clean spill fallback without duplicating output.
    if kept_rows > 0 {
        let avg_row_bytes = (total_batch_bytes / total_in.max(1)).max(16);
        let chunk_est = kept_rows.min(chunk_target).saturating_mul(avg_row_bytes);
        reservation.try_resize(
            base_res_bytes
                .saturating_add(map_bytes)
                .saturating_add(chunk_est),
        )?;
    }

    Ok(TopNBuildOutcome::Built(BuiltTopNGroups {
        groups,
        total_in,
        kept_rows,
    }))
}

#[expect(clippy::too_many_arguments)]
async fn emit_built_top_n_groups(
    inner: &WindowSinkInner,
    batches: Vec<RecordBatch>,
    built: BuiltTopNGroups,
    chunk_target: usize,
    result_ops: &[Operator],
    batch_size: usize,
    tx: &mpsc::Sender<RecordBatch>,
    measurement: Option<&RunMetrics>,
) -> Result<()> {
    let BuiltTopNGroups {
        groups,
        total_in,
        kept_rows,
    } = built;

    #[cfg(test)]
    {
        TEST_TOPN_EXEC_COUNT.fetch_add(1, Ordering::Relaxed);
        TEST_TOPN_ROWS_IN.fetch_add(total_in, Ordering::Relaxed);
        TEST_TOPN_ROWS_KEPT.fetch_add(kept_rows, Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = total_in;

    if kept_rows == 0 || tx.is_closed() {
        return Ok(());
    }

    let mut chunk_coords: Vec<RowCoord> = Vec::with_capacity(kept_rows.min(chunk_target));
    let mut chunk_ranges: Vec<std::ops::Range<usize>> = Vec::new();

    #[expect(clippy::too_many_arguments)]
    async fn flush_top_n_chunk(
        inner: &WindowSinkInner,
        batches: &[RecordBatch],
        chunk_coords: &mut Vec<RowCoord>,
        chunk_ranges: &mut Vec<std::ops::Range<usize>>,
        result_ops: &[Operator],
        batch_size: usize,
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<bool> {
        if chunk_coords.is_empty() || tx.is_closed() {
            chunk_coords.clear();
            chunk_ranges.clear();
            return Ok(!tx.is_closed());
        }
        let chunk_batch = gather_coords(&inner.input_schema, batches, chunk_coords)?;
        evaluate_sorted_groups(
            inner,
            &chunk_batch,
            chunk_ranges,
            result_ops,
            batch_size,
            tx,
            measurement,
        )
        .await?;
        drop(chunk_batch);
        chunk_coords.clear();
        chunk_ranges.clear();
        Ok(!tx.is_closed())
    }

    match groups {
        PartitionTopKGroups::Single(g) => {
            g.into_sorted_coords(&mut chunk_coords);
            if !chunk_coords.is_empty() {
                chunk_ranges.push(0..chunk_coords.len());
                let _ = flush_top_n_chunk(
                    inner,
                    &batches,
                    &mut chunk_coords,
                    &mut chunk_ranges,
                    result_ops,
                    batch_size,
                    tx,
                    measurement,
                )
                .await?;
            }
        }
        PartitionTopKGroups::Partitioned(map) => {
            for (_, g) in map {
                if tx.is_closed() {
                    return Ok(());
                }
                let start = chunk_coords.len();
                g.into_sorted_coords(&mut chunk_coords);
                let end = chunk_coords.len();
                if end > start {
                    chunk_ranges.push(start..end);
                }
                if chunk_coords.len() >= chunk_target
                    && !flush_top_n_chunk(
                        inner,
                        &batches,
                        &mut chunk_coords,
                        &mut chunk_ranges,
                        result_ops,
                        batch_size,
                        tx,
                        measurement,
                    )
                    .await?
                {
                    return Ok(());
                }
            }
            if !chunk_coords.is_empty() {
                let _ = flush_top_n_chunk(
                    inner,
                    &batches,
                    &mut chunk_coords,
                    &mut chunk_ranges,
                    result_ops,
                    batch_size,
                    tx,
                    measurement,
                )
                .await?;
            }
        }
    }
    Ok(())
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

        // Verify we also have working room to evaluate this partition BEFORE
        // dropping `spill_files` so OOM cleanly falls through to recursive split
        // or sorted-run fallback with zero emitted rows.
        if !overflowed && !part_batches.is_empty() {
            let total_rows: usize = part_batches.iter().map(RecordBatch::num_rows).sum();
            let mut try_sort_path = true;
            if let Some(top_n) = inner.top_n {
                if top_n.limit == 0 {
                    drop(spill_files);
                    drop(part_batches);
                    drop(part_res);
                    return Ok(());
                }
                if should_try_top_n_heap(inner, top_n, total_rows) {
                    let chunk_target = batch_size.clamp(1, 4_096);
                    match build_top_n_groups(
                        inner,
                        &part_batches,
                        top_n,
                        total_rows,
                        loaded_bytes,
                        chunk_target,
                        &part_res,
                        tx,
                    ) {
                        Ok(TopNBuildOutcome::Built(built)) => {
                            drop(spill_files);
                            emit_built_top_n_groups(
                                inner,
                                part_batches,
                                built,
                                chunk_target,
                                result_ops,
                                batch_size,
                                tx,
                                measurement,
                            )
                            .await?;
                            drop(part_res);
                            return Ok(());
                        }
                        Ok(TopNBuildOutcome::Cancelled) => {
                            drop(spill_files);
                            drop(part_batches);
                            drop(part_res);
                            return Ok(());
                        }
                        Ok(TopNBuildOutcome::FallbackToSort) => {
                            part_res.resize(loaded_bytes);
                        }
                        Err(DataFusionError::ResourcesExhausted(_)) => {
                            overflowed = true;
                            try_sort_path = false;
                        }
                        Err(err) => {
                            drop(part_batches);
                            drop(part_res);
                            return Err(err);
                        }
                    }
                }
            }
            if try_sort_path {
                let work_need = if inner.full_sort_exprs.is_empty() {
                    loaded_bytes
                } else {
                    loaded_bytes.saturating_mul(2)
                };
                if part_res.try_resize(work_need).is_err() {
                    overflowed = true;
                }
            }
        }

        if !overflowed {
            // Unlink partition spill files immediately before evaluating.
            drop(spill_files);
            if !part_batches.is_empty() {
                evaluate_partition_batches_sorted(
                    inner,
                    part_batches,
                    loaded_bytes,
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
                    let permuted = take_batch_rows(&batch, &perm)?;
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

        if !inner.partition_by.is_empty()
            || (inner.top_n.is_some() && !inner.order_by.is_empty())
        {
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
        let mut indices = lexsort_to_indices(&sort_cols, None)?;
        if inner.partition_by.is_empty()
            && let Some(top_n) = inner.top_n
            && top_n.kind == WindowTopNKind::RowNumber
            && indices.len() > top_n.limit
        {
            indices = indices.slice(0, top_n.limit);
        }
        let sorted = take_batch_rows(&combined, &indices)?;
        drop(sort_cols);
        drop(indices);
        drop(combined);

        let mut writer =
            SyncSpillWriter::try_new(&spill.manager, "MorselWindowSortedRun")?;
        let mut offset = 0;
        let chunk = batch_size.clamp(1, 1_024);
        while offset < sorted.num_rows() {
            let take = (sorted.num_rows() - offset).min(chunk);
            if offset == 0 && take == sorted.num_rows() {
                writer.append_batch(&sorted)?;
            } else {
                // Copy into an exact-sized chunk so `max_record_batch_memory`
                // reflects the chunk rather than the full parent run buffer.
                let idx = UInt32Array::from_iter_values(
                    (offset as u32)..((offset + take) as u32),
                );
                let compact = take_batch_rows(&sorted, &idx)?;
                writer.append_batch(&compact)?;
            }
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
    // Register a sibling spillable reservation while sizing the merge fan-in so
    // `FairSpillPool` caps `merge_res` at <= 50% of the pool, leaving headroom
    // for `MorselWindowGroupEval` below.
    let merge_metrics_set = ExecutionPlanMetricsSet::new();
    let merge_metrics = BaselineMetrics::new(&merge_metrics_set, 0);
    let merge_res = MemoryConsumer::new("MorselWindowSortedMerge")
        .with_can_spill(true)
        .register(memory_pool);
    let merge_headroom_guard = MemoryConsumer::new("MorselWindowMergeHeadroom")
        .with_can_spill(true)
        .register(memory_pool);
    let mut merged = StreamingMergeBuilder::new()
        .with_sorted_spill_files(sorted_runs)
        .with_schema(Arc::clone(&inner.input_schema))
        .with_expressions(&ordering)
        .with_metrics(merge_metrics)
        .with_batch_size(batch_size.clamp(1, 1_024))
        .with_reservation(merge_res)
        .with_spill_manager(spill.manager.clone())
        .build()?;

    let key_converter = if inner.partition_sort_exprs.is_empty() {
        None
    } else {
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
        Some(RowConverter::new(key_fields)?)
    };
    let order_converter = if inner
        .top_n
        .is_some_and(|tn| tn.kind != WindowTopNKind::RowNumber)
    {
        inner.make_order_converter()?
    } else {
        None
    };

    struct StreamingTopNFilter {
        top_n: WindowTopN,
        rows_kept: usize,
        boundary_key: Option<Box<[u8]>>,
        distinct_keys: usize,
        last_key: Option<Box<[u8]>>,
        done: bool,
    }

    impl StreamingTopNFilter {
        fn new(top_n: WindowTopN) -> Self {
            Self {
                top_n,
                rows_kept: 0,
                boundary_key: None,
                distinct_keys: 0,
                last_key: None,
                done: top_n.limit == 0,
            }
        }

        fn reset(&mut self) {
            self.rows_kept = 0;
            self.boundary_key = None;
            self.distinct_keys = 0;
            self.last_key = None;
            self.done = self.top_n.limit == 0;
        }

        fn take_prefix(
            &mut self,
            len: usize,
            order_rows: Option<&Rows>,
            range_start: usize,
        ) -> usize {
            if self.done || len == 0 {
                return 0;
            }
            match self.top_n.kind {
                WindowTopNKind::RowNumber => {
                    let rem = self.top_n.limit.saturating_sub(self.rows_kept);
                    let keep = len.min(rem);
                    self.rows_kept += keep;
                    if self.rows_kept >= self.top_n.limit {
                        self.done = true;
                    }
                    keep
                }
                WindowTopNKind::Rank => {
                    let rows = order_rows.expect("Rank TopN requires order_by");
                    let mut keep = 0;
                    for i in 0..len {
                        let key = rows.row(range_start + i);
                        if self.rows_kept < self.top_n.limit {
                            self.rows_kept += 1;
                            keep += 1;
                            if self.rows_kept == self.top_n.limit {
                                self.boundary_key = Some(Box::from(key.as_ref()));
                            }
                        } else if self.boundary_key.as_deref() == Some(key.as_ref()) {
                            self.rows_kept += 1;
                            keep += 1;
                        } else {
                            self.done = true;
                            break;
                        }
                    }
                    keep
                }
                WindowTopNKind::DenseRank => {
                    let rows = order_rows.expect("DenseRank TopN requires order_by");
                    let mut keep = 0;
                    for i in 0..len {
                        let key = rows.row(range_start + i);
                        let same = self.last_key.as_deref() == Some(key.as_ref());
                        if !same {
                            if self.distinct_keys >= self.top_n.limit {
                                self.done = true;
                                break;
                            }
                            self.distinct_keys += 1;
                            self.last_key = Some(Box::from(key.as_ref()));
                        }
                        self.rows_kept += 1;
                        keep += 1;
                    }
                    keep
                }
            }
        }
    }

    let mut top_n_filter = inner.top_n.map(StreamingTopNFilter::new);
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
        let order_rows: Option<Rows> = if let Some(conv) = &order_converter {
            let cols = inner.evaluate_order_keys(&batch)?;
            Some(conv.convert_columns(&cols)?)
        } else {
            None
        };

        if let Some(ref key_conv) = key_converter {
            let part_cols: Vec<SortColumn> = inner
                .partition_sort_exprs
                .iter()
                .map(|e| e.evaluate_to_sort_column(&batch))
                .collect::<Result<Vec<_>>>()?;
            let ranges = evaluate_partition_ranges(n, &part_cols)?;
            let key_arrays: Vec<ArrayRef> =
                part_cols.iter().map(|c| Arc::clone(&c.values)).collect();
            let rows = key_conv.convert_columns(&key_arrays)?;

            for range in ranges {
                if tx.is_closed() {
                    return Ok(());
                }
                let row_key = rows.row(range.start);
                let same_as_cur = cur_key.as_ref().is_some_and(|k| k.row() == row_key);
                if !same_as_cur && !cur_group.is_empty() {
                    let group_batch = if cur_group.len() == 1 {
                        cur_group.pop().unwrap()
                    } else {
                        let c = concat_batches_compact_views(
                            &inner.input_schema,
                            &cur_group,
                        )?;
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
                    if let Some(f) = top_n_filter.as_mut() {
                        f.reset();
                    }
                }
                let raw_len = range.end - range.start;
                let keep_len = if let Some(f) = top_n_filter.as_mut() {
                    f.take_prefix(raw_len, order_rows.as_ref(), range.start)
                } else {
                    raw_len
                };
                if keep_len == 0 {
                    continue;
                }
                let slice = batch.slice(range.start, keep_len);
                let s_bytes = batch_slice_memory_size(&slice);
                cur_group_bytes = cur_group_bytes.saturating_add(s_bytes);
                group_res.try_resize(cur_group_bytes)?;
                cur_group.push(slice);
            }
        } else {
            // Unpartitioned sorted-spill Top-N fallback: single partition, stop
            // merging as soon as the Top-K boundary is crossed.
            let keep_len = if let Some(f) = top_n_filter.as_mut() {
                f.take_prefix(n, order_rows.as_ref(), 0)
            } else {
                n
            };
            if keep_len > 0 {
                let slice = batch.slice(0, keep_len);
                let s_bytes = batch_slice_memory_size(&slice);
                cur_group_bytes = cur_group_bytes.saturating_add(s_bytes);
                group_res.try_resize(cur_group_bytes)?;
                cur_group.push(slice);
            }
            if top_n_filter.as_ref().is_some_and(|f| f.done) {
                break;
            }
        }
    }
    drop(merged);
    drop(merge_headroom_guard);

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

#[cfg(test)]
mod top_n_unit_tests {
    use super::*;

    fn push_u32_keys(top_n: WindowTopN, keys: &[u32]) -> Vec<(u32, u32)> {
        let mut g = PartitionTopK::new(top_n, true);
        for (idx, &k) in keys.iter().enumerate() {
            let bytes = k.to_be_bytes();
            let _ = g.push(
                &bytes,
                RowCoord {
                    batch_idx: 0,
                    row_idx: idx as u32,
                },
            );
        }
        let mut coords = Vec::new();
        g.into_sorted_coords(&mut coords);
        coords
            .into_iter()
            .map(|c| (keys[c.row_idx as usize], c.row_idx))
            .collect()
    }

    #[test]
    fn partition_top_k_row_number_basic_and_ties() {
        let out = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::RowNumber,
                limit: 3,
            },
            &[50, 10, 20, 20, 20, 5, 30],
        );
        let kept_keys: Vec<u32> = out.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept_keys, vec![5, 10, 20]);
    }

    #[test]
    fn partition_top_k_rank_preserves_boundary_ties_and_evicts_cleanly() {
        // Keys with ties crossing K = 3:
        // Sorted: [5, 5, 10, 20, 20, 20, 30] -> ranks: [1, 1, 3, 4, 4, 4, 7]
        let out = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::Rank,
                limit: 3,
            },
            &[10, 20, 20, 20, 5, 30, 5],
        );
        let kept_keys: Vec<u32> = out.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept_keys, vec![5, 5, 10]);

        // Heavy ties AT boundary K = 2:
        // Sorted: [10, 20, 20, 20, 20, 30] -> ranks: [1, 2, 2, 2, 2, 6]
        let out2 = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::Rank,
                limit: 2,
            },
            &[30, 20, 20, 10, 20, 20],
        );
        let kept2: Vec<u32> = out2.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept2, vec![10, 20, 20, 20, 20]);

        // Heavy ties at rank 1 crossing K = 2:
        // Sorted: [10, 10, 10, 20] -> ranks: [1, 1, 1, 4]
        let out3 = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::Rank,
                limit: 2,
            },
            &[20, 10, 10, 10],
        );
        let kept3: Vec<u32> = out3.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept3, vec![10, 10, 10]);
    }

    #[test]
    fn partition_top_k_dense_rank_keeps_k_distinct_keys_with_all_ties() {
        // Distinct keys sorted: 5 (2x), 10 (3x), 20 (2x), 30 (1x)
        // DENSE_RANK <= 2 -> all 5s and all 10s (5 rows total)
        let out = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::DenseRank,
                limit: 2,
            },
            &[30, 20, 10, 10, 5, 20, 10, 5],
        );
        let kept: Vec<u32> = out.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept, vec![5, 5, 10, 10, 10]);
    }

    #[test]
    fn partition_top_k_zero_and_one() {
        assert!(
            push_u32_keys(
                WindowTopN {
                    kind: WindowTopNKind::Rank,
                    limit: 0,
                },
                &[1, 2, 3]
            )
            .is_empty()
        );
        let out = push_u32_keys(
            WindowTopN {
                kind: WindowTopNKind::Rank,
                limit: 1,
            },
            &[10, 10, 5, 5, 5, 10],
        );
        let kept: Vec<u32> = out.into_iter().map(|(k, _)| k).collect();
        assert_eq!(kept, vec![5, 5, 5]);
    }
}
