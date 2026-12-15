// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use arrow::array::types::{
    Date32Type, Date64Type, Decimal128Type, DurationMicrosecondType,
    DurationMillisecondType, DurationNanosecondType, DurationSecondType, Int8Type,
    Int16Type, Int32Type, Int64Type, Time32MillisecondType, Time32SecondType,
    Time64MicrosecondType, Time64NanosecondType, TimestampMicrosecondType,
    TimestampMillisecondType, TimestampNanosecondType, TimestampSecondType, UInt8Type,
    UInt16Type, UInt32Type, UInt64Type,
};
use arrow::array::{
    Array, ArrayRef, ArrowPrimitiveType, BinaryArray, BinaryViewArray, Decimal128Array,
    Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, LargeBinaryArray,
    LargeStringArray, NullBufferBuilder, PrimitiveArray, RecordBatch, StringArray,
    StringViewArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array, new_null_array,
};
use arrow::compute::{take, take_record_batch};
use arrow::datatypes::{
    DECIMAL128_MAX_PRECISION, DECIMAL128_MAX_SCALE, DataType, DecimalType, Field, Schema,
    SchemaRef, TimeUnit,
};
use arrow::error::ArrowError;
use arrow::row::{RowConverter, SortField};
use datafusion_common::tree_node::TreeNodeRecursion;
use datafusion_common::utils::memory::get_record_batch_memory_size;
use datafusion_common::{
    DataFusionError, HashMap, Result, ScalarValue, exec_err, internal_err,
};
use datafusion_common_runtime::SpawnedTask;
use datafusion_execution::memory_pool::{MemoryPool, MemoryReservation};
use datafusion_expr::expr::{AggregateFunctionParams, physical_name};
use datafusion_expr::logical_plan::Aggregate;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{
    Accumulator, EmitTo, Expr, GroupingSet, GroupsAccumulator, Operator as ExprOperator,
};
use datafusion_functions_aggregate::average::Avg;
use datafusion_functions_aggregate::count::Count;
use datafusion_functions_aggregate::min_max::{Max, Min};
use datafusion_functions_aggregate::stddev::{Stddev, StddevPop};
use datafusion_functions_aggregate::sum::Sum;
use datafusion_functions_aggregate::variance::{VariancePopulation, VarianceSample};
use datafusion_physical_expr::aggregate::{
    AggregateFunctionExpr, LoweredAggregateBuilder,
};
use datafusion_physical_expr::expressions::{BinaryExpr, CastExpr, Column, Literal};
#[cfg(feature = "parquet")]
use datafusion_physical_expr::expressions::{
    DynamicFilterPhysicalExpr, InListExpr, IsNullExpr,
};
use datafusion_physical_expr::{
    GroupsAccumulatorAdapter, PhysicalExpr, create_physical_expr,
};
use datafusion_physical_plan::aggregates::PhysicalGroupBy;
use datafusion_physical_plan::aggregates::group_values::{
    GroupValues, PackedMultiIntGroupValues, new_group_values,
    new_group_values_unpacked_with_random_state, new_group_values_with_random_state,
};
use datafusion_physical_plan::aggregates::order::GroupOrdering as GroupClustering;
use datafusion_physical_plan::execution_plan::apply_expression_roots;
use datafusion_session::Session;
use futures::StreamExt;
use itertools::Itertools;
use parking_lot::Mutex;
use tokio::sync::{Notify, mpsc};

use super::batch::{
    BatchView, Selection, collect_expr_column_indices, remap_expr_columns,
};
use super::count::count_overflow;
use super::group_count::{GroupCountState, IntKeyHash, IntKeyType, hash_int_key_array};
use super::metrics::{self, RunMetrics};
#[cfg(feature = "parquet")]
use super::parquet::{FrozenGroupFilterBinding, ReadyReaders};
use super::radix_agg::{
    DIRECT_SCATTER_REPROBE_ROWS, MIN_DIRECT_SCATTER_ROWS, NULL_GROUP_HASH,
    PREAGG_FLUSH_BYTES, PREAGG_FLUSH_GROUPS, PushPartialOutcome, RADIX_TRANSITION_GROUPS,
    RadixFinalizeConfig, RadixGroupMerger, RadixPartitionStore, ResultOpsRef,
    SharedRadixAggState, SharedRadixWorkerTicket, emit_finalized_batch,
    finalize_and_emit_radix, group_random_state, has_float_group_type,
    hash_group_columns, is_low_dedup_ratio,
};
use super::sort::gc_view_batch;
use super::spill::SpillContext;
use super::{Operator, apply_operators, supported_expr};

const MERGE_CHUNK_SIZE: usize = 4096;
const MAX_KEPT_LITERAL_ARRAY_BYTES: usize = 1024 * 1024;

#[derive(Clone, Debug)]
struct GroupingSetSpec {
    groups: Vec<Vec<bool>>,
    grouping_ids: Vec<u64>,
    grouping_id_type: DataType,
    empty_group_indices: Vec<usize>,
    col_has_null_mask: Vec<bool>,
}

impl GroupingSetSpec {
    fn try_from_grouping_set<'a>(
        gs: &'a GroupingSet,
    ) -> std::result::Result<(Vec<&'a Expr>, Self), String> {
        let (distinct_exprs, groups): (Vec<&'a Expr>, Vec<Vec<bool>>) = match gs {
            GroupingSet::GroupingSets(sets) => {
                let mut all_exprs: Vec<&'a Expr> = Vec::new();
                for expr in sets.iter().flatten() {
                    if !all_exprs.contains(&expr) {
                        all_exprs.push(expr);
                    }
                }
                let merged_sets = sets
                    .iter()
                    .map(|set| all_exprs.iter().map(|e| !set.contains(e)).collect())
                    .collect();
                (all_exprs, merged_sets)
            }
            GroupingSet::Cube(exprs) => {
                let n = exprs.len();
                if n > 64 {
                    return Err(
                        "Grouping sets with more than 64 columns are not supported"
                            .into(),
                    );
                }
                let mut groups =
                    Vec::with_capacity(1usize.checked_shl(n as u32).unwrap_or(0));
                groups.push(vec![false; n]);
                for null_count in 1..=n {
                    for null_idx in (0..n).combinations(null_count) {
                        let mut next_group = vec![false; n];
                        for i in null_idx {
                            next_group[i] = true;
                        }
                        groups.push(next_group);
                    }
                }
                (exprs.iter().collect(), groups)
            }
            GroupingSet::Rollup(exprs) => {
                let n = exprs.len();
                let mut groups = Vec::with_capacity(n + 1);
                for total in 0..=n {
                    let group = (0..n).map(|idx| idx >= total).collect();
                    groups.push(group);
                }
                (exprs.iter().collect(), groups)
            }
        };

        let n = distinct_exprs.len();
        if n > 64 {
            return Err(
                "Grouping sets with more than 64 columns are not supported".into()
            );
        }

        let mut counts: HashMap<&[bool], usize> = HashMap::with_capacity(groups.len());
        for group in &groups {
            *counts.entry(group.as_slice()).or_insert(0) += 1;
        }
        let max_ordinal = counts.into_values().max().unwrap_or(0).saturating_sub(1);
        let ordinal_bits = usize::BITS as usize - max_ordinal.leading_zeros() as usize;
        let total_bits = n + ordinal_bits;
        if total_bits > 64 {
            return Err(format!(
                "Grouping sets with {n} columns and maximum duplicate ordinal {max_ordinal} require {total_bits} bits, which exceeds 64"
            ));
        }

        let grouping_id_type = Aggregate::grouping_id_type(n, max_ordinal);
        let mut ordinals: HashMap<&[bool], usize> = HashMap::with_capacity(groups.len());
        let mut grouping_ids = Vec::with_capacity(groups.len());
        let mut empty_group_indices = Vec::new();
        let mut col_has_null_mask = vec![false; n];

        for (idx, group) in groups.iter().enumerate() {
            let entry = ordinals.entry(group.as_slice()).or_insert(0);
            let ordinal = *entry;
            *entry += 1;

            let semantic_id = group
                .iter()
                .fold(0u64, |acc, &is_null| (acc << 1) | u64::from(is_null));
            let full_id = if ordinal == 0 {
                semantic_id
            } else {
                semantic_id | ((ordinal as u64) << n)
            };
            grouping_ids.push(full_id);

            if group.iter().all(|&is_null| is_null) {
                empty_group_indices.push(idx);
            }
            for (j, &is_null) in group.iter().enumerate() {
                if is_null {
                    col_has_null_mask[j] = true;
                }
            }
        }
        drop(ordinals);

        Ok((
            distinct_exprs,
            Self {
                groups,
                grouping_ids,
                grouping_id_type,
                empty_group_indices,
                col_has_null_mask,
            },
        ))
    }

    fn grouping_id_array(&self, g_idx: usize, num_rows: usize) -> ArrayRef {
        let id = self.grouping_ids[g_idx];
        match self.grouping_id_type {
            DataType::UInt8 => Arc::new(UInt8Array::from(vec![id as u8; num_rows])),
            DataType::UInt16 => Arc::new(UInt16Array::from(vec![id as u16; num_rows])),
            DataType::UInt32 => Arc::new(UInt32Array::from(vec![id as u32; num_rows])),
            DataType::UInt64 => Arc::new(UInt64Array::from(vec![id; num_rows])),
            _ => unreachable!("unexpected __grouping_id type"),
        }
    }

    fn grouping_id_array_for_values(&self, ids: &[u64]) -> ArrayRef {
        match self.grouping_id_type {
            DataType::UInt8 => {
                Arc::new(UInt8Array::from_iter_values(ids.iter().map(|&v| v as u8)))
            }
            DataType::UInt16 => {
                Arc::new(UInt16Array::from_iter_values(ids.iter().map(|&v| v as u16)))
            }
            DataType::UInt32 => {
                Arc::new(UInt32Array::from_iter_values(ids.iter().map(|&v| v as u32)))
            }
            DataType::UInt64 => {
                Arc::new(UInt64Array::from_iter_values(ids.iter().copied()))
            }
            _ => unreachable!("unexpected __grouping_id type"),
        }
    }
}

pub(super) fn validate_aggregate(
    aggregate: &Aggregate,
) -> Result<std::result::Result<(), String>> {
    if aggregate.group_expr.is_empty() && aggregate.aggr_expr.is_empty() {
        return Ok(Err(
            "empty aggregate is not supported in native morsel aggregates".into(),
        ));
    }
    if let [Expr::GroupingSet(gs)] = aggregate.group_expr.as_slice() {
        let (distinct_exprs, _) = match GroupingSetSpec::try_from_grouping_set(gs) {
            Ok(v) => v,
            Err(reason) => return Ok(Err(reason)),
        };
        for expr in distinct_exprs {
            if !supported_expr(expr)? {
                return Ok(Err(format!("unsupported GROUP BY expression: {expr}")));
            }
        }
    } else {
        for expr in &aggregate.group_expr {
            if matches!(expr, Expr::GroupingSet(_)) {
                return Ok(Err(
                    "GroupingSet must be the only group expression in native morsel aggregates"
                        .into(),
                ));
            }
            if !supported_expr(expr)? {
                return Ok(Err(format!("unsupported GROUP BY expression: {expr}")));
            }
        }
    }
    for expr in &aggregate.aggr_expr {
        let mut unaliased = expr;
        while let Expr::Alias(alias) = unaliased {
            unaliased = &alias.expr;
        }
        let Expr::AggregateFunction(function) = unaliased else {
            return Ok(Err(format!("unsupported aggregate expression: {expr}")));
        };
        let AggregateFunctionParams {
            args,
            distinct,
            filter,
            order_by,
            null_treatment,
        } = &function.params;
        let inner = function
            .func
            .inner_aggregate_udf()
            .map_or(function.func.inner(), |u| u.inner());
        let supported_func = inner.is::<Count>()
            || inner.is::<Sum>()
            || inner.is::<Min>()
            || inner.is::<Max>()
            || inner.is::<Avg>()
            || inner.is::<Stddev>()
            || inner.is::<StddevPop>()
            || inner.is::<VarianceSample>()
            || inner.is::<VariancePopulation>();
        if !supported_func {
            return Ok(Err(format!(
                "unsupported aggregate function '{}' in native morsel aggregates",
                function.func.name()
            )));
        }
        if *distinct && !(inner.is::<Count>() && args.len() == 1) {
            return Ok(Err(format!(
                "DISTINCT aggregates are only supported for single-argument COUNT(DISTINCT expr) in native morsel aggregates: {expr}"
            )));
        }
        if filter.is_some() {
            return Ok(Err(format!(
                "FILTER clauses are not supported in native morsel aggregates: {expr}"
            )));
        }
        if !order_by.is_empty() {
            return Ok(Err(format!(
                "ORDER BY in aggregate functions is not supported in native morsel aggregates: {expr}"
            )));
        }
        if null_treatment.is_some() {
            return Ok(Err(format!(
                "null treatment in aggregate functions is not supported in native morsel aggregates: {expr}"
            )));
        }
        for arg in args {
            if !supported_expr(arg)? {
                return Ok(Err(format!(
                    "unsupported aggregate argument expression: {arg}"
                )));
            }
        }
    }
    Ok(Ok(()))
}

struct LiteralCache {
    value: ScalarValue,
    cached: Option<ArrayRef>,
}

impl LiteralCache {
    fn new(value: ScalarValue) -> Self {
        Self {
            value,
            cached: None,
        }
    }

    fn array_of_size(&mut self, size: usize) -> Result<ArrayRef> {
        if let Some(cached) = &self.cached
            && cached.len() >= size
        {
            return Ok(cached.slice(0, size));
        }
        let array = self.value.to_array_of_size(size)?;
        if array.get_array_memory_size() <= MAX_KEPT_LITERAL_ARRAY_BYTES {
            self.cached = Some(Arc::clone(&array));
        }
        Ok(array)
    }
}

struct ArgEvaluator {
    expr: Arc<dyn PhysicalExpr>,
    literal: Option<LiteralCache>,
}

impl ArgEvaluator {
    fn new(expr: Arc<dyn PhysicalExpr>) -> Self {
        let literal = expr
            .downcast_ref::<Literal>()
            .map(|lit| LiteralCache::new(lit.value().clone()));
        Self { expr, literal }
    }

    fn evaluate(&mut self, batch: &RecordBatch) -> Result<ArrayRef> {
        match &mut self.literal {
            Some(literal) => literal.array_of_size(batch.num_rows()),
            None => self
                .expr
                .evaluate(batch)?
                .into_array_of_size(batch.num_rows()),
        }
    }
}

fn create_groups_accumulator(
    aggr_expr: &Arc<AggregateFunctionExpr>,
    validate_adapter: bool,
) -> Result<Box<dyn GroupsAccumulator>> {
    if aggr_expr.groups_accumulator_supported() {
        aggr_expr.create_groups_accumulator()
    } else {
        if validate_adapter {
            let _ = aggr_expr.create_accumulator()?;
        }
        let expr = Arc::clone(aggr_expr);
        Ok(Box::new(GroupsAccumulatorAdapter::new(move || {
            expr.create_accumulator()
        })))
    }
}

fn arrays_memory_size(arrays: &[ArrayRef]) -> usize {
    arrays
        .iter()
        .map(|array| array.get_array_memory_size())
        .fold(0usize, usize::saturating_add)
}

/// Exact `Decimal128` averager matching `DecimalAverager::<Decimal128Type>` in
/// `datafusion-functions-aggregate-common`.
#[derive(Clone, Copy, Debug)]
struct Decimal128Averager {
    scale_mul: i128,
    target_precision: u8,
    target_scale: i8,
}

impl Decimal128Averager {
    fn try_new(sum_scale: i8, target_precision: u8, target_scale: i8) -> Result<Self> {
        if sum_scale < 0
            || target_scale < sum_scale
            || target_scale > DECIMAL128_MAX_SCALE
            || target_precision > DECIMAL128_MAX_PRECISION
        {
            return exec_err!("Arithmetic Overflow in AvgAccumulator");
        }
        let sum_mul = 10_i128.wrapping_pow(sum_scale as u32);
        let target_mul = 10_i128.wrapping_pow(target_scale as u32);
        if target_mul < sum_mul {
            return exec_err!("Arithmetic Overflow in AvgAccumulator");
        }
        let scale_mul = target_mul.wrapping_div(sum_mul);
        Ok(Self {
            scale_mul,
            target_precision,
            target_scale,
        })
    }

    #[inline(always)]
    fn avg(&self, sum: i128, count: i64) -> Result<i128> {
        if let Some(scaled) = sum.checked_mul(self.scale_mul) {
            let new_value = scaled.wrapping_div(count as i128);
            if Decimal128Type::validate_decimal_precision(
                new_value,
                self.target_precision,
                self.target_scale,
            )
            .is_ok()
            {
                return Ok(new_value);
            }
        }
        exec_err!("Arithmetic Overflow in AvgAccumulator")
    }
}

#[inline(always)]
fn checked_mul_i128_fast(a: i128, b: i128) -> Result<i128> {
    let a64 = a as i64;
    let b64 = b as i64;
    // Two `i64` values have product bounded by `2^126 < i128::MAX`, so the
    // fast path avoids compiler-rt `__muloti4` while keeping exact overflow checks.
    if (a64 as i128 == a) && (b64 as i128 == b) {
        Ok((a64 as i128) * (b64 as i128))
    } else {
        checked_mul_i128_slow(a, b)
    }
}

#[cold]
#[inline(never)]
fn checked_mul_i128_slow(a: i128, b: i128) -> Result<i128> {
    a.checked_mul(b).ok_or_else(|| {
        DataFusionError::ArrowError(
            Box::new(ArrowError::ArithmeticOverflow(format!(
                "Overflow happened on: {a} * {b}"
            ))),
            None,
        )
    })
}

#[inline(always)]
fn checked_add_i128(a: i128, b: i128) -> Result<i128> {
    a.checked_add(b).ok_or_else(|| {
        DataFusionError::ArrowError(
            Box::new(ArrowError::ArithmeticOverflow(format!(
                "Overflow happened on: {a} + {b}"
            ))),
            None,
        )
    })
}

#[inline(always)]
fn checked_sub_i128(a: i128, b: i128) -> Result<i128> {
    a.checked_sub(b).ok_or_else(|| {
        DataFusionError::ArrowError(
            Box::new(ArrowError::ArithmeticOverflow(format!(
                "Overflow happened on: {a} - {b}"
            ))),
            None,
        )
    })
}

/// Fused `Decimal128` input expression evaluated directly without intermediate
/// array allocations while preserving exact `arrow-arith` overflow and NULL semantics.
#[derive(Clone, Copy, Debug)]
enum Decimal128Input {
    Col(usize),
    MulColCol { a: usize, b: usize },
    MulColAddLit { a: usize, b: usize, lit: i128 },
    MulColSubFromLit { a: usize, b: usize, lit: i128 },
    MulColSubLit { a: usize, b: usize, lit: i128 },
}

impl Decimal128Input {
    fn remap(&self, needed_columns: &[usize]) -> Option<Self> {
        let map = |idx: usize| needed_columns.binary_search(&idx).ok();
        match *self {
            Self::Col(c) => Some(Self::Col(map(c)?)),
            Self::MulColCol { a, b } => Some(Self::MulColCol {
                a: map(a)?,
                b: map(b)?,
            }),
            Self::MulColAddLit { a, b, lit } => Some(Self::MulColAddLit {
                a: map(a)?,
                b: map(b)?,
                lit,
            }),
            Self::MulColSubFromLit { a, b, lit } => Some(Self::MulColSubFromLit {
                a: map(a)?,
                b: map(b)?,
                lit,
            }),
            Self::MulColSubLit { a, b, lit } => Some(Self::MulColSubLit {
                a: map(a)?,
                b: map(b)?,
                lit,
            }),
        }
    }

    fn eval_to_array(&self, batch: &RecordBatch, out_dt: &DataType) -> Result<ArrayRef> {
        let (p, s) = match out_dt {
            DataType::Decimal128(p, s) => (*p, *s),
            _ => {
                return internal_err!(
                    "Decimal128Input expected Decimal128 output type, got {out_dt}"
                );
            }
        };
        let n = batch.num_rows();
        match *self {
            Self::Col(c) => {
                let arr = batch
                    .column(c)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 column at index {c}"
                        )
                    })?;
                Ok(Arc::new(arr.clone().with_precision_and_scale(p, s)?))
            }
            Self::MulColCol { a, b }
            | Self::MulColAddLit { a, b, .. }
            | Self::MulColSubFromLit { a, b, .. }
            | Self::MulColSubLit { a, b, .. } => {
                let arr_a = batch
                    .column(a)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 column at index {a}"
                        )
                    })?;
                let arr_b = batch
                    .column(b)
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 column at index {b}"
                        )
                    })?;
                let va = arr_a.values();
                let vb = arr_b.values();
                let mut out = Vec::with_capacity(n);
                let nulls = if arr_a.null_count() == 0 && arr_b.null_count() == 0 {
                    match *self {
                        Self::MulColCol { .. } => {
                            for (&a_v, &b_v) in va.iter().zip(vb.iter()) {
                                out.push(checked_mul_i128_fast(a_v, b_v)?);
                            }
                        }
                        Self::MulColAddLit { lit, .. } => {
                            for (&a_v, &b_v) in va.iter().zip(vb.iter()) {
                                let rhs = checked_add_i128(lit, b_v)?;
                                out.push(checked_mul_i128_fast(a_v, rhs)?);
                            }
                        }
                        Self::MulColSubFromLit { lit, .. } => {
                            for (&a_v, &b_v) in va.iter().zip(vb.iter()) {
                                let rhs = checked_sub_i128(lit, b_v)?;
                                out.push(checked_mul_i128_fast(a_v, rhs)?);
                            }
                        }
                        Self::MulColSubLit { lit, .. } => {
                            for (&a_v, &b_v) in va.iter().zip(vb.iter()) {
                                let rhs = checked_sub_i128(b_v, lit)?;
                                out.push(checked_mul_i128_fast(a_v, rhs)?);
                            }
                        }
                        Self::Col(_) => unreachable!(),
                    }
                    None
                } else {
                    let na = arr_a.nulls();
                    let nb = arr_b.nulls();
                    let mut nb_builder = NullBufferBuilder::new(n);
                    for i in 0..n {
                        let valid = na.is_none_or(|m| m.is_valid(i))
                            && nb.is_none_or(|m| m.is_valid(i));
                        if valid {
                            let val = match *self {
                                Self::MulColCol { .. } => {
                                    checked_mul_i128_fast(va[i], vb[i])?
                                }
                                Self::MulColAddLit { lit, .. } => {
                                    let rhs = checked_add_i128(lit, vb[i])?;
                                    checked_mul_i128_fast(va[i], rhs)?
                                }
                                Self::MulColSubFromLit { lit, .. } => {
                                    let rhs = checked_sub_i128(lit, vb[i])?;
                                    checked_mul_i128_fast(va[i], rhs)?
                                }
                                Self::MulColSubLit { lit, .. } => {
                                    let rhs = checked_sub_i128(vb[i], lit)?;
                                    checked_mul_i128_fast(va[i], rhs)?
                                }
                                Self::Col(_) => unreachable!(),
                            };
                            out.push(val);
                            nb_builder.append_non_null();
                        } else {
                            out.push(0);
                            nb_builder.append_null();
                        }
                    }
                    nb_builder.finish()
                };
                Ok(Arc::new(
                    Decimal128Array::new(out.into(), nulls)
                        .with_precision_and_scale(p, s)?,
                ))
            }
        }
    }
}

fn unwrap_decimal128_noop_cast<'a>(
    mut expr: &'a Arc<dyn PhysicalExpr>,
    schema: &SchemaRef,
) -> &'a Arc<dyn PhysicalExpr> {
    while let Some(cast) = expr.downcast_ref::<CastExpr>() {
        let Ok(DataType::Decimal128(p_in, s_in)) = cast.expr().data_type(schema) else {
            break;
        };
        if let DataType::Decimal128(p_out, s_out) = *cast.cast_type()
            && s_in == s_out
            && p_out >= p_in
        {
            expr = cast.expr();
        } else {
            break;
        }
    }
    expr
}

fn extract_scaled_decimal128_lit(
    expr: &Arc<dyn PhysicalExpr>,
    target_scale: i8,
) -> Option<i128> {
    let lit = expr.downcast_ref::<Literal>()?;
    let ScalarValue::Decimal128(Some(val), _, lit_scale) = *lit.value() else {
        return None;
    };
    match lit_scale.cmp(&target_scale) {
        std::cmp::Ordering::Equal => Some(val),
        std::cmp::Ordering::Less => {
            let diff = u32::try_from(target_scale as i16 - lit_scale as i16).ok()?;
            let pow = 10_i128.checked_pow(diff)?;
            val.checked_mul(pow)
        }
        std::cmp::Ordering::Greater => None,
    }
}

fn try_extract_decimal128_input(
    expr: &Arc<dyn PhysicalExpr>,
    schema: &SchemaRef,
) -> Option<Decimal128Input> {
    let expr = unwrap_decimal128_noop_cast(expr, schema);
    let DataType::Decimal128(_, out_s) = expr.data_type(schema).ok()? else {
        return None;
    };
    if let Some(col) = expr.downcast_ref::<Column>() {
        return Some(Decimal128Input::Col(col.index()));
    }
    let bin = expr.downcast_ref::<BinaryExpr>()?;
    if *bin.op() != ExprOperator::Multiply {
        return None;
    }
    let left = unwrap_decimal128_noop_cast(bin.left(), schema);
    let right = unwrap_decimal128_noop_cast(bin.right(), schema);
    let (DataType::Decimal128(_, s1), DataType::Decimal128(_, s2)) =
        (left.data_type(schema).ok()?, right.data_type(schema).ok()?)
    else {
        return None;
    };
    if s1 as i16 + s2 as i16 != out_s as i16 || out_s > DECIMAL128_MAX_SCALE {
        return None;
    }
    if let (Some(ca), Some(cb)) = (
        left.downcast_ref::<Column>(),
        right.downcast_ref::<Column>(),
    ) {
        return Some(Decimal128Input::MulColCol {
            a: ca.index(),
            b: cb.index(),
        });
    }
    let match_col_and_linear =
        |col_expr: &Arc<dyn PhysicalExpr>, lin_expr: &Arc<dyn PhysicalExpr>| {
            let ca = col_expr.downcast_ref::<Column>()?;
            let lin = lin_expr.downcast_ref::<BinaryExpr>()?;
            if !matches!(lin.op(), ExprOperator::Plus | ExprOperator::Minus) {
                return None;
            }
            let DataType::Decimal128(_, lin_s) = lin_expr.data_type(schema).ok()? else {
                return None;
            };
            let ll = unwrap_decimal128_noop_cast(lin.left(), schema);
            let lr = unwrap_decimal128_noop_cast(lin.right(), schema);
            let (DataType::Decimal128(_, sll), DataType::Decimal128(_, slr)) =
                (ll.data_type(schema).ok()?, lr.data_type(schema).ok()?)
            else {
                return None;
            };
            if sll.max(slr) != lin_s {
                return None;
            }
            match *lin.op() {
                ExprOperator::Plus => {
                    if let Some(cb) = lr.downcast_ref::<Column>()
                        && slr == lin_s
                        && let Some(lit) = extract_scaled_decimal128_lit(ll, lin_s)
                    {
                        return Some(Decimal128Input::MulColAddLit {
                            a: ca.index(),
                            b: cb.index(),
                            lit,
                        });
                    }
                    if let Some(cb) = ll.downcast_ref::<Column>()
                        && sll == lin_s
                        && let Some(lit) = extract_scaled_decimal128_lit(lr, lin_s)
                    {
                        return Some(Decimal128Input::MulColAddLit {
                            a: ca.index(),
                            b: cb.index(),
                            lit,
                        });
                    }
                    None
                }
                ExprOperator::Minus => {
                    if let Some(cb) = lr.downcast_ref::<Column>()
                        && slr == lin_s
                        && let Some(lit) = extract_scaled_decimal128_lit(ll, lin_s)
                    {
                        return Some(Decimal128Input::MulColSubFromLit {
                            a: ca.index(),
                            b: cb.index(),
                            lit,
                        });
                    }
                    if let Some(cb) = ll.downcast_ref::<Column>()
                        && sll == lin_s
                        && let Some(lit) = extract_scaled_decimal128_lit(lr, lin_s)
                    {
                        return Some(Decimal128Input::MulColSubLit {
                            a: ca.index(),
                            b: cb.index(),
                            lit,
                        });
                    }
                    None
                }
                _ => None,
            }
        };
    match_col_and_linear(left, right).or_else(|| match_col_and_linear(right, left))
}

/// Fused evaluator for hot `Decimal128` projection expressions (`a * b`,
/// `a * (lit ± b)`, and `e1 - e2` such as TPC-H Q1/Q9) avoiding intermediate
/// array allocations and `__muloti4` calls while preserving exact overflow/NULL parity.
pub(super) fn try_eval_fast_decimal128_expr(
    expr: &Arc<dyn PhysicalExpr>,
    batch: &RecordBatch,
    out_dt: &DataType,
) -> Result<Option<ArrayRef>> {
    let DataType::Decimal128(out_p, out_s) = *out_dt else {
        return Ok(None);
    };
    let schema = batch.schema();
    if let Some(input) = try_extract_decimal128_input(expr, &schema)
        && !matches!(input, Decimal128Input::Col(_))
    {
        return Ok(Some(input.eval_to_array(batch, out_dt)?));
    }
    let unwrapped = unwrap_decimal128_noop_cast(expr, &schema);
    let Some(bin) = unwrapped.downcast_ref::<BinaryExpr>() else {
        return Ok(None);
    };
    if *bin.op() != ExprOperator::Minus {
        return Ok(None);
    }
    let left = unwrap_decimal128_noop_cast(bin.left(), &schema);
    let right = unwrap_decimal128_noop_cast(bin.right(), &schema);
    let (Ok(DataType::Decimal128(_, sl)), Ok(DataType::Decimal128(_, sr))) =
        (left.data_type(&schema), right.data_type(&schema))
    else {
        return Ok(None);
    };
    if sl != sr || sl != out_s {
        return Ok(None);
    }
    let (
        Some(Decimal128Input::MulColSubFromLit {
            a: la,
            b: lb,
            lit: l_lit,
        }),
        Some(Decimal128Input::MulColCol { a: ra, b: rb }),
    ) = (
        try_extract_decimal128_input(left, &schema),
        try_extract_decimal128_input(right, &schema),
    )
    else {
        return Ok(None);
    };
    let n = batch.num_rows();
    let arr_la = batch
        .column(la)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("Expected Decimal128 at {la}")
        })?;
    let arr_lb = batch
        .column(lb)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("Expected Decimal128 at {lb}")
        })?;
    let arr_ra = batch
        .column(ra)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("Expected Decimal128 at {ra}")
        })?;
    let arr_rb = batch
        .column(rb)
        .as_any()
        .downcast_ref::<Decimal128Array>()
        .ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("Expected Decimal128 at {rb}")
        })?;
    let (vla, vlb, vra, vrb) = (
        arr_la.values(),
        arr_lb.values(),
        arr_ra.values(),
        arr_rb.values(),
    );
    let mut out = Vec::with_capacity(n);
    let nulls = if arr_la.null_count() == 0
        && arr_lb.null_count() == 0
        && arr_ra.null_count() == 0
        && arr_rb.null_count() == 0
    {
        for i in 0..n {
            let rhs_l = checked_sub_i128(l_lit, vlb[i])?;
            let prod_l = checked_mul_i128_fast(vla[i], rhs_l)?;
            let prod_r = checked_mul_i128_fast(vra[i], vrb[i])?;
            out.push(checked_sub_i128(prod_l, prod_r)?);
        }
        None
    } else {
        let (nla, nlb, nra, nrb) = (
            arr_la.nulls(),
            arr_lb.nulls(),
            arr_ra.nulls(),
            arr_rb.nulls(),
        );
        let mut nb = NullBufferBuilder::new(n);
        for i in 0..n {
            let valid = nla.is_none_or(|m| m.is_valid(i))
                && nlb.is_none_or(|m| m.is_valid(i))
                && nra.is_none_or(|m| m.is_valid(i))
                && nrb.is_none_or(|m| m.is_valid(i));
            if valid {
                let rhs_l = checked_sub_i128(l_lit, vlb[i])?;
                let prod_l = checked_mul_i128_fast(vla[i], rhs_l)?;
                let prod_r = checked_mul_i128_fast(vra[i], vrb[i])?;
                out.push(checked_sub_i128(prod_l, prod_r)?);
                nb.append_non_null();
            } else {
                out.push(0);
                nb.append_null();
            }
        }
        nb.finish()
    };
    Ok(Some(Arc::new(
        Decimal128Array::new(out.into(), nulls).with_precision_and_scale(out_p, out_s)?,
    )))
}

#[derive(Clone, Debug)]
enum SharedAvgKind {
    Float64,
    Decimal128(Decimal128Averager),
}

#[derive(Clone, Debug)]
enum OutputAggPlan {
    Direct {
        phys_idx: usize,
    },
    AvgFromSumCount {
        sum_phys_idx: usize,
        count_phys_idx: usize,
        kind: SharedAvgKind,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SumIntInputKind {
    Int64,
    Int32,
}

#[derive(Clone, Debug)]
enum PhysAggKind {
    CountStar,
    CountCol {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
        count_star_idx: Option<usize>,
    },
    SumDecimal128 {
        data_type: DataType,
        fast_input: Option<Decimal128Input>,
        rebound_fast_input: Option<Decimal128Input>,
    },
    SumInt64 {
        direct_col: Option<(usize, SumIntInputKind)>,
        rebound_direct_col: Option<(usize, SumIntInputKind)>,
    },
    SumFloat64 {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
    },
    Generic {
        aggr: Arc<AggregateFunctionExpr>,
        arg_types: Vec<DataType>,
    },
}

#[derive(Clone, Debug)]
struct PhysAggSpec {
    kind: PhysAggKind,
    args: Vec<Arc<dyn PhysicalExpr>>,
    rebound_args: Vec<Arc<dyn PhysicalExpr>>,
    state_types: Vec<DataType>,
}

impl PhysAggSpec {
    /// Returns `true` if raw input rows can be converted directly into
    /// `partial_schema`-compatible state columns without running the worker-local
    /// pre-aggregation hash table.
    fn supports_raw_partial_batch(&self) -> bool {
        match &self.kind {
            PhysAggKind::CountStar
            | PhysAggKind::CountCol { .. }
            | PhysAggKind::SumDecimal128 { .. }
            | PhysAggKind::SumInt64 { .. }
            | PhysAggKind::SumFloat64 { .. } => true,
            PhysAggKind::Generic { aggr, .. } => {
                if !aggr.groups_accumulator_supported()
                    || aggr.is_distinct()
                    || aggr.ignore_nulls()
                    || !aggr.order_bys().is_empty()
                {
                    return false;
                }
                let inner = aggr
                    .fun()
                    .inner_aggregate_udf()
                    .map_or(aggr.fun().inner(), |u| u.inner());
                inner.is::<Min>()
                    || inner.is::<Max>()
                    || inner.is::<Avg>()
                    || inner.is::<Sum>()
                    || inner.is::<Count>()
            }
        }
    }
}

#[derive(Clone, Debug)]
struct AggregatePlan {
    phys_aggrs: Vec<PhysAggSpec>,
    output_plan: Vec<OutputAggPlan>,
    count_star_idx: Option<usize>,
}

impl AggregatePlan {
    fn empty() -> Self {
        Self {
            phys_aggrs: Vec::new(),
            output_plan: Vec::new(),
            count_star_idx: None,
        }
    }
}

/// Return the wrapped built-in [`AggregateUDFImpl`] when `aggr` is a thin
/// wrapper whose results are provably identical to the inner function for
/// every emitted row under this plan (either nullable output matching standard
/// SQL empty semantics, or grouped with all non-nullable input arguments so
/// every emitted group has at least one non-null value).
fn fast_path_inner<'a>(
    aggr: &'a AggregateFunctionExpr,
    is_grouped: bool,
    input_schema: &SchemaRef,
) -> Result<&'a Arc<dyn datafusion_expr::AggregateUDFImpl>> {
    if let Some(wrapped) = aggr.fun().inner_aggregate_udf() {
        let same_empty_semantics = aggr.field().is_nullable()
            || (is_grouped
                && !aggr.expressions().is_empty()
                && aggr
                    .expressions()
                    .iter()
                    .all(|e| !e.nullable(input_schema).unwrap_or(true)));
        if same_empty_semantics {
            return Ok(wrapped.inner());
        }
    }
    Ok(aggr.fun().inner())
}

fn is_count_star_aggr(
    aggr: &AggregateFunctionExpr,
    input_schema: &SchemaRef,
) -> Result<bool> {
    if !aggr.fun().inner().is::<Count>()
        || aggr.is_distinct()
        || aggr.ignore_nulls()
        || !aggr.order_bys().is_empty()
    {
        return Ok(false);
    }
    let exprs = aggr.expressions();
    let [arg] = exprs.as_slice() else {
        return Ok(false);
    };
    if arg
        .downcast_ref::<Literal>()
        .is_some_and(|l| !l.value().is_null())
    {
        return Ok(true);
    }
    Ok(!arg.nullable(input_schema)?)
}

fn same_aggr_expr(a: &AggregateFunctionExpr, b: &AggregateFunctionExpr) -> bool {
    a.fun() == b.fun()
        && a.is_distinct() == b.is_distinct()
        && a.ignore_nulls() == b.ignore_nulls()
        && a.is_reversed() == b.is_reversed()
        && a.order_bys() == b.order_bys()
        && a.field().data_type() == b.field().data_type()
        && a.expressions().len() == b.expressions().len()
        && a.expressions()
            .iter()
            .zip(b.expressions().iter())
            .all(|(x, y)| x.eq(y))
}

fn unwrap_widening_int_cast(
    expr: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Option<(Arc<dyn PhysicalExpr>, DataType)> {
    let cast = expr.downcast_ref::<CastExpr>()?;
    let inner_dt = cast.expr().data_type(input_schema).ok()?;
    let target_dt = cast.cast_type();
    match (&inner_dt, target_dt) {
        (
            DataType::Int8 | DataType::Int16 | DataType::Int32,
            DataType::Int64 | DataType::Float64,
        )
        | (DataType::Int64, DataType::Float64) => {
            Some((Arc::clone(cast.expr()), inner_dt))
        }
        _ => None,
    }
}

fn extract_sum_int_direct_col(
    arg: &Arc<dyn PhysicalExpr>,
    input_schema: &SchemaRef,
) -> Option<(usize, SumIntInputKind)> {
    if let Some(col) = arg.downcast_ref::<Column>()
        && input_schema.field(col.index()).data_type() == &DataType::Int64
    {
        return Some((col.index(), SumIntInputKind::Int64));
    }
    if let Some(cast) = arg.downcast_ref::<CastExpr>()
        && cast.cast_type() == &DataType::Int64
        && let Some(col) = cast.expr().downcast_ref::<Column>()
        && input_schema.field(col.index()).data_type() == &DataType::Int32
    {
        return Some((col.index(), SumIntInputKind::Int32));
    }
    None
}

enum AvgShareCandidate {
    Decimal128 {
        arg: Arc<dyn PhysicalExpr>,
        sum_dt: DataType,
        averager: Decimal128Averager,
    },
    Float64 {
        arg: Arc<dyn PhysicalExpr>,
        count_expr: Arc<dyn PhysicalExpr>,
    },
}

fn classify_shareable_avg(
    aggr: &AggregateFunctionExpr,
    is_grouped: bool,
    input_schema: &SchemaRef,
) -> Result<Option<AvgShareCandidate>> {
    if !fast_path_inner(aggr, is_grouped, input_schema)?.is::<Avg>()
        || aggr.is_distinct()
        || aggr.ignore_nulls()
        || !aggr.order_bys().is_empty()
    {
        return Ok(None);
    }
    let exprs = aggr.expressions();
    let [arg] = exprs.as_slice() else {
        return Ok(None);
    };
    let arg_dt = arg.data_type(input_schema)?;
    let out_field = aggr.field();
    let out_dt = out_field.data_type();
    match (&arg_dt, out_dt) {
        // `Avg` keeps its intermediate sum in `Decimal128(38, s)` iff `p + 13 <= 38`
        // (i.e. `p <= 25`); higher precisions widen to `Decimal256(76, s)`.
        (DataType::Decimal128(p, s), DataType::Decimal128(out_p, out_s)) if *p <= 25 => {
            if let Ok(averager) = Decimal128Averager::try_new(*s, *out_p, *out_s) {
                return Ok(Some(AvgShareCandidate::Decimal128 {
                    arg: Arc::clone(arg),
                    sum_dt: DataType::Decimal128(DECIMAL128_MAX_PRECISION, *s),
                    averager,
                }));
            }
        }
        (DataType::Float64, DataType::Float64) => {
            // Integer inputs coerced via `CAST(x AS Float64)` must still accumulate
            // their sum in `f64` to preserve exact parity with stock `Avg` above 2^53,
            // but their null mask is identical to `x`, so `COUNT(x)` can be shared.
            let count_expr = unwrap_widening_int_cast(arg, input_schema)
                .map(|(inner, _)| inner)
                .unwrap_or_else(|| Arc::clone(arg));
            return Ok(Some(AvgShareCandidate::Float64 {
                arg: Arc::clone(arg),
                count_expr,
            }));
        }
        _ => {}
    }
    Ok(None)
}

fn build_aggregate_plan(
    aggr_exprs: &[Arc<AggregateFunctionExpr>],
    is_grouped: bool,
    input_schema: &SchemaRef,
) -> Result<AggregatePlan> {
    if aggr_exprs.is_empty() {
        return Ok(AggregatePlan::empty());
    }

    let mut phys_aggrs: Vec<PhysAggSpec> = Vec::with_capacity(aggr_exprs.len());
    let mut output_plan: Vec<Option<OutputAggPlan>> = vec![None; aggr_exprs.len()];

    // Pre-scan for `COUNT(*)` and shareable `AVG` candidates so pass ordering is
    // independent of column order in the SELECT list (`AVG` before or after `SUM`).
    let mut has_explicit_count_star = false;
    let mut avg_candidates: Vec<Option<AvgShareCandidate>> =
        Vec::with_capacity(aggr_exprs.len());
    let mut decomposable_avg_count = 0usize;
    for aggr in aggr_exprs {
        if is_count_star_aggr(aggr, input_schema)? {
            has_explicit_count_star = true;
        }
        let cand = classify_shareable_avg(aggr, is_grouped, input_schema)?;
        if matches!(
            cand,
            Some(
                AvgShareCandidate::Decimal128 { .. } | AvgShareCandidate::Float64 { .. }
            )
        ) {
            decomposable_avg_count += 1;
        }
        avg_candidates.push(cand);
    }

    let mut count_star_idx: Option<usize> = None;
    let ensure_count_star = |phys_aggrs: &mut Vec<PhysAggSpec>,
                             count_star_idx: &mut Option<usize>|
     -> usize {
        if let Some(idx) = *count_star_idx {
            return idx;
        }
        let idx = phys_aggrs.len();
        phys_aggrs.push(PhysAggSpec {
            kind: PhysAggKind::CountStar,
            args: Vec::new(),
            rebound_args: Vec::new(),
            state_types: vec![DataType::Int64],
        });
        *count_star_idx = Some(idx);
        idx
    };

    let ensure_count_for_expr = |expr: &Arc<dyn PhysicalExpr>,
                                 phys_aggrs: &mut Vec<PhysAggSpec>,
                                 count_star_idx: &mut Option<usize>|
     -> Result<usize> {
        if !expr.nullable(input_schema)? {
            return Ok(ensure_count_star(phys_aggrs, count_star_idx));
        }
        if let Some(idx) = phys_aggrs.iter().position(|p| {
            matches!(p.kind, PhysAggKind::CountCol { .. })
                && p.args.len() == 1
                && p.args[0].eq(expr)
        }) {
            return Ok(idx);
        }
        let direct_col = expr.downcast_ref::<Column>().map(|c| c.index());
        let idx = phys_aggrs.len();
        phys_aggrs.push(PhysAggSpec {
            kind: PhysAggKind::CountCol {
                direct_col,
                rebound_direct_col: None,
                count_star_idx: None,
            },
            args: vec![Arc::clone(expr)],
            rebound_args: Vec::new(),
            state_types: vec![DataType::Int64],
        });
        Ok(idx)
    };

    // Pass 1: lower all non-shareable-AVG aggregates with exact CSE and direct fast kinds.
    for (out_idx, aggr) in aggr_exprs.iter().enumerate() {
        if avg_candidates[out_idx].is_some() {
            continue;
        }
        if is_count_star_aggr(aggr, input_schema)? {
            let idx = ensure_count_star(&mut phys_aggrs, &mut count_star_idx);
            output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
            continue;
        }
        let inner = fast_path_inner(aggr, is_grouped, input_schema)?;
        let simple =
            !aggr.is_distinct() && !aggr.ignore_nulls() && aggr.order_bys().is_empty();
        if simple && inner.is::<Count>() && aggr.expressions().len() == 1 {
            let arg = &aggr.expressions()[0];
            let idx = ensure_count_for_expr(arg, &mut phys_aggrs, &mut count_star_idx)?;
            output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
            continue;
        }
        if simple && inner.is::<Sum>() && aggr.expressions().len() == 1 {
            let arg = &aggr.expressions()[0];
            let out_field = aggr.field();
            let out_dt = out_field.data_type();
            let existing = phys_aggrs.iter().position(|p| match (&p.kind, out_dt) {
                (PhysAggKind::SumDecimal128 { data_type, .. }, dt)
                    if data_type == dt && p.args.len() == 1 && p.args[0].eq(arg) =>
                {
                    true
                }
                (PhysAggKind::SumInt64 { .. }, DataType::Int64)
                | (PhysAggKind::SumFloat64 { .. }, DataType::Float64)
                    if p.args.len() == 1 && p.args[0].eq(arg) =>
                {
                    true
                }
                _ => false,
            });
            if let Some(idx) = existing {
                output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
                continue;
            }
            match out_dt {
                DataType::Decimal128(_, _) => {
                    let fast_input = try_extract_decimal128_input(arg, input_schema);
                    let idx = phys_aggrs.len();
                    phys_aggrs.push(PhysAggSpec {
                        kind: PhysAggKind::SumDecimal128 {
                            data_type: out_dt.clone(),
                            fast_input,
                            rebound_fast_input: None,
                        },
                        args: vec![Arc::clone(arg)],
                        rebound_args: Vec::new(),
                        state_types: vec![out_dt.clone()],
                    });
                    output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
                    continue;
                }
                DataType::Int64 => {
                    let direct_col = extract_sum_int_direct_col(arg, input_schema);
                    let idx = phys_aggrs.len();
                    phys_aggrs.push(PhysAggSpec {
                        kind: PhysAggKind::SumInt64 {
                            direct_col,
                            rebound_direct_col: None,
                        },
                        args: vec![Arc::clone(arg)],
                        rebound_args: Vec::new(),
                        state_types: vec![DataType::Int64],
                    });
                    output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
                    continue;
                }
                DataType::Float64 => {
                    let direct_col = arg
                        .downcast_ref::<Column>()
                        .filter(|c| {
                            input_schema.field(c.index()).data_type()
                                == &DataType::Float64
                        })
                        .map(|c| c.index());
                    let idx = phys_aggrs.len();
                    phys_aggrs.push(PhysAggSpec {
                        kind: PhysAggKind::SumFloat64 {
                            direct_col,
                            rebound_direct_col: None,
                        },
                        args: vec![Arc::clone(arg)],
                        rebound_args: Vec::new(),
                        state_types: vec![DataType::Float64],
                    });
                    output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
                    continue;
                }
                _ => {}
            }
        }

        // Generic exact CSE across all other aggregate functions (MIN, MAX,
        // COUNT(DISTINCT), multi-arg COUNT, Decimal256 SUM/AVG, UInt64, etc.).
        if let Some(idx) = phys_aggrs.iter().position(|p| match &p.kind {
            PhysAggKind::Generic { aggr: existing, .. } => same_aggr_expr(existing, aggr),
            _ => false,
        }) {
            output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
        } else {
            let state_types = aggr
                .state_fields()?
                .into_iter()
                .map(|f| f.data_type().clone())
                .collect();
            let args = aggr.expressions();
            let arg_types = args
                .iter()
                .map(|e| e.data_type(input_schema))
                .collect::<Result<Vec<_>>>()?;
            let idx = phys_aggrs.len();
            phys_aggrs.push(PhysAggSpec {
                kind: PhysAggKind::Generic {
                    aggr: Arc::clone(aggr),
                    arg_types,
                },
                args,
                rebound_args: Vec::new(),
                state_types,
            });
            output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
        }
    }

    // Pass 2: lower shareable `AVG` aggregates, reusing existing `SUM`/`COUNT`
    // accumulators or decomposing into shared `SUM` + `COUNT` when beneficial.
    for (out_idx, aggr) in aggr_exprs.iter().enumerate() {
        let Some(cand) = &avg_candidates[out_idx] else {
            continue;
        };
        // Exact duplicate of an already-resolved `AVG`: reuse its OutputAggPlan.
        if let Some(prev_idx) = (0..out_idx)
            .find(|&i| output_plan[i].is_some() && same_aggr_expr(&aggr_exprs[i], aggr))
        {
            output_plan[out_idx] = output_plan[prev_idx].clone();
            continue;
        }

        let resolved: Option<OutputAggPlan> = match cand {
            AvgShareCandidate::Decimal128 {
                arg,
                sum_dt,
                averager,
            } => {
                let existing_sum = phys_aggrs.iter().position(|p| {
                    matches!(p.kind, PhysAggKind::SumDecimal128 { .. })
                        && p.args.len() == 1
                        && p.args[0].eq(arg)
                });
                let sum_phys_idx = if let Some(idx) = existing_sum {
                    Some(idx)
                } else if has_explicit_count_star || decomposable_avg_count >= 2 {
                    let fast_input = try_extract_decimal128_input(arg, input_schema);
                    let idx = phys_aggrs.len();
                    phys_aggrs.push(PhysAggSpec {
                        kind: PhysAggKind::SumDecimal128 {
                            data_type: sum_dt.clone(),
                            fast_input,
                            rebound_fast_input: None,
                        },
                        args: vec![Arc::clone(arg)],
                        rebound_args: Vec::new(),
                        state_types: vec![sum_dt.clone()],
                    });
                    Some(idx)
                } else {
                    None
                };
                if let Some(sum_phys_idx) = sum_phys_idx {
                    let count_phys_idx =
                        ensure_count_for_expr(arg, &mut phys_aggrs, &mut count_star_idx)?;
                    Some(OutputAggPlan::AvgFromSumCount {
                        sum_phys_idx,
                        count_phys_idx,
                        kind: SharedAvgKind::Decimal128(*averager),
                    })
                } else {
                    None
                }
            }
            AvgShareCandidate::Float64 { arg, count_expr } => {
                let existing_sum = phys_aggrs.iter().position(|p| {
                    matches!(p.kind, PhysAggKind::SumFloat64 { .. })
                        && p.args.len() == 1
                        && p.args[0].eq(arg)
                });
                let sum_phys_idx = if let Some(idx) = existing_sum {
                    Some(idx)
                } else if has_explicit_count_star || decomposable_avg_count >= 2 {
                    let direct_col = arg
                        .downcast_ref::<Column>()
                        .filter(|c| {
                            input_schema.field(c.index()).data_type()
                                == &DataType::Float64
                        })
                        .map(|c| c.index());
                    let idx = phys_aggrs.len();
                    phys_aggrs.push(PhysAggSpec {
                        kind: PhysAggKind::SumFloat64 {
                            direct_col,
                            rebound_direct_col: None,
                        },
                        args: vec![Arc::clone(arg)],
                        rebound_args: Vec::new(),
                        state_types: vec![DataType::Float64],
                    });
                    Some(idx)
                } else {
                    None
                };
                if let Some(sum_phys_idx) = sum_phys_idx {
                    let count_phys_idx = ensure_count_for_expr(
                        count_expr,
                        &mut phys_aggrs,
                        &mut count_star_idx,
                    )?;
                    Some(OutputAggPlan::AvgFromSumCount {
                        sum_phys_idx,
                        count_phys_idx,
                        kind: SharedAvgKind::Float64,
                    })
                } else {
                    None
                }
            }
        };

        if let Some(plan) = resolved {
            output_plan[out_idx] = Some(plan);
        } else {
            let state_types = aggr
                .state_fields()?
                .into_iter()
                .map(|f| f.data_type().clone())
                .collect();
            let args = aggr.expressions();
            let arg_types = args
                .iter()
                .map(|e| e.data_type(input_schema))
                .collect::<Result<Vec<_>>>()?;
            let idx = phys_aggrs.len();
            phys_aggrs.push(PhysAggSpec {
                kind: PhysAggKind::Generic {
                    aggr: Arc::clone(aggr),
                    arg_types,
                },
                args,
                rebound_args: Vec::new(),
                state_types,
            });
            output_plan[out_idx] = Some(OutputAggPlan::Direct { phys_idx: idx });
        }
    }

    // Link every `CountCol` to `CountStar` when present so non-null batches do zero work.
    for phys in &mut phys_aggrs {
        if let PhysAggKind::CountCol {
            count_star_idx: slot,
            ..
        } = &mut phys.kind
        {
            *slot = count_star_idx;
        }
    }

    let output_plan = output_plan
        .into_iter()
        .map(|o| {
            o.ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "Unresolved output aggregate plan entry"
                )
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(AggregatePlan {
        phys_aggrs,
        output_plan,
        count_star_idx,
    })
}

fn evaluate_output_plan(
    output_plan: &[OutputAggPlan],
    phys_arrays: &[ArrayRef],
) -> Result<Vec<ArrayRef>> {
    let mut out = Vec::with_capacity(output_plan.len());
    for entry in output_plan {
        match entry {
            OutputAggPlan::Direct { phys_idx } => {
                out.push(Arc::clone(&phys_arrays[*phys_idx]));
            }
            OutputAggPlan::AvgFromSumCount {
                sum_phys_idx,
                count_phys_idx,
                kind,
            } => {
                let counts = phys_arrays[*count_phys_idx]
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 count array for shared AVG"
                        )
                    })?;
                let len = counts.len();
                let count_vals = counts.values();
                match kind {
                    SharedAvgKind::Float64 => {
                        let sums = phys_arrays[*sum_phys_idx]
                            .as_any()
                            .downcast_ref::<Float64Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Float64 sum array for shared AVG"
                                )
                            })?;
                        let sum_vals = sums.values();
                        let mut vals = Vec::with_capacity(len);
                        let mut nulls = NullBufferBuilder::new(len);
                        for i in 0..len {
                            let c = count_vals[i];
                            if c > 0 && sums.is_valid(i) {
                                vals.push(sum_vals[i] / (c as f64));
                                nulls.append_non_null();
                            } else {
                                vals.push(0.0);
                                nulls.append_null();
                            }
                        }
                        out.push(Arc::new(Float64Array::new(
                            vals.into(),
                            nulls.finish(),
                        )));
                    }
                    SharedAvgKind::Decimal128(averager) => {
                        let sums = phys_arrays[*sum_phys_idx]
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 sum array for shared AVG"
                                )
                            })?;
                        let sum_vals = sums.values();
                        let mut vals = Vec::with_capacity(len);
                        let mut nulls = NullBufferBuilder::new(len);
                        for i in 0..len {
                            let c = count_vals[i];
                            if c > 0 && sums.is_valid(i) {
                                vals.push(averager.avg(sum_vals[i], c)?);
                                nulls.append_non_null();
                            } else {
                                vals.push(0);
                                nulls.append_null();
                            }
                        }
                        out.push(Arc::new(
                            Decimal128Array::new(vals.into(), nulls.finish())
                                .with_precision_and_scale(
                                    averager.target_precision,
                                    averager.target_scale,
                                )?,
                        ));
                    }
                }
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum DirectAggSpec {
    CountStar,
    CountCol {
        col: usize,
        count_star_idx: Option<usize>,
    },
    SumInt64(usize),
    SumInt32(usize),
    SumFloat64(usize),
    SumDecimal128 {
        data_type: DataType,
        input: Decimal128Input,
    },
    AvgFloat64(usize),
    MinInt64(usize),
    MinInt32(usize),
    MaxInt64(usize),
    MaxInt32(usize),
}

#[derive(Clone, Debug)]
struct DirectGroupedSpec {
    key_index: usize,
    key_type: IntKeyType,
    aggs: Vec<DirectAggSpec>,
    output_plan: Vec<OutputAggPlan>,
    count_star_idx: Option<usize>,
}

fn try_build_direct_grouped_spec(
    group_exprs: &[Arc<dyn PhysicalExpr>],
    plan: &AggregatePlan,
    input_schema: &SchemaRef,
) -> Option<DirectGroupedSpec> {
    let [group_expr] = group_exprs else {
        return None;
    };
    let key_col = group_expr.downcast_ref::<Column>()?;
    let key_index = key_col.index();
    let key_type = IntKeyType::from_data_type(input_schema.field(key_index).data_type())?;

    let mut aggs = Vec::with_capacity(plan.phys_aggrs.len());
    for phys in &plan.phys_aggrs {
        let spec = match &phys.kind {
            PhysAggKind::CountStar => DirectAggSpec::CountStar,
            PhysAggKind::CountCol {
                direct_col: Some(col),
                count_star_idx,
                ..
            } => DirectAggSpec::CountCol {
                col: *col,
                count_star_idx: *count_star_idx,
            },
            PhysAggKind::SumInt64 {
                direct_col: Some((col, SumIntInputKind::Int64)),
                ..
            } => DirectAggSpec::SumInt64(*col),
            PhysAggKind::SumInt64 {
                direct_col: Some((col, SumIntInputKind::Int32)),
                ..
            } => DirectAggSpec::SumInt32(*col),
            PhysAggKind::SumFloat64 {
                direct_col: Some(col),
                ..
            } => DirectAggSpec::SumFloat64(*col),
            PhysAggKind::SumDecimal128 {
                data_type,
                fast_input: Some(input),
                ..
            } => DirectAggSpec::SumDecimal128 {
                data_type: data_type.clone(),
                input: *input,
            },
            PhysAggKind::Generic { aggr, .. } => {
                if aggr.is_distinct() {
                    return None;
                }
                let inner = fast_path_inner(aggr, true, input_schema).ok()?;
                let exprs = aggr.expressions();
                let [arg] = exprs.as_slice() else {
                    return None;
                };
                let idx = arg.downcast_ref::<Column>()?.index();
                let out_field = aggr.field();
                let out_dt = out_field.data_type();
                if inner.is::<Avg>() {
                    match (input_schema.field(idx).data_type(), out_dt) {
                        (DataType::Float64, DataType::Float64) => {
                            DirectAggSpec::AvgFloat64(idx)
                        }
                        _ => return None,
                    }
                } else if inner.is::<Min>() {
                    match (input_schema.field(idx).data_type(), out_dt) {
                        (DataType::Int64, DataType::Int64) => {
                            DirectAggSpec::MinInt64(idx)
                        }
                        (DataType::Int32, DataType::Int32) => {
                            DirectAggSpec::MinInt32(idx)
                        }
                        _ => return None,
                    }
                } else if inner.is::<Max>() {
                    match (input_schema.field(idx).data_type(), out_dt) {
                        (DataType::Int64, DataType::Int64) => {
                            DirectAggSpec::MaxInt64(idx)
                        }
                        (DataType::Int32, DataType::Int32) => {
                            DirectAggSpec::MaxInt32(idx)
                        }
                        _ => return None,
                    }
                } else {
                    return None;
                }
            }
            _ => return None,
        };
        aggs.push(spec);
    }

    Some(DirectGroupedSpec {
        key_index,
        key_type,
        aggs,
        output_plan: plan.output_plan.clone(),
        count_star_idx: plan.count_star_idx,
    })
}

fn direct_grouped_partial_schema(spec: &DirectGroupedSpec) -> SchemaRef {
    let mut fields = Vec::with_capacity(1 + spec.aggs.len() * 2);
    fields.push(Field::new("k", spec.key_type.data_type(), true));
    for (idx, agg) in spec.aggs.iter().enumerate() {
        match agg {
            DirectAggSpec::CountStar | DirectAggSpec::CountCol { .. } => {
                fields.push(Field::new(format!("c_{idx}"), DataType::Int64, false));
            }
            DirectAggSpec::SumInt64(_) | DirectAggSpec::SumInt32(_) => {
                fields.push(Field::new(format!("s_{idx}"), DataType::Int64, true));
            }
            DirectAggSpec::SumFloat64(_) => {
                fields.push(Field::new(format!("s_{idx}"), DataType::Float64, true));
            }
            DirectAggSpec::SumDecimal128 { data_type, .. } => {
                fields.push(Field::new(format!("s_{idx}"), data_type.clone(), true));
            }
            DirectAggSpec::AvgFloat64(_) => {
                fields.push(Field::new(format!("s_{idx}"), DataType::Float64, false));
                fields.push(Field::new(format!("n_{idx}"), DataType::UInt64, false));
            }
            DirectAggSpec::MinInt64(_) | DirectAggSpec::MaxInt64(_) => {
                fields.push(Field::new(format!("m_{idx}"), DataType::Int64, true));
            }
            DirectAggSpec::MinInt32(_) | DirectAggSpec::MaxInt32(_) => {
                fields.push(Field::new(format!("m_{idx}"), DataType::Int32, true));
            }
        }
    }
    Arc::new(Schema::new(fields))
}

#[derive(Debug)]
pub(super) struct AggregateSink {
    schema: SchemaRef,
    group_schema: Option<SchemaRef>,
    grouping_sets: Option<Arc<GroupingSetSpec>>,
    partial_schema: Option<SchemaRef>,
    state_col_counts: Vec<usize>,
    has_float_keys: bool,
    group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    group_names: Vec<String>,
    aggr_exprs: Vec<Arc<AggregateFunctionExpr>>,
    plan: Box<AggregatePlan>,
    needed_columns: Vec<usize>,
    rebound_group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    direct_grouped: Option<Box<DirectGroupedSpec>>,
    #[cfg(test)]
    pub(super) finalize_gate: Option<super::tests::FinalizeGate>,
}

impl AggregateSink {
    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) fn try_new(
        aggregate: &Aggregate,
        input_schema: &SchemaRef,
        session: &dyn Session,
    ) -> Result<std::result::Result<Self, String>> {
        Self::try_new_with_context(
            aggregate,
            input_schema,
            session,
            &PhysicalPlanningContext::default(),
        )
    }

    pub(super) fn try_new_with_context(
        aggregate: &Aggregate,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
    ) -> Result<std::result::Result<Self, String>> {
        let logical_input_schema = aggregate.input.schema();
        let props = session.execution_props();

        let (group_schema, grouping_sets, group_exprs, group_names, mut output_fields) =
            if aggregate.group_expr.is_empty() {
                (None, None, Vec::new(), Vec::new(), Vec::new())
            } else if let [Expr::GroupingSet(gs)] = aggregate.group_expr.as_slice() {
                let (distinct_exprs, spec) =
                    match GroupingSetSpec::try_from_grouping_set(gs) {
                        Ok(v) => v,
                        Err(reason) => return Ok(Err(reason)),
                    };
                let mut pairs = Vec::with_capacity(distinct_exprs.len());
                let mut exprs = Vec::with_capacity(distinct_exprs.len());
                let mut names = Vec::with_capacity(distinct_exprs.len());
                for expr in distinct_exprs {
                    let phys = create_physical_expr(
                        expr,
                        logical_input_schema,
                        props,
                        planning_ctx,
                    )?;
                    let name = physical_name(expr)?;
                    exprs.push(Arc::clone(&phys));
                    names.push(name.clone());
                    pairs.push((phys, name));
                }
                let group_by =
                    PhysicalGroupBy::new(pairs, Vec::new(), spec.groups.clone(), true);
                let g_schema = group_by.group_schema(input_schema)?;
                if let Err(err) =
                    new_group_values(Arc::clone(&g_schema), &GroupClustering::None)
                {
                    return Ok(Err(format!("unsupported GROUP BY key type: {err}")));
                }
                let fields = g_schema.fields().iter().cloned().collect::<Vec<_>>();
                (Some(g_schema), Some(Arc::new(spec)), exprs, names, fields)
            } else {
                let mut pairs = Vec::with_capacity(aggregate.group_expr.len());
                let mut exprs = Vec::with_capacity(aggregate.group_expr.len());
                let mut names = Vec::with_capacity(aggregate.group_expr.len());
                for expr in &aggregate.group_expr {
                    let phys = create_physical_expr(
                        expr,
                        logical_input_schema,
                        props,
                        planning_ctx,
                    )?;
                    let name = physical_name(expr)?;
                    exprs.push(Arc::clone(&phys));
                    names.push(name.clone());
                    pairs.push((phys, name));
                }
                let group_by = PhysicalGroupBy::new_single(pairs);
                let g_schema = group_by.group_schema(input_schema)?;
                if let Err(err) =
                    new_group_values(Arc::clone(&g_schema), &GroupClustering::None)
                {
                    return Ok(Err(format!("unsupported GROUP BY key type: {err}")));
                }
                let fields = g_schema.fields().iter().cloned().collect::<Vec<_>>();
                (Some(g_schema), None, exprs, names, fields)
            };

        let mut aggr_exprs = Vec::with_capacity(aggregate.aggr_expr.len());
        for expr in &aggregate.aggr_expr {
            let lowered = LoweredAggregateBuilder::new(
                expr,
                logical_input_schema,
                input_schema,
                props,
                planning_ctx,
            )
            .build()?;
            let distinct_ok = lowered.aggregate.is_distinct()
                && lowered.aggregate.fun().inner().is::<Count>()
                && lowered.aggregate.expressions().len() == 1;
            if lowered.filter.is_some()
                || !lowered.order_bys.is_empty()
                || (lowered.aggregate.is_distinct() && !distinct_ok)
                || lowered.aggregate.ignore_nulls()
            {
                return Ok(Err(format!(
                    "unsupported aggregate modifier on {}",
                    lowered.aggregate.name()
                )));
            }
            let aggr = lowered.aggregate;
            // Validate accumulator construction eagerly at planning time.
            let check = if group_schema.is_some() {
                create_groups_accumulator(&aggr, true).map(|_| ())
            } else {
                aggr.create_accumulator().map(|_| ())
            };
            if let Err(err) = check {
                return Ok(Err(format!(
                    "unsupported aggregate '{}': {err}",
                    aggr.name()
                )));
            }
            output_fields.push(aggr.field());
            aggr_exprs.push(aggr);
        }

        let schema = Arc::new(Schema::new_with_metadata(
            output_fields,
            input_schema.metadata().clone(),
        ));

        let mut plan =
            build_aggregate_plan(&aggr_exprs, !group_exprs.is_empty(), input_schema)?;
        let mut all_exprs: Vec<Arc<dyn PhysicalExpr>> = group_exprs.clone();
        for phys in &plan.phys_aggrs {
            all_exprs.extend(phys.args.iter().cloned());
        }
        let needed_columns = collect_expr_column_indices(&all_exprs);
        let rebound_group_exprs = group_exprs
            .iter()
            .map(|e| remap_expr_columns(Arc::clone(e), &needed_columns))
            .collect::<Result<Vec<_>>>()?;
        for phys in &mut plan.phys_aggrs {
            phys.rebound_args = phys
                .args
                .iter()
                .map(|e| remap_expr_columns(Arc::clone(e), &needed_columns))
                .collect::<Result<Vec<_>>>()?;
            match &mut phys.kind {
                PhysAggKind::CountCol {
                    direct_col,
                    rebound_direct_col,
                    ..
                } => {
                    *rebound_direct_col =
                        direct_col.and_then(|c| needed_columns.binary_search(&c).ok());
                }
                PhysAggKind::SumDecimal128 {
                    fast_input,
                    rebound_fast_input,
                    ..
                } => {
                    *rebound_fast_input =
                        fast_input.and_then(|fi| fi.remap(&needed_columns));
                }
                PhysAggKind::SumInt64 {
                    direct_col,
                    rebound_direct_col,
                } => {
                    *rebound_direct_col = direct_col.and_then(|(c, kind)| {
                        needed_columns.binary_search(&c).ok().map(|rc| (rc, kind))
                    });
                }
                PhysAggKind::SumFloat64 {
                    direct_col,
                    rebound_direct_col,
                } => {
                    *rebound_direct_col =
                        direct_col.and_then(|c| needed_columns.binary_search(&c).ok());
                }
                PhysAggKind::CountStar | PhysAggKind::Generic { .. } => {}
            }
        }
        let direct_grouped = if grouping_sets.is_some() {
            None
        } else {
            try_build_direct_grouped_spec(&group_exprs, &plan, input_schema).map(Box::new)
        };
        let has_float_keys = group_schema.as_ref().is_some_and(has_float_group_type);
        let (partial_schema, state_col_counts) = if let Some(spec) = &direct_grouped {
            (Some(direct_grouped_partial_schema(spec)), Vec::new())
        } else if let Some(gs) = &group_schema {
            let mut fields: Vec<Arc<Field>> = gs
                .fields()
                .iter()
                .map(|f| Arc::new((**f).clone().with_nullable(true)))
                .collect();
            let mut counts = Vec::with_capacity(plan.phys_aggrs.len());
            for (i, phys) in plan.phys_aggrs.iter().enumerate() {
                counts.push(phys.state_types.len());
                for (j, dt) in phys.state_types.iter().enumerate() {
                    fields.push(Arc::new(Field::new(
                        format!("s_{i}_{j}"),
                        dt.clone(),
                        true,
                    )));
                }
            }
            (Some(Arc::new(Schema::new(fields))), counts)
        } else {
            (None, Vec::new())
        };

        Ok(Ok(Self {
            schema,
            group_schema,
            grouping_sets,
            partial_schema,
            state_col_counts,
            has_float_keys,
            group_exprs,
            group_names,
            aggr_exprs,
            plan: Box::new(plan),
            needed_columns,
            rebound_group_exprs,
            direct_grouped,
            #[cfg(test)]
            finalize_gate: None,
        }))
    }

    pub(super) fn try_new_distinct(
        input_schema: &SchemaRef,
    ) -> Result<std::result::Result<Self, String>> {
        if input_schema.fields().is_empty() {
            return Ok(Err(
                "DISTINCT on zero-column schema is not supported in native morsels"
                    .into(),
            ));
        }
        let mut group_exprs: Vec<Arc<dyn PhysicalExpr>> =
            Vec::with_capacity(input_schema.fields().len());
        let mut group_names = Vec::with_capacity(input_schema.fields().len());
        for (idx, field) in input_schema.fields().iter().enumerate() {
            group_exprs.push(Arc::new(Column::new(field.name(), idx)));
            group_names.push(field.name().clone());
        }
        if let Err(err) =
            new_group_values(Arc::clone(input_schema), &GroupClustering::None)
        {
            return Ok(Err(format!("unsupported DISTINCT key type: {err}")));
        }
        let needed_columns: Vec<usize> = (0..input_schema.fields().len()).collect();
        let rebound_group_exprs = group_exprs.clone();
        let plan = AggregatePlan::empty();
        let direct_grouped =
            try_build_direct_grouped_spec(&group_exprs, &plan, input_schema)
                .map(Box::new);
        let has_float_keys = has_float_group_type(input_schema);
        let partial_schema = if let Some(spec) = &direct_grouped {
            Some(direct_grouped_partial_schema(spec))
        } else {
            let fields: Vec<Arc<Field>> = input_schema
                .fields()
                .iter()
                .map(|f| Arc::new((**f).clone().with_nullable(true)))
                .collect();
            Some(Arc::new(Schema::new(fields)))
        };
        Ok(Ok(Self {
            schema: Arc::clone(input_schema),
            group_schema: Some(Arc::clone(input_schema)),
            grouping_sets: None,
            partial_schema,
            state_col_counts: Vec::new(),
            has_float_keys,
            group_exprs,
            group_names,
            aggr_exprs: Vec::new(),
            plan: Box::new(plan),
            needed_columns,
            rebound_group_exprs,
            direct_grouped,
            #[cfg(test)]
            finalize_gate: None,
        }))
    }

    pub(super) fn is_grouped(&self) -> bool {
        self.group_schema.is_some()
    }

    #[cfg(feature = "parquet")]
    pub(super) fn has_grouping_set(&self) -> bool {
        self.grouping_sets.is_some()
    }

    pub(super) fn num_output_group_cols(&self) -> usize {
        self.group_schema.as_ref().map_or(0, |s| s.fields().len())
    }

    pub(super) fn has_empty_grouping_set(&self) -> bool {
        self.grouping_sets
            .as_ref()
            .is_some_and(|s| !s.empty_group_indices.is_empty())
    }

    pub(super) fn grouping_set_count(&self) -> usize {
        self.grouping_sets.as_ref().map_or(1, |s| s.groups.len())
    }

    #[cfg(test)]
    pub(super) fn physical_accumulator_count(&self) -> usize {
        self.plan.phys_aggrs.len()
    }

    #[cfg(feature = "parquet")]
    pub(super) fn group_exprs(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.group_exprs
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(super) fn partial_schema(&self) -> Option<&SchemaRef> {
        self.partial_schema.as_ref()
    }

    #[cfg_attr(not(test), expect(dead_code))]
    pub(super) fn new_state(
        &self,
        reservation: MemoryReservation,
    ) -> Result<AggregateState> {
        self.new_state_with_spill(reservation, None)
    }

    pub(super) fn new_state_with_spill(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> Result<AggregateState> {
        self.new_state_inner(reservation, spill, None)
    }

    pub(super) fn new_shared_radix(
        &self,
        memory_pool: &Arc<dyn MemoryPool>,
    ) -> Option<SharedAggregateRadix> {
        if let Some(spec) = &self.direct_grouped {
            let partial_schema = Arc::clone(
                self.partial_schema
                    .as_ref()
                    .expect("direct grouped partial schema"),
            );
            let merger = Arc::new(DirectGroupedRadixMerger {
                schema: Arc::clone(&self.schema),
                partial_schema,
                spec: (**spec).clone(),
            });
            return Some(SharedAggregateRadix(
                SharedAggregateRadixInner::DirectGrouped(Arc::new(
                    SharedRadixAggState::new(
                        merger,
                        Arc::clone(memory_pool),
                        "MorselAggregateSharedRadix",
                    ),
                )),
            ));
        }
        let group_schema = self.group_schema.as_ref()?;
        let partial_schema = Arc::clone(
            self.partial_schema
                .as_ref()
                .expect("grouped partial schema"),
        );
        let merger = Arc::new(GroupedRadixMerger {
            schema: Arc::clone(&self.schema),
            group_schema: Arc::clone(group_schema),
            partial_schema,
            plan: (*self.plan).clone(),
            state_col_counts: self.state_col_counts.clone(),
            has_float_keys: self.has_float_keys,
        });
        Some(SharedAggregateRadix(SharedAggregateRadixInner::Grouped(
            Arc::new(SharedRadixAggState::new(
                merger,
                Arc::clone(memory_pool),
                "MorselAggregateSharedRadix",
            )),
        )))
    }

    pub(super) fn new_state_with_shared_radix(
        &self,
        reservation: MemoryReservation,
        shared_radix: Option<SharedAggregateRadix>,
    ) -> Result<AggregateState> {
        self.new_state_inner(reservation, None, shared_radix)
    }

    fn new_state_inner(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
        shared_radix: Option<SharedAggregateRadix>,
    ) -> Result<AggregateState> {
        if let Some(spec) = &self.direct_grouped {
            let partial_schema = Arc::clone(
                self.partial_schema
                    .as_ref()
                    .expect("direct grouped partial schema"),
            );
            let direct_shared = match shared_radix.map(|s| s.0) {
                Some(SharedAggregateRadixInner::DirectGrouped(s)) => Some(s),
                None => None,
                Some(SharedAggregateRadixInner::Grouped(_)) => {
                    return internal_err!(
                        "Morsel DirectGrouped received Grouped shared radix state"
                    );
                }
            };
            return Ok(AggregateState::DirectGrouped(DirectGroupedState::new(
                spec,
                partial_schema,
                reservation,
                spill,
                direct_shared,
            )));
        }

        let aggr_args = self
            .plan
            .phys_aggrs
            .iter()
            .map(|phys| phys.args.iter().cloned().map(ArgEvaluator::new).collect())
            .collect::<Vec<_>>();
        let rebound_aggr_args = self
            .plan
            .phys_aggrs
            .iter()
            .map(|phys| {
                phys.rebound_args
                    .iter()
                    .cloned()
                    .map(ArgEvaluator::new)
                    .collect()
            })
            .collect::<Vec<_>>();

        match &self.group_schema {
            None => {
                let accumulators = self
                    .plan
                    .phys_aggrs
                    .iter()
                    .map(FastUngroupedAccumulator::from_spec)
                    .collect::<Result<Vec<_>>>()?;
                let all_direct_view = accumulators
                    .iter()
                    .all(FastUngroupedAccumulator::supports_direct_view);
                Ok(AggregateState::Ungrouped(UngroupedState {
                    accumulators,
                    aggr_args,
                    needed_columns: self.needed_columns.clone(),
                    rebound_aggr_args,
                    all_direct_view,
                    has_rows: false,
                    reservation,
                }))
            }
            Some(group_schema) => {
                let grouped_shared = match shared_radix.map(|s| s.0) {
                    Some(SharedAggregateRadixInner::Grouped(s)) => Some(s),
                    None => None,
                    Some(SharedAggregateRadixInner::DirectGrouped(_)) => {
                        return internal_err!(
                            "Morsel Grouped received DirectGrouped shared radix state"
                        );
                    }
                };
                let worker_id = grouped_shared.as_ref().map_or(0, |s| s.next_worker_id());
                let group_values = FastGroupValues::new(Arc::clone(group_schema))?;
                let group_exprs = self
                    .group_exprs
                    .iter()
                    .cloned()
                    .map(ArgEvaluator::new)
                    .collect();
                let rebound_group_exprs = self
                    .rebound_group_exprs
                    .iter()
                    .cloned()
                    .map(ArgEvaluator::new)
                    .collect();
                let accumulators = self
                    .plan
                    .phys_aggrs
                    .iter()
                    .map(FastGroupsAccumulator::from_spec)
                    .collect::<Result<Vec<_>>>()?;
                let partial_schema = Arc::clone(
                    self.partial_schema
                        .as_ref()
                        .expect("grouped partial schema"),
                );
                let can_raw_bypass = self.grouping_sets.is_none()
                    && self
                        .plan
                        .phys_aggrs
                        .iter()
                        .all(PhysAggSpec::supports_raw_partial_batch);
                Ok(AggregateState::Grouped(GroupedState {
                    group_values,
                    group_schema: Arc::clone(group_schema),
                    grouping_sets: self.grouping_sets.clone(),
                    group_exprs,
                    rebound_group_exprs,
                    accumulators,
                    count_star_idx: self.plan.count_star_idx,
                    aggr_args,
                    rebound_aggr_args,
                    needed_columns: self.needed_columns.clone(),
                    group_indices: Vec::new(),
                    partial_schema,
                    has_float_keys: self.has_float_keys,
                    table_tracked_bytes: 0,
                    radix: None,
                    radix_ticket: None,
                    shared_radix: grouped_shared,
                    worker_id,
                    spill,
                    can_raw_bypass,
                    rows_since_flush: 0,
                    direct_scatter: false,
                    direct_scatter_rows: 0,
                    total_direct_scatter_rows: 0,
                    preagg_reused_flushes: 0,
                    hash_buf: Vec::new(),
                    reservation,
                }))
            }
        }
    }

    fn new_grouped_state_with_spill(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> Result<GroupedState> {
        let group_schema = self.group_schema.as_ref().ok_or_else(|| {
            datafusion_common::internal_datafusion_err!("expected grouped schema")
        })?;
        let group_values = FastGroupValues::new(Arc::clone(group_schema))?;
        let aggr_args = self
            .plan
            .phys_aggrs
            .iter()
            .map(|spec| spec.args.iter().cloned().map(ArgEvaluator::new).collect())
            .collect();
        let rebound_aggr_args = self
            .plan
            .phys_aggrs
            .iter()
            .map(|spec| {
                spec.rebound_args
                    .iter()
                    .cloned()
                    .map(ArgEvaluator::new)
                    .collect()
            })
            .collect();
        let group_exprs = self
            .group_exprs
            .iter()
            .cloned()
            .map(ArgEvaluator::new)
            .collect();
        let rebound_group_exprs = self
            .rebound_group_exprs
            .iter()
            .cloned()
            .map(ArgEvaluator::new)
            .collect();
        let accumulators = self
            .plan
            .phys_aggrs
            .iter()
            .map(FastGroupsAccumulator::from_spec)
            .collect::<Result<Vec<_>>>()?;
        let mut fields: Vec<Arc<Field>> = group_schema
            .fields()
            .iter()
            .map(|f| Arc::new((**f).clone().with_nullable(true)))
            .collect();
        for (i, phys) in self.plan.phys_aggrs.iter().enumerate() {
            for (j, dt) in phys.state_types.iter().enumerate() {
                fields.push(Arc::new(Field::new(format!("s_{i}_{j}"), dt.clone(), true)));
            }
        }
        let partial_schema = Arc::new(Schema::new(fields));
        Ok(GroupedState {
            group_values,
            group_schema: Arc::clone(group_schema),
            grouping_sets: self.grouping_sets.clone(),
            group_exprs,
            rebound_group_exprs,
            accumulators,
            count_star_idx: self.plan.count_star_idx,
            aggr_args,
            rebound_aggr_args,
            needed_columns: self.needed_columns.clone(),
            group_indices: Vec::new(),
            partial_schema,
            has_float_keys: self.has_float_keys,
            table_tracked_bytes: 0,
            radix: None,
            radix_ticket: None,
            shared_radix: None,
            worker_id: 0,
            spill,
            can_raw_bypass: false,
            rows_since_flush: 0,
            direct_scatter: false,
            direct_scatter_rows: 0,
            total_direct_scatter_rows: 0,
            preagg_reused_flushes: 0,
            hash_buf: Vec::new(),
            reservation,
        })
    }

    pub(super) fn finalize(&self, combined: AggregateState) -> FinalizedAggregate {
        FinalizedAggregate {
            schema: Arc::clone(&self.schema),
            group_schema: self.group_schema.clone(),
            grouping_sets: self.grouping_sets.clone(),
            plan: (*self.plan).clone(),
            state_col_counts: self.state_col_counts.clone(),
            has_float_keys: self.has_float_keys,
            direct_grouped: self.direct_grouped.as_deref().cloned(),
            state: combined,
            presized_partitions: Arc::new(AtomicUsize::new(0)),
            presized_groups: Arc::new(AtomicUsize::new(0)),
            radix_hashed_chunks: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub(super) fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        let aggr_args: Vec<Arc<dyn PhysicalExpr>> = self
            .aggr_exprs
            .iter()
            .flat_map(|aggr| aggr.expressions())
            .collect();
        apply_expression_roots(self.group_exprs.iter().chain(aggr_args.iter()), f)
    }

    pub(super) fn display_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AggregateSink[")?;
        let mut need_comma = false;
        if !self.group_names.is_empty() {
            write!(f, "group=[{}]", self.group_names.join(", "))?;
            need_comma = true;
        }
        if let Some(spec) = &self.grouping_sets {
            if need_comma {
                write!(f, ", ")?;
            }
            write!(f, "grouping_sets={}", spec.groups.len())?;
            need_comma = true;
        }
        if !self.aggr_exprs.is_empty() {
            if need_comma {
                write!(f, ", ")?;
            }
            write!(f, "aggr=[")?;
            for (i, aggr) in self.aggr_exprs.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", aggr.name())?;
            }
            write!(f, "]")?;
        }
        write!(f, "]")
    }
}

enum SharedAggregateRadixInner {
    Grouped(Arc<SharedRadixAggState<GroupedRadixMerger>>),
    DirectGrouped(Arc<SharedRadixAggState<DirectGroupedRadixMerger>>),
}

impl Clone for SharedAggregateRadixInner {
    fn clone(&self) -> Self {
        match self {
            Self::Grouped(s) => Self::Grouped(Arc::clone(s)),
            Self::DirectGrouped(s) => Self::DirectGrouped(Arc::clone(s)),
        }
    }
}

#[derive(Clone)]
pub(super) struct SharedAggregateRadix(SharedAggregateRadixInner);

pub(super) enum AggregateState {
    Ungrouped(UngroupedState),
    Grouped(GroupedState),
    DirectGrouped(DirectGroupedState),
}

impl AggregateState {
    pub(super) fn shared_radix(&self) -> Option<SharedAggregateRadix> {
        match self {
            Self::Ungrouped(_) => None,
            Self::Grouped(s) => s.shared_radix.as_ref().map(|r| {
                SharedAggregateRadix(SharedAggregateRadixInner::Grouped(Arc::clone(r)))
            }),
            Self::DirectGrouped(s) => s.shared_radix.as_ref().map(|r| {
                SharedAggregateRadix(SharedAggregateRadixInner::DirectGrouped(
                    Arc::clone(r),
                ))
            }),
        }
    }

    pub(super) fn has_undrained_radix_with_shared(&self) -> bool {
        match self {
            Self::Ungrouped(_) => false,
            Self::Grouped(s) => s.radix.is_some() && s.shared_radix.is_some(),
            Self::DirectGrouped(s) => s.radix.is_some() && s.shared_radix.is_some(),
        }
    }

    pub(super) fn shared_radix_notify(&self) -> Option<(Arc<AtomicBool>, Arc<Notify>)> {
        match self {
            Self::Ungrouped(_) => None,
            Self::Grouped(s) => s.shared_radix.as_ref().map(|r| r.activated_notify()),
            Self::DirectGrouped(s) => {
                s.shared_radix.as_ref().map(|r| r.activated_notify())
            }
        }
    }

    pub(super) fn drain_radix_if_shared_active(
        &mut self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        match self {
            Self::Ungrouped(_) => Ok(()),
            Self::Grouped(s) => {
                if s.is_shared_radix_active() {
                    s.drain_radix_to_shared(tx)?;
                }
                Ok(())
            }
            Self::DirectGrouped(s) => {
                if s.is_shared_radix_active() {
                    s.drain_radix_to_shared(tx)?;
                }
                Ok(())
            }
        }
    }
    #[cfg(test)]
    pub(super) fn add_view(&mut self, view: &BatchView) -> Result<()> {
        if view.is_empty() {
            return Ok(());
        }
        match self {
            Self::Ungrouped(state) => state.add_view(view),
            Self::Grouped(state) => state.add_view(view),
            Self::DirectGrouped(state) => state.add_view(view),
        }
    }

    pub(super) fn add_view_spillable(
        &mut self,
        view: &BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if view.is_empty() {
            return Ok(());
        }
        match self {
            Self::Ungrouped(state) => state.add_view(view),
            Self::Grouped(state) => state.add_view_spillable(view, tx),
            Self::DirectGrouped(state) => state.add_view_spillable(view, tx),
        }
    }

    #[cfg(test)]
    pub(super) fn add_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        self.add_view(&BatchView::all(batch.clone()))
    }

    pub(super) async fn merge_from(
        &mut self,
        other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        match (self, other) {
            (Self::Ungrouped(dst), Self::Ungrouped(src)) => {
                dst.merge_from(src)?;
                Ok(true)
            }
            (Self::Grouped(dst), Self::Grouped(src)) => dst.merge_from(src, tx).await,
            (Self::DirectGrouped(dst), Self::DirectGrouped(src)) => {
                dst.merge_from(src, tx).await
            }
            _ => internal_err!("Morsel aggregate worker state kind mismatch"),
        }
    }
}

#[inline]
fn has_nested_logical_nulls(dt: &DataType) -> bool {
    matches!(
        dt,
        DataType::Null
            | DataType::Dictionary(_, _)
            | DataType::Union(_, _)
            | DataType::RunEndEncoded(_, _)
    )
}

#[inline]
fn array_has_no_nulls_fast(array: &ArrayRef) -> bool {
    !has_nested_logical_nulls(array.data_type()) && array.null_count() == 0
}

#[inline]
fn ensure_has_val(
    has_val: &mut Option<Vec<bool>>,
    prev_num_groups: usize,
    total_num_groups: usize,
) -> &mut Vec<bool> {
    let hv = has_val.get_or_insert_with(|| vec![true; prev_num_groups]);
    if hv.len() < total_num_groups {
        hv.resize(total_num_groups, false);
    }
    hv
}

fn build_null_buffer_from_has_val(
    has_val: Option<Vec<bool>>,
) -> Option<arrow::buffer::NullBuffer> {
    let hv = has_val?;
    let mut builder = NullBufferBuilder::new(hv.len());
    for v in hv {
        builder.append(v);
    }
    builder.finish()
}

macro_rules! for_each_selected_row_simple {
    ($selection:expr, $num_rows:expr, $row:ident => $body:expr) => {
        match $selection {
            Selection::All => {
                for $row in 0..$num_rows {
                    $body
                }
            }
            Selection::Mask { bits, .. } => {
                for $row in bits.set_indices() {
                    $body
                }
            }
            Selection::Indices(indices) => {
                for &idx in indices.values() {
                    let $row = idx as usize;
                    $body
                }
            }
        }
    };
}

enum FastUngroupedAccumulator {
    CountStar {
        count: i64,
    },
    CountCol {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
        count: i64,
    },
    SumDecimal128 {
        data_type: DataType,
        fast_input: Option<Decimal128Input>,
        rebound_fast_input: Option<Decimal128Input>,
        sum: i128,
        has_val: bool,
    },
    SumInt64 {
        direct_col: Option<(usize, SumIntInputKind)>,
        rebound_direct_col: Option<(usize, SumIntInputKind)>,
        sum: i64,
        has_val: bool,
    },
    SumFloat64 {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
        sum: f64,
        has_val: bool,
    },
    Generic(Box<dyn Accumulator>),
}

impl FastUngroupedAccumulator {
    fn from_spec(spec: &PhysAggSpec) -> Result<Self> {
        Ok(match &spec.kind {
            PhysAggKind::CountStar => Self::CountStar { count: 0 },
            PhysAggKind::CountCol {
                direct_col,
                rebound_direct_col,
                ..
            } => Self::CountCol {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                count: 0,
            },
            PhysAggKind::SumDecimal128 {
                data_type,
                fast_input,
                rebound_fast_input,
            } => Self::SumDecimal128 {
                data_type: data_type.clone(),
                fast_input: *fast_input,
                rebound_fast_input: *rebound_fast_input,
                sum: 0,
                has_val: false,
            },
            PhysAggKind::SumInt64 {
                direct_col,
                rebound_direct_col,
            } => Self::SumInt64 {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                sum: 0,
                has_val: false,
            },
            PhysAggKind::SumFloat64 {
                direct_col,
                rebound_direct_col,
            } => Self::SumFloat64 {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                sum: 0.0,
                has_val: false,
            },
            PhysAggKind::Generic { aggr, .. } => {
                Self::Generic(aggr.create_accumulator()?)
            }
        })
    }

    fn supports_direct_view(&self) -> bool {
        match self {
            Self::CountStar { .. } => true,
            Self::CountCol { direct_col, .. } => direct_col.is_some(),
            Self::SumDecimal128 { fast_input, .. } => fast_input.is_some(),
            Self::SumInt64 { direct_col, .. } => direct_col.is_some(),
            // Keep ungrouped Float64 sums on `update_dense` -> `arrow::compute::sum`
            // so floating-point summation order matches stock `SumAccumulator`/`AvgAccumulator`.
            Self::SumFloat64 { .. } | Self::Generic(_) => false,
        }
    }

    fn size(&self) -> usize {
        match self {
            Self::Generic(acc) => acc.size(),
            _ => size_of::<Self>(),
        }
    }

    fn update_view_direct(&mut self, view: &BatchView) -> Result<()> {
        let batch = view.batch();
        let selection = view.selection();
        let batch_rows = batch.num_rows();
        let selected_rows = view.num_rows();
        match self {
            Self::CountStar { count } => {
                let delta = i64::try_from(selected_rows).map_err(|_| count_overflow())?;
                *count = count.checked_add(delta).ok_or_else(count_overflow)?;
            }
            Self::CountCol {
                direct_col: Some(col),
                count,
                ..
            } => {
                let arr = batch.column(*col);
                if matches!(arr.data_type(), DataType::Null) {
                    return Ok(());
                }
                if array_has_no_nulls_fast(arr) {
                    let delta =
                        i64::try_from(selected_rows).map_err(|_| count_overflow())?;
                    *count = count.checked_add(delta).ok_or_else(count_overflow)?;
                } else if let Some(nulls) = arr.logical_nulls() {
                    if nulls.null_count() == 0 {
                        let delta =
                            i64::try_from(selected_rows).map_err(|_| count_overflow())?;
                        *count = count.checked_add(delta).ok_or_else(count_overflow)?;
                    } else if nulls.null_count() < arr.len() {
                        let mut valid = 0i64;
                        if view.is_all() {
                            valid = (arr.len() - nulls.null_count()) as i64;
                        } else {
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                if nulls.is_valid(row) {
                                    valid += 1;
                                }
                            });
                        }
                        *count = count.checked_add(valid).ok_or_else(count_overflow)?;
                    }
                } else {
                    let delta =
                        i64::try_from(selected_rows).map_err(|_| count_overflow())?;
                    *count = count.checked_add(delta).ok_or_else(count_overflow)?;
                }
            }
            Self::SumDecimal128 {
                fast_input: Some(input),
                sum,
                has_val,
                ..
            } => {
                let mut acc = *sum;
                let mut saw = *has_val;
                match *input {
                    Decimal128Input::Col(c) => {
                        let arr = batch
                            .column(c)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {c}"
                                )
                            })?;
                        let vals = arr.values();
                        if arr.null_count() == 0 {
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                acc = acc.wrapping_add(vals[row]);
                            });
                            saw = true;
                        } else if arr.null_count() < arr.len() {
                            let nulls = arr.nulls().unwrap();
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                if nulls.is_valid(row) {
                                    acc = acc.wrapping_add(vals[row]);
                                    saw = true;
                                }
                            });
                        }
                    }
                    Decimal128Input::MulColCol { a, b }
                    | Decimal128Input::MulColAddLit { a, b, .. }
                    | Decimal128Input::MulColSubFromLit { a, b, .. }
                    | Decimal128Input::MulColSubLit { a, b, .. } => {
                        let arr_a = batch
                            .column(a)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {a}"
                                )
                            })?;
                        let arr_b = batch
                            .column(b)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {b}"
                                )
                            })?;
                        let va = arr_a.values();
                        let vb = arr_b.values();
                        if arr_a.null_count() == 0 && arr_b.null_count() == 0 {
                            match *input {
                                Decimal128Input::MulColCol { .. } => {
                                    for_each_selected_row_simple!(selection, batch_rows, row => {
                                        acc = acc.wrapping_add(checked_mul_i128_fast(va[row], vb[row])?);
                                    });
                                }
                                Decimal128Input::MulColAddLit { lit, .. } => {
                                    for_each_selected_row_simple!(selection, batch_rows, row => {
                                        let rhs = checked_add_i128(lit, vb[row])?;
                                        acc = acc.wrapping_add(checked_mul_i128_fast(va[row], rhs)?);
                                    });
                                }
                                Decimal128Input::MulColSubFromLit { lit, .. } => {
                                    for_each_selected_row_simple!(selection, batch_rows, row => {
                                        let rhs = checked_sub_i128(lit, vb[row])?;
                                        acc = acc.wrapping_add(checked_mul_i128_fast(va[row], rhs)?);
                                    });
                                }
                                Decimal128Input::MulColSubLit { lit, .. } => {
                                    for_each_selected_row_simple!(selection, batch_rows, row => {
                                        let rhs = checked_sub_i128(vb[row], lit)?;
                                        acc = acc.wrapping_add(checked_mul_i128_fast(va[row], rhs)?);
                                    });
                                }
                                Decimal128Input::Col(_) => unreachable!(),
                            }
                            saw = true;
                        } else if arr_a.null_count() < arr_a.len()
                            && arr_b.null_count() < arr_b.len()
                        {
                            let na = arr_a.nulls();
                            let nb = arr_b.nulls();
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                if na.is_none_or(|m| m.is_valid(row))
                                    && nb.is_none_or(|m| m.is_valid(row))
                                {
                                    let val = match *input {
                                        Decimal128Input::MulColCol { .. } => {
                                            checked_mul_i128_fast(va[row], vb[row])?
                                        }
                                        Decimal128Input::MulColAddLit { lit, .. } => {
                                            let rhs = checked_add_i128(lit, vb[row])?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::MulColSubFromLit { lit, .. } => {
                                            let rhs = checked_sub_i128(lit, vb[row])?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::MulColSubLit { lit, .. } => {
                                            let rhs = checked_sub_i128(vb[row], lit)?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::Col(_) => unreachable!(),
                                    };
                                    acc = acc.wrapping_add(val);
                                    saw = true;
                                }
                            });
                        }
                    }
                }
                *sum = acc;
                *has_val = saw;
            }
            Self::SumInt64 {
                direct_col: Some((col, kind)),
                sum,
                has_val,
                ..
            } => {
                let mut acc = *sum;
                let mut saw = *has_val;
                match kind {
                    SumIntInputKind::Int64 => {
                        let arr = batch
                            .column(*col)
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Int64 column at {col}"
                                )
                            })?;
                        let vals = arr.values();
                        if arr.null_count() == 0 {
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                acc = acc.wrapping_add(vals[row]);
                            });
                            saw = true;
                        } else if arr.null_count() < arr.len() {
                            let nulls = arr.nulls().unwrap();
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                if nulls.is_valid(row) {
                                    acc = acc.wrapping_add(vals[row]);
                                    saw = true;
                                }
                            });
                        }
                    }
                    SumIntInputKind::Int32 => {
                        let arr = batch
                            .column(*col)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Int32 column at {col}"
                                )
                            })?;
                        let vals = arr.values();
                        if arr.null_count() == 0 {
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                acc = acc.wrapping_add(vals[row] as i64);
                            });
                            saw = true;
                        } else if arr.null_count() < arr.len() {
                            let nulls = arr.nulls().unwrap();
                            for_each_selected_row_simple!(selection, batch_rows, row => {
                                if nulls.is_valid(row) {
                                    acc = acc.wrapping_add(vals[row] as i64);
                                    saw = true;
                                }
                            });
                        }
                    }
                }
                *sum = acc;
                *has_val = saw;
            }
            _ => {
                return internal_err!(
                    "update_view_direct called on non-direct ungrouped accumulator"
                );
            }
        }
        Ok(())
    }

    fn update_dense(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        args: &mut [ArgEvaluator],
    ) -> Result<()> {
        match self {
            Self::CountStar { count } => {
                let delta =
                    i64::try_from(batch.num_rows()).map_err(|_| count_overflow())?;
                *count = count.checked_add(delta).ok_or_else(count_overflow)?;
            }
            Self::CountCol {
                direct_col,
                rebound_direct_col,
                count,
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                let evaluated;
                let arr = if let Some(c) = col {
                    batch.column(c)
                } else {
                    evaluated = args[0].evaluate(batch)?;
                    &evaluated
                };
                if matches!(arr.data_type(), DataType::Null) {
                    return Ok(());
                }
                let valid = if array_has_no_nulls_fast(arr) {
                    arr.len()
                } else if let Some(nulls) = arr.logical_nulls() {
                    arr.len() - nulls.null_count()
                } else {
                    arr.len()
                };
                let delta = i64::try_from(valid).map_err(|_| count_overflow())?;
                *count = count.checked_add(delta).ok_or_else(count_overflow)?;
            }
            Self::SumDecimal128 {
                fast_input,
                rebound_fast_input,
                sum,
                has_val,
                ..
            } => {
                let input = if rebound {
                    *rebound_fast_input
                } else {
                    *fast_input
                };
                if let Some(fi) = input {
                    let mut tmp = Self::SumDecimal128 {
                        data_type: DataType::Null,
                        fast_input: Some(fi),
                        rebound_fast_input: None,
                        sum: *sum,
                        has_val: *has_val,
                    };
                    tmp.update_view_direct(&BatchView::all(batch.clone()))?;
                    if let Self::SumDecimal128 {
                        sum: s,
                        has_val: hv,
                        ..
                    } = tmp
                    {
                        *sum = s;
                        *has_val = hv;
                    }
                    return Ok(());
                }
                let evaluated = args[0].evaluate(batch)?;
                let arr = evaluated
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 array for SUM"
                        )
                    })?;
                if let Some(x) = arrow::compute::sum(arr) {
                    *sum = sum.wrapping_add(x);
                    *has_val = true;
                }
            }
            Self::SumInt64 {
                direct_col,
                rebound_direct_col,
                sum,
                has_val,
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                if let Some((c, kind)) = col {
                    let mut tmp = Self::SumInt64 {
                        direct_col: Some((c, kind)),
                        rebound_direct_col: None,
                        sum: *sum,
                        has_val: *has_val,
                    };
                    tmp.update_view_direct(&BatchView::all(batch.clone()))?;
                    if let Self::SumInt64 {
                        sum: s,
                        has_val: hv,
                        ..
                    } = tmp
                    {
                        *sum = s;
                        *has_val = hv;
                    }
                    return Ok(());
                }
                let evaluated = args[0].evaluate(batch)?;
                let arr =
                    evaluated
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 array for SUM"
                            )
                        })?;
                if let Some(x) = arrow::compute::sum(arr) {
                    *sum = sum.wrapping_add(x);
                    *has_val = true;
                }
            }
            Self::SumFloat64 {
                direct_col,
                rebound_direct_col,
                sum,
                has_val,
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                let evaluated;
                let arr_ref = if let Some(c) = col {
                    batch.column(c)
                } else {
                    evaluated = args[0].evaluate(batch)?;
                    &evaluated
                };
                let arr =
                    arr_ref
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Float64 array for SUM"
                            )
                        })?;
                if let Some(x) = arrow::compute::sum(arr) {
                    *sum += x;
                    *has_val = true;
                }
            }
            Self::Generic(acc) => {
                let arrays = args
                    .iter_mut()
                    .map(|arg| arg.evaluate(batch))
                    .collect::<Result<Vec<_>>>()?;
                acc.update_batch(&arrays)?;
            }
        }
        Ok(())
    }

    fn merge_from(&mut self, other: &mut Self) -> Result<()> {
        match (self, other) {
            (Self::CountStar { count: dst }, Self::CountStar { count: src })
            | (Self::CountCol { count: dst, .. }, Self::CountCol { count: src, .. }) => {
                *dst = dst.checked_add(*src).ok_or_else(count_overflow)?;
            }
            (
                Self::SumDecimal128 {
                    sum: ds,
                    has_val: dh,
                    ..
                },
                Self::SumDecimal128 {
                    sum: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                if *sh {
                    *ds = ds.wrapping_add(*ss);
                    *dh = true;
                }
            }
            (
                Self::SumInt64 {
                    sum: ds,
                    has_val: dh,
                    ..
                },
                Self::SumInt64 {
                    sum: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                if *sh {
                    *ds = ds.wrapping_add(*ss);
                    *dh = true;
                }
            }
            (
                Self::SumFloat64 {
                    sum: ds,
                    has_val: dh,
                    ..
                },
                Self::SumFloat64 {
                    sum: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                if *sh {
                    *ds += *ss;
                    *dh = true;
                }
            }
            (Self::Generic(dst), Self::Generic(src)) => {
                let states: Vec<ArrayRef> = src
                    .state()?
                    .into_iter()
                    .map(|scalar| scalar.to_array_of_size(1))
                    .collect::<Result<_>>()?;
                dst.merge_batch(&states)?;
            }
            _ => return internal_err!("Morsel ungrouped accumulator kind mismatch"),
        }
        Ok(())
    }

    fn evaluate_to_array(&mut self) -> Result<ArrayRef> {
        match self {
            Self::CountStar { count } | Self::CountCol { count, .. } => {
                Ok(Arc::new(Int64Array::from(vec![*count])))
            }
            Self::SumDecimal128 {
                data_type,
                sum,
                has_val,
                ..
            } => {
                let val = has_val.then_some(*sum);
                let (p, s) = match data_type {
                    DataType::Decimal128(p, s) => (*p, *s),
                    _ => return internal_err!("Expected Decimal128 type"),
                };
                Ok(Arc::new(
                    Decimal128Array::from(vec![val]).with_precision_and_scale(p, s)?,
                ))
            }
            Self::SumInt64 { sum, has_val, .. } => {
                Ok(Arc::new(Int64Array::from(vec![has_val.then_some(*sum)])))
            }
            Self::SumFloat64 { sum, has_val, .. } => {
                Ok(Arc::new(Float64Array::from(vec![has_val.then_some(*sum)])))
            }
            Self::Generic(acc) => acc.evaluate()?.to_array_of_size(1),
        }
    }
}

pub(super) struct UngroupedState {
    accumulators: Vec<FastUngroupedAccumulator>,
    aggr_args: Vec<Vec<ArgEvaluator>>,
    needed_columns: Vec<usize>,
    rebound_aggr_args: Vec<Vec<ArgEvaluator>>,
    all_direct_view: bool,
    has_rows: bool,
    reservation: MemoryReservation,
}

impl UngroupedState {
    fn tracked_bytes(&self) -> usize {
        self.accumulators
            .iter()
            .map(FastUngroupedAccumulator::size)
            .fold(0usize, usize::saturating_add)
    }

    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.tracked_bytes();
        if bytes != self.reservation.size() {
            self.reservation.try_resize(bytes)?;
        }
        Ok(())
    }

    fn add_view(&mut self, view: &BatchView) -> Result<()> {
        if self.all_direct_view {
            for acc in &mut self.accumulators {
                acc.update_view_direct(view)?;
            }
            self.has_rows = true;
            return self.update_reservation();
        }
        if view.is_all() {
            return self.add_batch(view.batch());
        }
        let compact = view.materialize_columns(&self.needed_columns)?;
        for (acc, args) in self
            .accumulators
            .iter_mut()
            .zip(&mut self.rebound_aggr_args)
        {
            acc.update_dense(&compact, true, args)?;
        }
        self.has_rows = true;
        self.update_reservation()
    }

    fn add_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        for (acc, args) in self.accumulators.iter_mut().zip(&mut self.aggr_args) {
            acc.update_dense(batch, false, args)?;
        }
        self.has_rows = true;
        self.update_reservation()
    }

    fn merge_from(&mut self, mut other: Self) -> Result<()> {
        if !other.has_rows {
            return Ok(());
        }
        for (dst, src) in self
            .accumulators
            .iter_mut()
            .zip(other.accumulators.iter_mut())
        {
            dst.merge_from(src)?;
        }
        self.has_rows = true;
        drop(other);
        self.update_reservation()
    }

    async fn emit(
        mut self,
        schema: &SchemaRef,
        output_plan: &[OutputAggPlan],
        result_operators: &[Operator],
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<()> {
        if tx.is_closed() {
            return Ok(());
        }
        let phys_arrays: Vec<ArrayRef> = self
            .accumulators
            .iter_mut()
            .map(FastUngroupedAccumulator::evaluate_to_array)
            .collect::<Result<_>>()?;
        let columns = evaluate_output_plan(output_plan, &phys_arrays)?;
        let batch = RecordBatch::try_new(Arc::clone(schema), columns)?;
        drop(self);
        let batch = apply_operators(result_operators, batch)?;
        if batch.num_rows() > 0 && !tx.is_closed() {
            if let Some(run) = measurement {
                metrics::send(run, None, tx, batch).await;
            } else {
                let _ = tx.send(batch).await;
            }
        }
        Ok(())
    }
}

enum FastGroupsAccumulator {
    CountStar {
        counts: Vec<i64>,
    },
    CountCol {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
        count_star_idx: Option<usize>,
        counts: Vec<i64>,
        null_counts: Option<Vec<i64>>,
    },
    SumDecimal128 {
        data_type: DataType,
        fast_input: Option<Decimal128Input>,
        rebound_fast_input: Option<Decimal128Input>,
        sums: Vec<i128>,
        has_val: Option<Vec<bool>>,
    },
    SumInt64 {
        direct_col: Option<(usize, SumIntInputKind)>,
        rebound_direct_col: Option<(usize, SumIntInputKind)>,
        sums: Vec<i64>,
        has_val: Option<Vec<bool>>,
    },
    SumFloat64 {
        direct_col: Option<usize>,
        rebound_direct_col: Option<usize>,
        sums: Vec<f64>,
        has_val: Option<Vec<bool>>,
    },
    Generic(Box<dyn GroupsAccumulator>),
}

impl FastGroupsAccumulator {
    fn from_spec(spec: &PhysAggSpec) -> Result<Self> {
        Ok(match &spec.kind {
            PhysAggKind::CountStar => Self::CountStar { counts: Vec::new() },
            PhysAggKind::CountCol {
                direct_col,
                rebound_direct_col,
                count_star_idx,
            } => Self::CountCol {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                count_star_idx: *count_star_idx,
                counts: Vec::new(),
                null_counts: None,
            },
            PhysAggKind::SumDecimal128 {
                data_type,
                fast_input,
                rebound_fast_input,
            } => Self::SumDecimal128 {
                data_type: data_type.clone(),
                fast_input: *fast_input,
                rebound_fast_input: *rebound_fast_input,
                sums: Vec::new(),
                has_val: None,
            },
            PhysAggKind::SumInt64 {
                direct_col,
                rebound_direct_col,
            } => Self::SumInt64 {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                sums: Vec::new(),
                has_val: None,
            },
            PhysAggKind::SumFloat64 {
                direct_col,
                rebound_direct_col,
            } => Self::SumFloat64 {
                direct_col: *direct_col,
                rebound_direct_col: *rebound_direct_col,
                sums: Vec::new(),
                has_val: None,
            },
            PhysAggKind::Generic { aggr, .. } => {
                Self::Generic(create_groups_accumulator(aggr, false)?)
            }
        })
    }

    fn size(&self) -> usize {
        match self {
            Self::CountStar { counts } => {
                counts.capacity().saturating_mul(size_of::<i64>())
            }
            Self::CountCol {
                counts,
                null_counts,
                ..
            } => counts
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(
                    null_counts
                        .as_ref()
                        .map_or(0, |v| v.capacity().saturating_mul(size_of::<i64>())),
                ),
            Self::SumDecimal128 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<i128>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::SumInt64 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::SumFloat64 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<f64>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::Generic(acc) => acc.size(),
        }
    }

    fn init_sparse_groups(&mut self, num_groups: usize) {
        match self {
            Self::CountStar { counts } => {
                if counts.len() < num_groups {
                    counts.resize(num_groups, 0);
                }
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    let nc = null_counts.get_or_insert_with(Vec::new);
                    if nc.len() < num_groups {
                        nc.resize(num_groups, 0);
                    }
                } else if counts.len() < num_groups {
                    counts.resize(num_groups, 0);
                }
            }
            Self::SumDecimal128 { sums, has_val, .. } => {
                if sums.len() < num_groups {
                    sums.resize(num_groups, 0);
                }
                let hv = has_val.get_or_insert_with(Vec::new);
                if hv.len() < num_groups {
                    hv.resize(num_groups, false);
                }
            }
            Self::SumInt64 { sums, has_val, .. } => {
                if sums.len() < num_groups {
                    sums.resize(num_groups, 0);
                }
                let hv = has_val.get_or_insert_with(Vec::new);
                if hv.len() < num_groups {
                    hv.resize(num_groups, false);
                }
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                if sums.len() < num_groups {
                    sums.resize(num_groups, 0.0);
                }
                let hv = has_val.get_or_insert_with(Vec::new);
                if hv.len() < num_groups {
                    hv.resize(num_groups, false);
                }
            }
            Self::Generic(_) => {}
        }
    }

    /// Direct indexed update for frozen-group Phase-2 matching, avoiding
    /// `take_record_batch` and full-batch `CastExpr` allocations on dense
    /// matches (e.g. `SELECT "RegionID", COUNT(*), SUM("ResolutionWidth") ...`).
    /// Returns `Ok(true)` if handled in-place, or `Ok(false)` to fall back to
    /// `take_record_batch` + `update_dense`.
    fn try_update_indexed(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        args: &[ArgEvaluator],
        matched_rows: &[u32],
        matched_groups: &[usize],
    ) -> Result<bool> {
        match self {
            Self::CountStar { counts } => {
                for &gid in matched_groups {
                    // SAFETY: `gid < num_groups <= counts.len()`.
                    let c = unsafe { counts.get_unchecked_mut(gid) };
                    *c = c.checked_add(1).ok_or_else(count_overflow)?;
                }
                Ok(true)
            }
            Self::SumInt64 {
                direct_col,
                rebound_direct_col,
                sums,
                has_val,
            } => {
                let col_idx = if let Some((c, _)) = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                } {
                    Some(c)
                } else if let Some(arg) = args.first() {
                    if let Some(c) = arg.expr.downcast_ref::<Column>() {
                        Some(c.index())
                    } else if let Some(cast) = arg.expr.downcast_ref::<CastExpr>()
                        && matches!(cast.cast_type(), DataType::Int64)
                        && let Some(c) = cast.expr().downcast_ref::<Column>()
                    {
                        Some(c.index())
                    } else {
                        None
                    }
                } else {
                    None
                };
                let Some(c) = col_idx else {
                    return Ok(false);
                };
                let arr = batch.column(c);
                let hv = has_val.as_deref_mut().expect("sparse has_val initialized");
                macro_rules! sum_int_indexed {
                    ($arr_ty:ty) => {{
                        let a = arr.as_any().downcast_ref::<$arr_ty>().unwrap();
                        let vals = a.values().as_ref();
                        if a.null_count() == 0 {
                            for (&row, &gid) in
                                matched_rows.iter().zip(matched_groups.iter())
                            {
                                let v =
                                    unsafe { *vals.get_unchecked(row as usize) } as i64;
                                unsafe {
                                    *sums.get_unchecked_mut(gid) =
                                        sums.get_unchecked(gid).wrapping_add(v);
                                    *hv.get_unchecked_mut(gid) = true;
                                }
                            }
                        } else {
                            for (&row, &gid) in
                                matched_rows.iter().zip(matched_groups.iter())
                            {
                                let r = row as usize;
                                if !a.is_null(r) {
                                    let v = unsafe { *vals.get_unchecked(r) } as i64;
                                    unsafe {
                                        *sums.get_unchecked_mut(gid) =
                                            sums.get_unchecked(gid).wrapping_add(v);
                                        *hv.get_unchecked_mut(gid) = true;
                                    }
                                }
                            }
                        }
                        Ok(true)
                    }};
                }
                match arr.data_type() {
                    DataType::Int64 => sum_int_indexed!(Int64Array),
                    DataType::Int32 => sum_int_indexed!(Int32Array),
                    DataType::Int16 => sum_int_indexed!(Int16Array),
                    DataType::Int8 => sum_int_indexed!(Int8Array),
                    DataType::UInt32 => sum_int_indexed!(UInt32Array),
                    DataType::UInt16 => sum_int_indexed!(UInt16Array),
                    DataType::UInt8 => sum_int_indexed!(UInt8Array),
                    _ => Ok(false),
                }
            }
            Self::SumFloat64 {
                direct_col,
                rebound_direct_col,
                sums,
                has_val,
            } => {
                let Some(c) = (if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                }) else {
                    return Ok(false);
                };
                let Some(a) = batch.column(c).as_any().downcast_ref::<Float64Array>()
                else {
                    return Ok(false);
                };
                let hv = has_val.as_deref_mut().expect("sparse has_val initialized");
                let vals = a.values().as_ref();
                if a.null_count() == 0 {
                    for (&row, &gid) in matched_rows.iter().zip(matched_groups.iter()) {
                        let v = unsafe { *vals.get_unchecked(row as usize) };
                        unsafe {
                            *sums.get_unchecked_mut(gid) += v;
                            *hv.get_unchecked_mut(gid) = true;
                        }
                    }
                } else {
                    for (&row, &gid) in matched_rows.iter().zip(matched_groups.iter()) {
                        let r = row as usize;
                        if !a.is_null(r) {
                            let v = unsafe { *vals.get_unchecked(r) };
                            unsafe {
                                *sums.get_unchecked_mut(gid) += v;
                                *hv.get_unchecked_mut(gid) = true;
                            }
                        }
                    }
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn pre_eval_args(
        &self,
        batch: &RecordBatch,
        rebound: bool,
        args: &mut [ArgEvaluator],
    ) -> Result<Option<Vec<ArrayRef>>> {
        match self {
            Self::CountStar { .. } => Ok(None),
            Self::CountCol {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                if col.is_some() {
                    Ok(None)
                } else {
                    Ok(Some(vec![args[0].evaluate(batch)?]))
                }
            }
            Self::SumDecimal128 {
                fast_input,
                rebound_fast_input,
                ..
            } => {
                let input = if rebound {
                    *rebound_fast_input
                } else {
                    *fast_input
                };
                if input.is_some() {
                    Ok(None)
                } else {
                    Ok(Some(vec![args[0].evaluate(batch)?]))
                }
            }
            Self::SumInt64 {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                if col.is_some() {
                    Ok(None)
                } else {
                    Ok(Some(vec![args[0].evaluate(batch)?]))
                }
            }
            Self::SumFloat64 {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                if col.is_some() {
                    Ok(None)
                } else {
                    Ok(Some(vec![args[0].evaluate(batch)?]))
                }
            }
            Self::Generic(_) => Ok(Some(
                args.iter_mut()
                    .map(|arg| arg.evaluate(batch))
                    .collect::<Result<Vec<_>>>()?,
            )),
        }
    }

    fn init_empty_groups(
        &mut self,
        total_num_groups: usize,
        spec: &PhysAggSpec,
    ) -> Result<()> {
        match self {
            Self::CountStar { counts } => {
                counts.resize(total_num_groups, 0);
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    if let Some(nc) = null_counts.as_mut() {
                        nc.resize(total_num_groups, 0);
                    }
                } else {
                    counts.resize(total_num_groups, 0);
                }
            }
            Self::SumDecimal128 { sums, has_val, .. } => {
                sums.resize(total_num_groups, 0);
                *has_val = Some(vec![false; total_num_groups]);
            }
            Self::SumInt64 { sums, has_val, .. } => {
                sums.resize(total_num_groups, 0);
                *has_val = Some(vec![false; total_num_groups]);
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                sums.resize(total_num_groups, 0.0);
                *has_val = Some(vec![false; total_num_groups]);
            }
            Self::Generic(acc) => {
                let PhysAggKind::Generic { arg_types, .. } = &spec.kind else {
                    return internal_err!(
                        "Expected Generic PhysAggKind for Generic accumulator"
                    );
                };
                let empty_args: Vec<ArrayRef> =
                    arg_types.iter().map(|dt| new_null_array(dt, 0)).collect();
                acc.update_batch(&empty_args, &[], None, total_num_groups)?;
            }
        }
        Ok(())
    }

    fn update_dense(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        args: &mut [ArgEvaluator],
        group_indices: &[usize],
        prev_num_groups: usize,
        total_num_groups: usize,
    ) -> Result<()> {
        self.update_dense_inner(
            batch,
            rebound,
            None,
            args,
            group_indices,
            prev_num_groups,
            total_num_groups,
        )
    }

    #[expect(clippy::too_many_arguments)]
    fn update_dense_inner(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        pre_eval: Option<&[ArrayRef]>,
        args: &mut [ArgEvaluator],
        group_indices: &[usize],
        prev_num_groups: usize,
        total_num_groups: usize,
    ) -> Result<()> {
        match self {
            Self::CountStar { counts } => {
                if counts.len() < total_num_groups {
                    counts.resize(total_num_groups, 0);
                }
                for &gid in group_indices {
                    // SAFETY: `gid < total_num_groups <= counts.len()`
                    let c = unsafe { counts.get_unchecked_mut(gid) };
                    *c = c.checked_add(1).ok_or_else(count_overflow)?;
                }
            }
            Self::CountCol {
                direct_col,
                rebound_direct_col,
                count_star_idx,
                counts,
                null_counts,
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                let evaluated;
                let arr = if let Some(c) = col {
                    batch.column(c)
                } else if let Some([pe_0, ..]) = pre_eval {
                    pe_0
                } else {
                    evaluated = args[0].evaluate(batch)?;
                    &evaluated
                };
                if count_star_idx.is_some() {
                    if array_has_no_nulls_fast(arr) {
                        if let Some(nc) = null_counts.as_mut()
                            && nc.len() < total_num_groups
                        {
                            nc.resize(total_num_groups, 0);
                        }
                        return Ok(());
                    }
                    if matches!(arr.data_type(), DataType::Null) {
                        let nc = null_counts.get_or_insert_with(Vec::new);
                        if nc.len() < total_num_groups {
                            nc.resize(total_num_groups, 0);
                        }
                        for &gid in group_indices {
                            let c = unsafe { nc.get_unchecked_mut(gid) };
                            *c = c.checked_add(1).ok_or_else(count_overflow)?;
                        }
                        return Ok(());
                    }
                    if let Some(nulls) = arr.logical_nulls()
                        && nulls.null_count() > 0
                    {
                        let nc = null_counts.get_or_insert_with(Vec::new);
                        if nc.len() < total_num_groups {
                            nc.resize(total_num_groups, 0);
                        }
                        if nulls.null_count() == arr.len() {
                            for &gid in group_indices {
                                let c = unsafe { nc.get_unchecked_mut(gid) };
                                *c = c.checked_add(1).ok_or_else(count_overflow)?;
                            }
                        } else {
                            for (row, &gid) in group_indices.iter().enumerate() {
                                if !nulls.is_valid(row) {
                                    let c = unsafe { nc.get_unchecked_mut(gid) };
                                    *c = c.checked_add(1).ok_or_else(count_overflow)?;
                                }
                            }
                        }
                    } else if let Some(nc) = null_counts.as_mut()
                        && nc.len() < total_num_groups
                    {
                        nc.resize(total_num_groups, 0);
                    }
                } else {
                    if counts.len() < total_num_groups {
                        counts.resize(total_num_groups, 0);
                    }
                    if matches!(arr.data_type(), DataType::Null) {
                        return Ok(());
                    }
                    if array_has_no_nulls_fast(arr) {
                        for &gid in group_indices {
                            let c = unsafe { counts.get_unchecked_mut(gid) };
                            *c = c.checked_add(1).ok_or_else(count_overflow)?;
                        }
                    } else if let Some(nulls) = arr.logical_nulls() {
                        if nulls.null_count() == 0 {
                            for &gid in group_indices {
                                let c = unsafe { counts.get_unchecked_mut(gid) };
                                *c = c.checked_add(1).ok_or_else(count_overflow)?;
                            }
                        } else if nulls.null_count() < arr.len() {
                            for (row, &gid) in group_indices.iter().enumerate() {
                                if nulls.is_valid(row) {
                                    let c = unsafe { counts.get_unchecked_mut(gid) };
                                    *c = c.checked_add(1).ok_or_else(count_overflow)?;
                                }
                            }
                        }
                    } else {
                        for &gid in group_indices {
                            let c = unsafe { counts.get_unchecked_mut(gid) };
                            *c = c.checked_add(1).ok_or_else(count_overflow)?;
                        }
                    }
                }
            }
            Self::SumDecimal128 {
                fast_input,
                rebound_fast_input,
                sums,
                has_val,
                ..
            } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0);
                }
                let input = if rebound {
                    *rebound_fast_input
                } else {
                    *fast_input
                };
                match input {
                    Some(Decimal128Input::Col(c)) => {
                        let arr = batch
                            .column(c)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {c}"
                                )
                            })?;
                        update_sum_decimal128_array(
                            arr,
                            group_indices,
                            prev_num_groups,
                            total_num_groups,
                            sums,
                            has_val,
                        );
                    }
                    Some(
                        fi @ (Decimal128Input::MulColCol { a, b }
                        | Decimal128Input::MulColAddLit { a, b, .. }
                        | Decimal128Input::MulColSubFromLit { a, b, .. }
                        | Decimal128Input::MulColSubLit { a, b, .. }),
                    ) => {
                        let arr_a = batch
                            .column(a)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {a}"
                                )
                            })?;
                        let arr_b = batch
                            .column(b)
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 column at {b}"
                                )
                            })?;
                        update_sum_decimal128_fused(
                            fi,
                            arr_a,
                            arr_b,
                            group_indices,
                            prev_num_groups,
                            total_num_groups,
                            sums,
                            has_val,
                        )?;
                    }
                    None => {
                        let evaluated;
                        let arr_ref = if let Some([pe_0, ..]) = pre_eval {
                            pe_0
                        } else {
                            evaluated = args[0].evaluate(batch)?;
                            &evaluated
                        };
                        let arr = arr_ref
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 array for SUM"
                                )
                            })?;
                        update_sum_decimal128_array(
                            arr,
                            group_indices,
                            prev_num_groups,
                            total_num_groups,
                            sums,
                            has_val,
                        );
                    }
                }
            }
            Self::SumInt64 {
                direct_col,
                rebound_direct_col,
                sums,
                has_val,
            } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0);
                }
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                match col {
                    Some((c, SumIntInputKind::Int32)) => {
                        let arr = batch
                            .column(c)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int32 column at {c}"
                            )
                        })?;
                        let vals = arr.values();
                        if arr.null_count() == 0 {
                            if let Some(hv) = has_val.as_mut() {
                                if hv.len() < total_num_groups {
                                    hv.resize(total_num_groups, false);
                                }
                                for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                                    unsafe {
                                        let s = sums.get_unchecked_mut(gid);
                                        *s = s.wrapping_add(v as i64);
                                        *hv.get_unchecked_mut(gid) = true;
                                    }
                                }
                            } else {
                                for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                                    unsafe {
                                        let s = sums.get_unchecked_mut(gid);
                                        *s = s.wrapping_add(v as i64);
                                    }
                                }
                            }
                        } else {
                            let hv = ensure_has_val(
                                has_val,
                                prev_num_groups,
                                total_num_groups,
                            );
                            if arr.null_count() < arr.len() {
                                let nulls = arr.nulls().unwrap();
                                for (row, (&v, &gid)) in
                                    vals.iter().zip(group_indices.iter()).enumerate()
                                {
                                    if nulls.is_valid(row) {
                                        unsafe {
                                            let s = sums.get_unchecked_mut(gid);
                                            *s = s.wrapping_add(v as i64);
                                            *hv.get_unchecked_mut(gid) = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    other => {
                        let evaluated;
                        let arr_ref = if let Some((c, SumIntInputKind::Int64)) = other {
                            batch.column(c)
                        } else if let Some([pe_0, ..]) = pre_eval {
                            pe_0
                        } else {
                            evaluated = args[0].evaluate(batch)?;
                            &evaluated
                        };
                        let arr = arr_ref
                            .as_any()
                            .downcast_ref::<Int64Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Int64 array for SUM"
                                )
                            })?;
                        update_sum_int64_array(
                            arr,
                            group_indices,
                            prev_num_groups,
                            total_num_groups,
                            sums,
                            has_val,
                        );
                    }
                }
            }
            Self::SumFloat64 {
                direct_col,
                rebound_direct_col,
                sums,
                has_val,
            } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0.0);
                }
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                let evaluated;
                let arr_ref = if let Some(c) = col {
                    batch.column(c)
                } else if let Some([pe_0, ..]) = pre_eval {
                    pe_0
                } else {
                    evaluated = args[0].evaluate(batch)?;
                    &evaluated
                };
                let arr =
                    arr_ref
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Float64 array for SUM"
                            )
                        })?;
                update_sum_float64_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    total_num_groups,
                    sums,
                    has_val,
                );
            }
            Self::Generic(acc) => {
                if let Some(pe) = pre_eval {
                    acc.update_batch(pe, group_indices, None, total_num_groups)?;
                } else {
                    let arrays = args
                        .iter_mut()
                        .map(|arg| arg.evaluate(batch))
                        .collect::<Result<Vec<_>>>()?;
                    acc.update_batch(&arrays, group_indices, None, total_num_groups)?;
                }
            }
        }
        Ok(())
    }

    fn merge_state(
        &mut self,
        states: &[ArrayRef],
        group_indices: &[usize],
        prev_num_groups: usize,
        total_num_groups: usize,
        cs_vals: Option<&[i64]>,
        same_as_cs: bool,
    ) -> Result<()> {
        match self {
            Self::CountStar { counts } => {
                if counts.len() < total_num_groups {
                    counts.resize(total_num_groups, 0);
                }
                let arr =
                    states[0]
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial count star column"
                            )
                        })?;
                for (&c, &gid) in arr.values().iter().zip(group_indices.iter()) {
                    let slot = unsafe { counts.get_unchecked_mut(gid) };
                    *slot = slot.checked_add(c).ok_or_else(count_overflow)?;
                }
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    if same_as_cs {
                        if let Some(nc) = null_counts.as_mut()
                            && nc.len() < total_num_groups
                        {
                            nc.resize(total_num_groups, 0);
                        }
                        return Ok(());
                    }
                    let cs = cs_vals.ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Missing CountStar partial state while merging linked CountCol"
                        )
                    })?;
                    let cc = states[0]
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial count column"
                            )
                        })?
                        .values();
                    if let Some(nc) = null_counts.as_mut()
                        && nc.len() < total_num_groups
                    {
                        nc.resize(total_num_groups, 0);
                    }
                    for ((&cs_v, &cc_v), &gid) in
                        cs.iter().zip(cc.iter()).zip(group_indices.iter())
                    {
                        let diff = cs_v - cc_v;
                        if diff != 0 {
                            let nc = null_counts.get_or_insert_with(Vec::new);
                            if nc.len() < total_num_groups {
                                nc.resize(total_num_groups, 0);
                            }
                            let slot = unsafe { nc.get_unchecked_mut(gid) };
                            *slot = slot.checked_add(diff).ok_or_else(count_overflow)?;
                        }
                    }
                } else {
                    if counts.len() < total_num_groups {
                        counts.resize(total_num_groups, 0);
                    }
                    let arr = states[0]
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial count column"
                            )
                        })?;
                    for (&c, &gid) in arr.values().iter().zip(group_indices.iter()) {
                        let slot = unsafe { counts.get_unchecked_mut(gid) };
                        *slot = slot.checked_add(c).ok_or_else(count_overflow)?;
                    }
                }
            }
            Self::SumDecimal128 { sums, has_val, .. } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0);
                }
                let arr = states[0]
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 partial sum column"
                        )
                    })?;
                update_sum_decimal128_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    total_num_groups,
                    sums,
                    has_val,
                );
            }
            Self::SumInt64 { sums, has_val, .. } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0);
                }
                let arr =
                    states[0]
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial sum column"
                            )
                        })?;
                update_sum_int64_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    total_num_groups,
                    sums,
                    has_val,
                );
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                if sums.len() < total_num_groups {
                    sums.resize(total_num_groups, 0.0);
                }
                let arr = states[0]
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Float64 partial sum column"
                        )
                    })?;
                update_sum_float64_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    total_num_groups,
                    sums,
                    has_val,
                );
            }
            Self::Generic(acc) => {
                acc.merge_batch(states, group_indices, total_num_groups)?;
            }
        }
        Ok(())
    }

    fn convert_raw_to_state(
        &self,
        batch: &RecordBatch,
        rebound: bool,
        args: &mut [ArgEvaluator],
        ones_col: Option<&ArrayRef>,
        out: &mut Vec<ArrayRef>,
    ) -> Result<()> {
        let n = batch.num_rows();
        match self {
            Self::CountStar { .. } => {
                if let Some(ones) = ones_col {
                    out.push(Arc::clone(ones));
                } else {
                    out.push(Arc::new(Int64Array::from_value(1, n)));
                }
            }
            Self::CountCol {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col_idx = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                let evaluated;
                let arr: &ArrayRef = if let Some(c) = col_idx {
                    batch.column(c)
                } else {
                    evaluated = args[0].evaluate(batch)?;
                    &evaluated
                };
                if matches!(arr.data_type(), DataType::Null) {
                    out.push(Arc::new(Int64Array::from_value(0, n)));
                } else if array_has_no_nulls_fast(arr) {
                    if let Some(ones) = ones_col {
                        out.push(Arc::clone(ones));
                    } else {
                        out.push(Arc::new(Int64Array::from_value(1, n)));
                    }
                } else if let Some(nulls) = arr.logical_nulls() {
                    if nulls.null_count() == 0 {
                        if let Some(ones) = ones_col {
                            out.push(Arc::clone(ones));
                        } else {
                            out.push(Arc::new(Int64Array::from_value(1, n)));
                        }
                    } else {
                        let counts: Vec<i64> =
                            (0..n).map(|i| i64::from(nulls.is_valid(i))).collect();
                        out.push(Arc::new(Int64Array::from(counts)));
                    }
                } else if let Some(ones) = ones_col {
                    out.push(Arc::clone(ones));
                } else {
                    out.push(Arc::new(Int64Array::from_value(1, n)));
                }
            }
            Self::SumDecimal128 {
                data_type,
                fast_input,
                rebound_fast_input,
                ..
            } => {
                let fi = if rebound {
                    *rebound_fast_input
                } else {
                    *fast_input
                };
                let arr = if let Some(fi) = fi {
                    fi.eval_to_array(batch, data_type)?
                } else {
                    let raw = args[0].evaluate(batch)?;
                    if raw.data_type() == data_type {
                        raw
                    } else {
                        let dec = raw
                            .as_any()
                            .downcast_ref::<Decimal128Array>()
                            .ok_or_else(|| {
                                datafusion_common::internal_datafusion_err!(
                                    "Expected Decimal128 array for SUM"
                                )
                            })?;
                        Arc::new(dec.clone().with_data_type(data_type.clone()))
                    }
                };
                out.push(arr);
            }
            Self::SumInt64 {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                match col {
                    Some((c, SumIntInputKind::Int32)) => {
                        let arr = batch
                            .column(c)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int32 column at {c}"
                            )
                        })?;
                        let vals: Vec<i64> =
                            arr.values().iter().map(|&v| v as i64).collect();
                        out.push(Arc::new(Int64Array::new(
                            vals.into(),
                            arr.nulls().cloned(),
                        )));
                    }
                    Some((c, SumIntInputKind::Int64)) => {
                        out.push(Arc::clone(batch.column(c)));
                    }
                    None => {
                        out.push(args[0].evaluate(batch)?);
                    }
                }
            }
            Self::SumFloat64 {
                direct_col,
                rebound_direct_col,
                ..
            } => {
                let col = if rebound {
                    *rebound_direct_col
                } else {
                    *direct_col
                };
                if let Some(c) = col {
                    out.push(Arc::clone(batch.column(c)));
                } else {
                    out.push(args[0].evaluate(batch)?);
                }
            }
            Self::Generic(acc) => {
                let arrays = args
                    .iter_mut()
                    .map(|arg| arg.evaluate(batch))
                    .collect::<Result<Vec<_>>>()?;
                out.extend(acc.convert_to_state(&arrays, None)?);
            }
        }
        Ok(())
    }

    fn drain_fast_array(&mut self, cs_arr: Option<&Arc<Int64Array>>) -> Result<ArrayRef> {
        match self {
            Self::CountStar { counts } => {
                let vals = std::mem::take(counts);
                Ok(Arc::new(Int64Array::from(vals)))
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    let cs = cs_arr.ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Missing CountStar array when draining linked CountCol"
                        )
                    })?;
                    let Some(nc) = null_counts.take() else {
                        return Ok(Arc::clone(cs) as ArrayRef);
                    };
                    let cs_vals = cs.values();
                    let out: Vec<i64> = cs_vals
                        .iter()
                        .enumerate()
                        .map(|(i, &total)| total - nc.get(i).copied().unwrap_or(0))
                        .collect();
                    Ok(Arc::new(Int64Array::from(out)))
                } else {
                    let vals = std::mem::take(counts);
                    Ok(Arc::new(Int64Array::from(vals)))
                }
            }
            Self::SumDecimal128 {
                data_type,
                sums,
                has_val,
                ..
            } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                let (p, s) = match data_type {
                    DataType::Decimal128(p, s) => (*p, *s),
                    _ => return internal_err!("Expected Decimal128 type"),
                };
                Ok(Arc::new(
                    Decimal128Array::new(vals.into(), nulls)
                        .with_precision_and_scale(p, s)?,
                ))
            }
            Self::SumInt64 { sums, has_val, .. } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                Ok(Arc::new(Int64Array::new(vals.into(), nulls)))
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                Ok(Arc::new(Float64Array::new(vals.into(), nulls)))
            }
            Self::Generic(_) => unreachable!("handled by caller"),
        }
    }
}

#[inline]
fn update_sum_decimal128_array(
    arr: &Decimal128Array,
    group_indices: &[usize],
    prev_num_groups: usize,
    total_num_groups: usize,
    sums: &mut [i128],
    has_val: &mut Option<Vec<bool>>,
) {
    let vals = arr.values();
    if arr.null_count() == 0 {
        if let Some(hv) = has_val.as_mut() {
            if hv.len() < total_num_groups {
                hv.resize(total_num_groups, false);
            }
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s = s.wrapping_add(v);
                    *hv.get_unchecked_mut(gid) = true;
                }
            }
        } else {
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s = s.wrapping_add(v);
                }
            }
        }
    } else {
        let hv = ensure_has_val(has_val, prev_num_groups, total_num_groups);
        if arr.null_count() < arr.len() {
            let nulls = arr.nulls().unwrap();
            for (row, (&v, &gid)) in vals.iter().zip(group_indices.iter()).enumerate() {
                if nulls.is_valid(row) {
                    unsafe {
                        let s = sums.get_unchecked_mut(gid);
                        *s = s.wrapping_add(v);
                        *hv.get_unchecked_mut(gid) = true;
                    }
                }
            }
        }
    }
}

#[expect(clippy::too_many_arguments)]
fn update_sum_decimal128_fused(
    input: Decimal128Input,
    arr_a: &Decimal128Array,
    arr_b: &Decimal128Array,
    group_indices: &[usize],
    prev_num_groups: usize,
    total_num_groups: usize,
    sums: &mut [i128],
    has_val: &mut Option<Vec<bool>>,
) -> Result<()> {
    let va = arr_a.values();
    let vb = arr_b.values();
    if arr_a.null_count() == 0 && arr_b.null_count() == 0 {
        if let Some(hv) = has_val.as_mut() {
            if hv.len() < total_num_groups {
                hv.resize(total_num_groups, false);
            }
            match input {
                Decimal128Input::MulColCol { .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let val = checked_mul_i128_fast(a_v, b_v)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                            *hv.get_unchecked_mut(gid) = true;
                        }
                    }
                }
                Decimal128Input::MulColAddLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_add_i128(lit, b_v)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                            *hv.get_unchecked_mut(gid) = true;
                        }
                    }
                }
                Decimal128Input::MulColSubFromLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_sub_i128(lit, b_v)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                            *hv.get_unchecked_mut(gid) = true;
                        }
                    }
                }
                Decimal128Input::MulColSubLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_sub_i128(b_v, lit)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                            *hv.get_unchecked_mut(gid) = true;
                        }
                    }
                }
                Decimal128Input::Col(_) => unreachable!(),
            }
        } else {
            match input {
                Decimal128Input::MulColCol { .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let val = checked_mul_i128_fast(a_v, b_v)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                        }
                    }
                }
                Decimal128Input::MulColAddLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_add_i128(lit, b_v)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                        }
                    }
                }
                Decimal128Input::MulColSubFromLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_sub_i128(lit, b_v)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                        }
                    }
                }
                Decimal128Input::MulColSubLit { lit, .. } => {
                    for ((&a_v, &b_v), &gid) in
                        va.iter().zip(vb.iter()).zip(group_indices.iter())
                    {
                        let rhs = checked_sub_i128(b_v, lit)?;
                        let val = checked_mul_i128_fast(a_v, rhs)?;
                        unsafe {
                            let s = sums.get_unchecked_mut(gid);
                            *s = s.wrapping_add(val);
                        }
                    }
                }
                Decimal128Input::Col(_) => unreachable!(),
            }
        }
    } else {
        let hv = ensure_has_val(has_val, prev_num_groups, total_num_groups);
        if arr_a.null_count() < arr_a.len() && arr_b.null_count() < arr_b.len() {
            let na = arr_a.nulls();
            let nb = arr_b.nulls();
            for (row, &gid) in group_indices.iter().enumerate() {
                if na.is_none_or(|m| m.is_valid(row))
                    && nb.is_none_or(|m| m.is_valid(row))
                {
                    let val = match input {
                        Decimal128Input::MulColCol { .. } => {
                            checked_mul_i128_fast(va[row], vb[row])?
                        }
                        Decimal128Input::MulColAddLit { lit, .. } => {
                            let rhs = checked_add_i128(lit, vb[row])?;
                            checked_mul_i128_fast(va[row], rhs)?
                        }
                        Decimal128Input::MulColSubFromLit { lit, .. } => {
                            let rhs = checked_sub_i128(lit, vb[row])?;
                            checked_mul_i128_fast(va[row], rhs)?
                        }
                        Decimal128Input::MulColSubLit { lit, .. } => {
                            let rhs = checked_sub_i128(vb[row], lit)?;
                            checked_mul_i128_fast(va[row], rhs)?
                        }
                        Decimal128Input::Col(_) => unreachable!(),
                    };
                    unsafe {
                        let s = sums.get_unchecked_mut(gid);
                        *s = s.wrapping_add(val);
                        *hv.get_unchecked_mut(gid) = true;
                    }
                }
            }
        }
    }
    Ok(())
}

#[inline]
fn update_sum_int64_array(
    arr: &Int64Array,
    group_indices: &[usize],
    prev_num_groups: usize,
    total_num_groups: usize,
    sums: &mut [i64],
    has_val: &mut Option<Vec<bool>>,
) {
    let vals = arr.values();
    if arr.null_count() == 0 {
        if let Some(hv) = has_val.as_mut() {
            if hv.len() < total_num_groups {
                hv.resize(total_num_groups, false);
            }
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s = s.wrapping_add(v);
                    *hv.get_unchecked_mut(gid) = true;
                }
            }
        } else {
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s = s.wrapping_add(v);
                }
            }
        }
    } else {
        let hv = ensure_has_val(has_val, prev_num_groups, total_num_groups);
        if arr.null_count() < arr.len() {
            let nulls = arr.nulls().unwrap();
            for (row, (&v, &gid)) in vals.iter().zip(group_indices.iter()).enumerate() {
                if nulls.is_valid(row) {
                    unsafe {
                        let s = sums.get_unchecked_mut(gid);
                        *s = s.wrapping_add(v);
                        *hv.get_unchecked_mut(gid) = true;
                    }
                }
            }
        }
    }
}

#[inline]
fn update_sum_float64_array(
    arr: &Float64Array,
    group_indices: &[usize],
    prev_num_groups: usize,
    total_num_groups: usize,
    sums: &mut [f64],
    has_val: &mut Option<Vec<bool>>,
) {
    let vals = arr.values();
    if arr.null_count() == 0 {
        if let Some(hv) = has_val.as_mut() {
            if hv.len() < total_num_groups {
                hv.resize(total_num_groups, false);
            }
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s += v;
                    *hv.get_unchecked_mut(gid) = true;
                }
            }
        } else {
            for (&v, &gid) in vals.iter().zip(group_indices.iter()) {
                unsafe {
                    let s = sums.get_unchecked_mut(gid);
                    *s += v;
                }
            }
        }
    } else {
        let hv = ensure_has_val(has_val, prev_num_groups, total_num_groups);
        if arr.null_count() < arr.len() {
            let nulls = arr.nulls().unwrap();
            for (row, (&v, &gid)) in vals.iter().zip(group_indices.iter()).enumerate() {
                if nulls.is_valid(row) {
                    unsafe {
                        let s = sums.get_unchecked_mut(gid);
                        *s += v;
                        *hv.get_unchecked_mut(gid) = true;
                    }
                }
            }
        }
    }
}

fn drain_fast_groups_state(
    accumulators: &mut [FastGroupsAccumulator],
    count_star_idx: Option<usize>,
) -> Result<Vec<Vec<ArrayRef>>> {
    let cs_arr: Option<Arc<Int64Array>> = if let Some(cs_idx) = count_star_idx {
        let FastGroupsAccumulator::CountStar { counts } = &mut accumulators[cs_idx]
        else {
            return internal_err!("Expected CountStar at count_star_idx");
        };
        Some(Arc::new(Int64Array::from(std::mem::take(counts))))
    } else {
        None
    };

    let mut out = Vec::with_capacity(accumulators.len());
    for (idx, acc) in accumulators.iter_mut().enumerate() {
        if Some(idx) == count_star_idx {
            out.push(vec![Arc::clone(cs_arr.as_ref().unwrap()) as ArrayRef]);
        } else if let FastGroupsAccumulator::Generic(g) = acc {
            out.push(g.state(EmitTo::All)?);
        } else {
            out.push(vec![acc.drain_fast_array(cs_arr.as_ref())?]);
        }
    }
    Ok(out)
}

fn evaluate_fast_groups(
    accumulators: &mut [FastGroupsAccumulator],
    count_star_idx: Option<usize>,
    output_plan: &[OutputAggPlan],
) -> Result<Vec<ArrayRef>> {
    let cs_arr: Option<Arc<Int64Array>> = if let Some(cs_idx) = count_star_idx {
        let FastGroupsAccumulator::CountStar { counts } = &mut accumulators[cs_idx]
        else {
            return internal_err!("Expected CountStar at count_star_idx");
        };
        Some(Arc::new(Int64Array::from(std::mem::take(counts))))
    } else {
        None
    };

    let mut phys_arrays = Vec::with_capacity(accumulators.len());
    for (idx, acc) in accumulators.iter_mut().enumerate() {
        if Some(idx) == count_star_idx {
            phys_arrays.push(Arc::clone(cs_arr.as_ref().unwrap()) as ArrayRef);
        } else if let FastGroupsAccumulator::Generic(g) = acc {
            phys_arrays.push(g.evaluate(EmitTo::All)?);
        } else {
            phys_arrays.push(acc.drain_fast_array(cs_arr.as_ref())?);
        }
    }
    evaluate_output_plan(output_plan, &phys_arrays)
}

/// Sentinel representing `NULL` in an inlined `Utf8View` (`len <= 12`).
/// No valid inlined view can have `(v as u32) == u32::MAX`.
const NULL_INLINE_VIEW: u128 = u128::MAX;
const TWO_UTF8VIEW_CACHE_SIZE: usize = 64;

struct InlineTwoUtf8ViewGroupValues {
    group_schema: SchemaRef,
    map: HashMap<(u128, u128), usize>,
    keys0: Vec<u128>,
    keys1: Vec<u128>,
    cache: [(u128, u128, u32); TWO_UTF8VIEW_CACHE_SIZE],
}

impl InlineTwoUtf8ViewGroupValues {
    fn new(group_schema: SchemaRef) -> Self {
        Self {
            group_schema,
            map: HashMap::new(),
            keys0: Vec::new(),
            keys1: Vec::new(),
            cache: [(0, 0, 0); TWO_UTF8VIEW_CACHE_SIZE],
        }
    }

    #[inline(always)]
    fn cache_slot(k0: u128, k1: u128) -> usize {
        let h0 = ((k0 as u64) ^ ((k0 >> 64) as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let h1 = ((k1 as u64) ^ ((k1 >> 64) as u64)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((h0 ^ h1) >> 58) as usize
    }

    #[inline(always)]
    fn intern_pair(&mut self, k0: u128, k1: u128) -> Option<usize> {
        let slot = Self::cache_slot(k0, k1);
        // SAFETY: `slot < 64 == TWO_UTF8VIEW_CACHE_SIZE`.
        // Only inlined views (`len <= 12`) or `NULL_INLINE_VIEW` are ever stored
        // in `cache`, so a cache hit guarantees both inputs are inlined.
        let entry = unsafe { self.cache.get_unchecked(slot) };
        if entry.2 != 0 && entry.0 == k0 && entry.1 == k1 {
            return Some((entry.2 - 1) as usize);
        }
        self.intern_pair_slow(k0, k1, slot)
    }

    #[cold]
    fn intern_pair_slow(&mut self, k0: u128, k1: u128, slot: usize) -> Option<usize> {
        if (k0 != NULL_INLINE_VIEW && (k0 as u32) > 12)
            || (k1 != NULL_INLINE_VIEW && (k1 as u32) > 12)
        {
            return None;
        }
        let gid = if let Some(&existing) = self.map.get(&(k0, k1)) {
            existing
        } else {
            let gid = self.keys0.len();
            self.map.insert((k0, k1), gid);
            self.keys0.push(k0);
            self.keys1.push(k1);
            gid
        };
        if gid < u32::MAX as usize {
            self.cache[slot] = (k0, k1, (gid + 1) as u32);
        }
        Some(gid)
    }

    fn emit_inlined_arrays(&mut self) -> Result<Vec<ArrayRef>> {
        let build_col = |mut views: Vec<u128>| -> Result<ArrayRef> {
            let has_null = views.contains(&NULL_INLINE_VIEW);
            let nulls = if has_null {
                let mut builder = NullBufferBuilder::new(views.len());
                for v in &mut views {
                    if *v == NULL_INLINE_VIEW {
                        *v = 0;
                        builder.append_null();
                    } else {
                        builder.append_non_null();
                    }
                }
                builder.finish()
            } else {
                None
            };
            Ok(Arc::new(StringViewArray::try_new(
                views.into(),
                vec![],
                nulls,
            )?))
        };
        let k0 = std::mem::take(&mut self.keys0);
        let k1 = std::mem::take(&mut self.keys1);
        self.map.clear();
        self.cache = [(0, 0, 0); TWO_UTF8VIEW_CACHE_SIZE];
        Ok(vec![build_col(k0)?, build_col(k1)?])
    }

    fn size(&self) -> usize {
        self.map
            .allocation_size()
            .saturating_add(
                self.keys0
                    .capacity()
                    .saturating_add(self.keys1.capacity())
                    .saturating_mul(size_of::<u128>()),
            )
            .saturating_add(size_of_val(&self.cache))
    }

    fn clear_keeping_capacity(&mut self) {
        self.map.clear();
        self.keys0.clear();
        self.keys1.clear();
        self.cache = [(0, 0, 0); TWO_UTF8VIEW_CACHE_SIZE];
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        self.map.clear();
        self.map.shrink_to(num_rows);
        self.keys0.clear();
        self.keys0.shrink_to(num_rows);
        self.keys1.clear();
        self.keys1.shrink_to(num_rows);
        self.cache = [(0, 0, 0); TWO_UTF8VIEW_CACHE_SIZE];
    }

    fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
        let _ = self.keys0.try_reserve(additional);
        let _ = self.keys1.try_reserve(additional);
    }
}

/// Returns `true` when Phase-2 / `SharedRadixAggState` `FastGroupValues`
/// consumes precomputed `u64` hashes via `intern_with_hashes`.
///
/// Returns `false` for optimistic `PackedMultiInt` schemas (which hash packed
/// integers directly and ignore `create_hashes` values) and single-column
/// `Boolean` (which uses a 3-slot direct table), avoiding 8 bytes/row of
/// unused `RadixChunk::hashes` memory on multi-int queries.
#[inline]
fn group_schema_consumes_hashes(schema: &Schema) -> bool {
    if schema.fields().len() == 1
        && matches!(schema.field(0).data_type(), DataType::Boolean)
    {
        return false;
    }
    !PackedMultiIntGroupValues::supported_types_ignoring_nullability(schema)
}

/// Returns `true` when `new_group_values_with_random_state` for `schema`
/// consumes precomputed `u64` hashes via `intern_with_hashes`.
#[inline]
fn distinct_schema_consumes_hashes(schema: &Schema) -> bool {
    if schema.fields().len() == 1
        && matches!(schema.field(0).data_type(), DataType::Boolean)
    {
        return false;
    }
    !PackedMultiIntGroupValues::supported_schema(schema)
}

#[inline]
fn new_radix_partition_store(store_hashes: bool) -> RadixPartitionStore {
    if store_hashes {
        RadixPartitionStore::new_default_with_hashes()
    } else {
        RadixPartitionStore::new_default()
    }
}

enum FastGroupValues {
    TwoUtf8View(Box<InlineTwoUtf8ViewGroupValues>),
    PackedMultiInt(Box<PackedMultiIntGroupValues>),
    Generic(Box<dyn GroupValues>),
}

impl FastGroupValues {
    fn new(group_schema: SchemaRef) -> Result<Self> {
        if group_schema.fields().len() == 2
            && group_schema.field(0).data_type() == &DataType::Utf8View
            && group_schema.field(1).data_type() == &DataType::Utf8View
        {
            return Ok(Self::TwoUtf8View(Box::new(
                InlineTwoUtf8ViewGroupValues::new(group_schema),
            )));
        }
        if PackedMultiIntGroupValues::supported_types_ignoring_nullability(
            group_schema.as_ref(),
        ) {
            return Ok(Self::PackedMultiInt(Box::new(
                PackedMultiIntGroupValues::try_new_optimistic(group_schema)?,
            )));
        }
        Ok(Self::Generic(new_group_values_with_random_state(
            group_schema,
            &GroupClustering::None,
            group_random_state(),
        )?))
    }

    fn len(&self) -> usize {
        match self {
            Self::TwoUtf8View(gv) => gv.keys0.len(),
            Self::PackedMultiInt(gv) => gv.len(),
            Self::Generic(gv) => gv.len(),
        }
    }

    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn size(&self) -> usize {
        match self {
            Self::TwoUtf8View(gv) => gv.size(),
            Self::PackedMultiInt(gv) => gv.size(),
            Self::Generic(gv) => gv.size(),
        }
    }

    fn clear_keeping_capacity(&mut self) {
        match self {
            Self::TwoUtf8View(gv) => gv.clear_keeping_capacity(),
            Self::PackedMultiInt(gv) => gv.clear_keeping_capacity(),
            Self::Generic(gv) => gv.clear_keeping_capacity(),
        }
    }

    fn clear_shrink(&mut self, num_rows: usize) {
        match self {
            Self::TwoUtf8View(gv) => gv.clear_shrink(num_rows),
            Self::PackedMultiInt(gv) => gv.clear_shrink(num_rows),
            Self::Generic(gv) => gv.clear_shrink(num_rows),
        }
    }

    fn reserve(&mut self, additional: usize) {
        match self {
            Self::TwoUtf8View(gv) => gv.reserve(additional),
            Self::PackedMultiInt(gv) => gv.reserve(additional),
            Self::Generic(gv) => gv.reserve(additional),
        }
    }

    fn emit(&mut self, emit_to: EmitTo) -> Result<Vec<ArrayRef>> {
        match self {
            Self::TwoUtf8View(gv) => {
                debug_assert!(matches!(emit_to, EmitTo::All));
                gv.emit_inlined_arrays()
            }
            Self::PackedMultiInt(gv) => gv.emit(emit_to),
            Self::Generic(gv) => gv.emit(emit_to),
        }
    }

    fn emit_with_hashes(
        &mut self,
        emit_to: EmitTo,
        hashes: &mut Vec<u64>,
    ) -> Result<(Vec<ArrayRef>, bool)> {
        match self {
            Self::TwoUtf8View(gv) => {
                debug_assert!(matches!(emit_to, EmitTo::All));
                Ok((gv.emit_inlined_arrays()?, false))
            }
            Self::PackedMultiInt(gv) => Ok((gv.emit(emit_to)?, false)),
            Self::Generic(gv) => gv.emit_with_hashes(emit_to, hashes),
        }
    }

    fn intern(&mut self, cols: &[ArrayRef], groups: &mut Vec<usize>) -> Result<()> {
        self.intern_inner(cols, None, groups)
    }

    fn intern_with_hashes(
        &mut self,
        cols: &[ArrayRef],
        hashes: &[u64],
        groups: &mut Vec<usize>,
    ) -> Result<()> {
        self.intern_inner(cols, Some(hashes), groups)
    }

    fn intern_inner(
        &mut self,
        cols: &[ArrayRef],
        hashes: Option<&[u64]>,
        groups: &mut Vec<usize>,
    ) -> Result<()> {
        match self {
            Self::TwoUtf8View(gv) => {
                let a0 = cols[0]
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected StringViewArray for group key 0"
                        )
                    })?;
                let a1 = cols[1]
                    .as_any()
                    .downcast_ref::<StringViewArray>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected StringViewArray for group key 1"
                        )
                    })?;
                let v0 = a0.views();
                let v1 = a1.views();
                let n = v0.len();
                groups.clear();
                groups.try_reserve(n).map_err(|e| {
                    datafusion_common::exec_datafusion_err!(
                        "Morsel TwoUtf8View index buffer allocation failed: {e}"
                    )
                })?;
                let mut saw_non_inlined = false;
                if a0.null_count() == 0 && a1.null_count() == 0 {
                    for i in 0..n {
                        if let Some(gid) = gv.intern_pair(v0[i], v1[i]) {
                            groups.push(gid);
                        } else {
                            saw_non_inlined = true;
                            break;
                        }
                    }
                } else {
                    let n0 = a0.nulls();
                    let n1 = a1.nulls();
                    for i in 0..n {
                        let k0 = if n0.is_none_or(|m| m.is_valid(i)) {
                            v0[i]
                        } else {
                            NULL_INLINE_VIEW
                        };
                        let k1 = if n1.is_none_or(|m| m.is_valid(i)) {
                            v1[i]
                        } else {
                            NULL_INLINE_VIEW
                        };
                        if let Some(gid) = gv.intern_pair(k0, k1) {
                            groups.push(gid);
                        } else {
                            saw_non_inlined = true;
                            break;
                        }
                    }
                }
                if saw_non_inlined {
                    // Non-inlined string (> 12 bytes) encountered: seamlessly
                    // promote to generic `GroupValues` while preserving all
                    // existing group IDs `0..K`, then re-intern this batch.
                    let mut generic = new_group_values_with_random_state(
                        Arc::clone(&gv.group_schema),
                        &GroupClustering::None,
                        group_random_state(),
                    )?;
                    if !gv.keys0.is_empty() {
                        let existing_cols = gv.emit_inlined_arrays()?;
                        let mut tmp = Vec::new();
                        generic.intern(&existing_cols, &mut tmp)?;
                        debug_assert!(tmp.iter().enumerate().all(|(i, &g)| i == g));
                    }
                    *self = Self::Generic(generic);
                    return self.intern_inner(cols, hashes, groups);
                }
                Ok(())
            }
            Self::PackedMultiInt(gv) => {
                if gv.try_intern_no_nulls(cols, groups)? {
                    return Ok(());
                }
                // Runtime NULL encountered on a nullable multi-int schema:
                // promote seamlessly to generic `GroupValues` while preserving
                // all existing group IDs `0..K`, then re-intern this batch.
                let mut generic = new_group_values_unpacked_with_random_state(
                    Arc::clone(gv.schema()),
                    &GroupClustering::None,
                    group_random_state(),
                )?;
                if !gv.is_empty() {
                    let existing_cols = gv.emit(EmitTo::All)?;
                    let mut tmp = Vec::new();
                    generic.intern(&existing_cols, &mut tmp)?;
                    debug_assert!(tmp.iter().enumerate().all(|(i, &g)| i == g));
                }
                *self = Self::Generic(generic);
                self.intern_inner(cols, hashes, groups)
            }
            Self::Generic(gv) => match hashes {
                Some(h) => gv.intern_with_hashes(cols, h, groups),
                None => gv.intern(cols, groups),
            },
        }
    }
}

pub(super) struct GroupedState {
    group_values: FastGroupValues,
    group_schema: SchemaRef,
    grouping_sets: Option<Arc<GroupingSetSpec>>,
    group_exprs: Vec<ArgEvaluator>,
    rebound_group_exprs: Vec<ArgEvaluator>,
    accumulators: Vec<FastGroupsAccumulator>,
    count_star_idx: Option<usize>,
    aggr_args: Vec<Vec<ArgEvaluator>>,
    rebound_aggr_args: Vec<Vec<ArgEvaluator>>,
    needed_columns: Vec<usize>,
    group_indices: Vec<usize>,
    partial_schema: SchemaRef,
    has_float_keys: bool,
    table_tracked_bytes: usize,
    radix: Option<RadixPartitionStore>,
    radix_ticket: Option<SharedRadixWorkerTicket>,
    shared_radix: Option<Arc<SharedRadixAggState<GroupedRadixMerger>>>,
    worker_id: usize,
    spill: Option<SpillContext>,
    can_raw_bypass: bool,
    rows_since_flush: usize,
    direct_scatter: bool,
    direct_scatter_rows: usize,
    total_direct_scatter_rows: usize,
    preagg_reused_flushes: usize,
    hash_buf: Vec<u64>,
    reservation: MemoryReservation,
}

impl GroupedState {
    #[inline]
    fn is_shared_radix_active(&self) -> bool {
        self.shared_radix.as_ref().is_some_and(|s| s.is_activated())
    }

    #[inline]
    fn should_store_radix_hashes(&self) -> bool {
        group_schema_consumes_hashes(self.group_schema.as_ref())
            && !matches!(self.group_values, FastGroupValues::TwoUtf8View(_))
    }
    fn tracked_bytes(&self) -> usize {
        let gv = self.group_values.size();
        let accs = self
            .accumulators
            .iter()
            .map(FastGroupsAccumulator::size)
            .fold(0usize, usize::saturating_add);
        let indices = self
            .group_indices
            .capacity()
            .saturating_mul(size_of::<usize>());
        gv.saturating_add(accs).saturating_add(indices)
    }

    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.tracked_bytes();
        if bytes > self.table_tracked_bytes {
            self.reservation
                .try_grow(bytes - self.table_tracked_bytes)?;
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
        Ok(())
    }

    fn sync_reservation_unconditional(&mut self) {
        let bytes = self.tracked_bytes();
        if bytes > self.table_tracked_bytes {
            self.reservation.grow(bytes - self.table_tracked_bytes);
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
    }

    fn estimate_batch_delta(&self, num_rows: usize, key_arrays: &[ArrayRef]) -> usize {
        let key_bytes = arrays_memory_size(key_arrays);
        let per_row = 24usize.saturating_add(self.accumulators.len().saturating_mul(24));
        key_bytes.saturating_add(num_rows.saturating_mul(per_row))
    }

    fn check_batch_headroom(&self, est_bytes: usize) -> bool {
        if est_bytes == 0 {
            return true;
        }
        let probe = self.reservation.new_empty();
        probe.try_grow(est_bytes).is_ok()
    }

    fn drain_radix_to_shared(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let Some(store) = self.radix.take() else {
            self.radix_ticket = None;
            return Ok(());
        };
        let Some(shared) = self.shared_radix.clone() else {
            self.radix = Some(store);
            return Ok(());
        };
        // Drop ticket before draining so sibling workers never wait on a worker
        // that is already actively draining its mem_chunks.
        self.radix_ticket = None;
        if self.group_values.is_empty() {
            self.release_preagg_reservation();
        }
        shared.drain_radix_store(
            store,
            self.table_tracked_bytes,
            &self.reservation,
            self.worker_id,
            tx,
        )
    }

    fn release_preagg_reservation(&mut self) {
        self.group_values.clear_shrink(0);
        self.group_indices = Vec::new();
        if self.table_tracked_bytes > 0 {
            self.reservation.shrink(self.table_tracked_bytes);
            self.table_tracked_bytes = 0;
        }
    }

    fn activate_and_flush_to_shared_radix(
        &mut self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        self.direct_scatter = false;
        self.direct_scatter_rows = 0;
        let Some(shared) = self.shared_radix.clone() else {
            return Err(DataFusionError::ResourcesExhausted(
                "GroupedAggregate spilling is disabled".into(),
            ));
        };
        self.radix_ticket = None;
        shared.activate();

        // Drain the L2 table first so its reservation (`self.table_tracked_bytes`)
        // is freed before draining `self.radix` and pushing into `shared`.
        let pending = if !self.group_values.is_empty() {
            let (group_arrays, has_hashes) = self
                .group_values
                .emit_with_hashes(EmitTo::All, &mut self.hash_buf)?;
            if !has_hashes {
                hash_group_columns(
                    &group_arrays,
                    self.has_float_keys,
                    &mut self.hash_buf,
                )?;
            }
            let mut cols = group_arrays;
            for states in
                drain_fast_groups_state(&mut self.accumulators, self.count_star_idx)?
            {
                cols.extend(states);
            }
            let batch = RecordBatch::try_new(Arc::clone(&self.partial_schema), cols)?;
            self.release_preagg_reservation();
            Some(batch)
        } else {
            self.release_preagg_reservation();
            None
        };

        if let Some(store) = self.radix.take() {
            shared.drain_radix_store(
                store,
                self.table_tracked_bytes,
                &self.reservation,
                self.worker_id,
                tx,
            )?;
        }

        if let Some(batch) = pending {
            shared.push_partial_batch(batch, &self.hash_buf, self.worker_id, tx)?;
        }
        Ok(())
    }

    fn flush_to_radix(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        if self.is_shared_radix_active() {
            return self.activate_and_flush_to_shared_radix(tx);
        }
        if self.group_values.is_empty() {
            return Ok(());
        }
        let (group_arrays, has_hashes) = self
            .group_values
            .emit_with_hashes(EmitTo::All, &mut self.hash_buf)?;
        // Clear `group_values` while preserving the hash table allocation across
        // 16K-group flushes when headroom permits (capping only if a single huge
        // batch pushed empty capacity past half the byte flush threshold, or
        // releasing when approaching non-spilling shared-radix pressure).
        self.group_values.clear_keeping_capacity();
        let retained_bytes = self.group_values.size();
        let keep_cap = self
            .shared_radix
            .as_ref()
            .is_none_or(|s| s.allow_keep_preagg_capacity(retained_bytes));
        if !keep_cap {
            self.group_values.clear_shrink(0);
            self.group_indices = Vec::new();
        } else {
            self.preagg_reused_flushes = self.preagg_reused_flushes.saturating_add(1);
            if retained_bytes >= PREAGG_FLUSH_BYTES / 2 {
                self.group_values.clear_shrink(PREAGG_FLUSH_GROUPS);
            }
        }
        if !has_hashes {
            hash_group_columns(&group_arrays, self.has_float_keys, &mut self.hash_buf)?;
        }
        let mut cols = group_arrays;
        for states in
            drain_fast_groups_state(&mut self.accumulators, self.count_star_idx)?
        {
            cols.extend(states);
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.partial_schema), cols)?;
        self.sync_reservation_unconditional();

        let shared = self.shared_radix.as_ref();
        let store_hashes = self.should_store_radix_hashes();
        let radix = self
            .radix
            .get_or_insert_with(|| new_radix_partition_store(store_hashes));
        radix.store_hashes = store_hashes;
        match radix.push_partial_batch_with_fallback(
            batch,
            &self.hash_buf,
            self.table_tracked_bytes,
            &self.reservation,
            self.spill.as_ref(),
            shared.is_some(),
            |incoming| shared.is_some_and(|s| s.should_activate_for_pressure(incoming)),
            || shared.is_some_and(|s| s.is_activated()),
            tx,
        )? {
            PushPartialOutcome::Stored => {
                if let Some(shared) = &self.shared_radix
                    && self.radix_ticket.is_none()
                {
                    self.radix_ticket = Some(shared.register_radix_worker());
                }
                Ok(())
            }
            PushPartialOutcome::NeedsSharedRadix {
                permuted,
                permuted_hashes,
                ranges,
            } => {
                self.direct_scatter = false;
                self.direct_scatter_rows = 0;
                let shared = Arc::clone(
                    self.shared_radix
                        .as_ref()
                        .expect("NeedsSharedRadix requires shared_radix"),
                );
                self.radix_ticket = None;
                shared.activate();
                self.release_preagg_reservation();
                if let Some(store) = self.radix.take() {
                    shared.drain_radix_store(
                        store,
                        0,
                        &self.reservation,
                        self.worker_id,
                        tx,
                    )?;
                }
                shared.push_permuted_batch(
                    permuted,
                    permuted_hashes.as_deref(),
                    &ranges,
                    self.worker_id,
                    tx,
                )
            }
        }
    }

    fn direct_scatter_raw_batch(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        group_arrays: Vec<ArrayRef>,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let num_rows = batch.num_rows();
        hash_group_columns(&group_arrays, self.has_float_keys, &mut self.hash_buf)?;

        let mut cols = Vec::with_capacity(self.partial_schema.fields().len());
        cols.extend(group_arrays);

        let needs_ones = self.count_star_idx.is_some()
            || self
                .accumulators
                .iter()
                .any(|a| matches!(a, FastGroupsAccumulator::CountCol { .. }));
        let ones_col: Option<ArrayRef> =
            needs_ones.then(|| Arc::new(Int64Array::from_value(1, num_rows)) as ArrayRef);

        let args_iter = if rebound {
            &mut self.rebound_aggr_args
        } else {
            &mut self.aggr_args
        };
        for (acc, args) in self.accumulators.iter().zip(args_iter.iter_mut()) {
            acc.convert_raw_to_state(batch, rebound, args, ones_col.as_ref(), &mut cols)?;
        }
        let partial = RecordBatch::try_new(Arc::clone(&self.partial_schema), cols)?;

        let shared = self.shared_radix.as_ref();
        let store_hashes = self.should_store_radix_hashes();
        let radix = self
            .radix
            .get_or_insert_with(|| new_radix_partition_store(store_hashes));
        radix.store_hashes = store_hashes;
        match radix.push_partial_batch_with_fallback(
            partial,
            &self.hash_buf,
            self.table_tracked_bytes,
            &self.reservation,
            self.spill.as_ref(),
            shared.is_some(),
            |incoming| shared.is_some_and(|s| s.should_activate_for_pressure(incoming)),
            || shared.is_some_and(|s| s.is_activated()),
            tx,
        )? {
            PushPartialOutcome::Stored => {
                if let Some(shared) = &self.shared_radix
                    && self.radix_ticket.is_none()
                {
                    self.radix_ticket = Some(shared.register_radix_worker());
                }
                self.direct_scatter_rows =
                    self.direct_scatter_rows.saturating_add(num_rows);
                self.total_direct_scatter_rows =
                    self.total_direct_scatter_rows.saturating_add(num_rows);
                if self.direct_scatter_rows >= DIRECT_SCATTER_REPROBE_ROWS {
                    self.direct_scatter = false;
                    self.direct_scatter_rows = 0;
                }
                Ok(())
            }
            PushPartialOutcome::NeedsSharedRadix {
                permuted,
                permuted_hashes,
                ranges,
            } => {
                self.direct_scatter = false;
                self.direct_scatter_rows = 0;
                let shared = Arc::clone(
                    self.shared_radix
                        .as_ref()
                        .expect("NeedsSharedRadix requires shared_radix"),
                );
                self.radix_ticket = None;
                shared.activate();
                let pending = if !self.group_values.is_empty() {
                    let (existing_keys, has_hashes) = self
                        .group_values
                        .emit_with_hashes(EmitTo::All, &mut self.hash_buf)?;
                    if !has_hashes {
                        hash_group_columns(
                            &existing_keys,
                            self.has_float_keys,
                            &mut self.hash_buf,
                        )?;
                    }
                    let mut p_cols = existing_keys;
                    for states in drain_fast_groups_state(
                        &mut self.accumulators,
                        self.count_star_idx,
                    )? {
                        p_cols.extend(states);
                    }
                    let p_batch =
                        RecordBatch::try_new(Arc::clone(&self.partial_schema), p_cols)?;
                    self.release_preagg_reservation();
                    Some(p_batch)
                } else {
                    self.release_preagg_reservation();
                    None
                };
                if let Some(store) = self.radix.take() {
                    shared.drain_radix_store(
                        store,
                        0,
                        &self.reservation,
                        self.worker_id,
                        tx,
                    )?;
                }
                if let Some(p_batch) = pending {
                    shared.push_partial_batch(
                        p_batch,
                        &self.hash_buf,
                        self.worker_id,
                        tx,
                    )?;
                }
                shared.push_permuted_batch(
                    permuted,
                    permuted_hashes.as_deref(),
                    &ranges,
                    self.worker_id,
                    tx,
                )
            }
        }
    }

    fn spill_on_oom(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let Some(spill_ctx) = self.spill.clone() else {
            return Err(DataFusionError::ResourcesExhausted(
                "GroupedAggregate spilling is disabled".into(),
            ));
        };
        spill_ctx.mark_spilled();
        self.rows_since_flush = 0;
        if !self.group_values.is_empty() {
            self.flush_to_radix(tx)?;
        }
        self.group_values.clear_shrink(0);
        self.group_indices = Vec::new();
        self.sync_reservation_unconditional();
        let store_hashes = self.should_store_radix_hashes();
        let radix = self
            .radix
            .get_or_insert_with(|| new_radix_partition_store(store_hashes));
        radix.spill_all_mem(
            self.table_tracked_bytes,
            &self.reservation,
            &spill_ctx,
            tx,
        )?;
        Ok(())
    }

    fn maybe_flush_preagg(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let len = self.group_values.len();
        let had_radix = self.radix.is_some() || self.is_shared_radix_active();
        let should_flush = if had_radix {
            len >= PREAGG_FLUSH_GROUPS || self.table_tracked_bytes >= PREAGG_FLUSH_BYTES
        } else {
            len >= RADIX_TRANSITION_GROUPS
        };
        if should_flush {
            let rows = self.rows_since_flush.max(1);
            let enable_direct = self.can_raw_bypass
                && self.shared_radix.is_none()
                && had_radix
                && is_low_dedup_ratio(len, rows);
            self.rows_since_flush = 0;
            self.flush_to_radix(tx)?;
            if enable_direct {
                self.direct_scatter = true;
                self.direct_scatter_rows = 0;
                // Release idle pre-agg hash table capacity while bypassing it.
                self.release_preagg_reservation();
            }
        }
        Ok(())
    }

    fn eval_group_exprs(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
    ) -> Result<Vec<ArrayRef>> {
        if rebound {
            self.rebound_group_exprs
                .iter_mut()
                .map(|expr| expr.evaluate(batch))
                .collect()
        } else {
            self.group_exprs
                .iter_mut()
                .map(|expr| expr.evaluate(batch))
                .collect()
        }
    }

    fn ingest_dense_with_group_arrays(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        group_arrays: &[ArrayRef],
    ) -> Result<()> {
        let prev_num_groups = self.group_values.len();
        self.group_values
            .intern(group_arrays, &mut self.group_indices)?;
        let total_num_groups = self.group_values.len();

        let args_iter = if rebound {
            &mut self.rebound_aggr_args
        } else {
            &mut self.aggr_args
        };
        for (acc, args) in self.accumulators.iter_mut().zip(args_iter.iter_mut()) {
            acc.update_dense(
                batch,
                rebound,
                args,
                &self.group_indices,
                prev_num_groups,
                total_num_groups,
            )?;
        }
        Ok(())
    }

    fn ingest_dense_with_pre_eval(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
        group_arrays: &[ArrayRef],
        pre_eval_args: &[Option<Vec<ArrayRef>>],
    ) -> Result<()> {
        let prev_num_groups = self.group_values.len();
        self.group_values
            .intern(group_arrays, &mut self.group_indices)?;
        let total_num_groups = self.group_values.len();

        let args_iter = if rebound {
            &mut self.rebound_aggr_args
        } else {
            &mut self.aggr_args
        };
        for ((acc, args), pre_eval) in self
            .accumulators
            .iter_mut()
            .zip(args_iter.iter_mut())
            .zip(pre_eval_args.iter())
        {
            acc.update_dense_inner(
                batch,
                rebound,
                pre_eval.as_deref(),
                args,
                &self.group_indices,
                prev_num_groups,
                total_num_groups,
            )?;
        }
        Ok(())
    }

    fn build_null_arrays(
        &self,
        spec: &GroupingSetSpec,
        num_rows: usize,
    ) -> Vec<Option<ArrayRef>> {
        spec.col_has_null_mask
            .iter()
            .enumerate()
            .map(|(j, &has_null)| {
                has_null.then(|| {
                    new_null_array(self.group_schema.field(j).data_type(), num_rows)
                })
            })
            .collect()
    }

    fn pre_eval_batch_args(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
    ) -> Result<Vec<Option<Vec<ArrayRef>>>> {
        let args_iter = if rebound {
            &mut self.rebound_aggr_args
        } else {
            &mut self.aggr_args
        };
        self.accumulators
            .iter()
            .zip(args_iter.iter_mut())
            .map(|(acc, args)| acc.pre_eval_args(batch, rebound, args))
            .collect()
    }

    fn init_empty_grouping_sets(
        &mut self,
        spec: &GroupingSetSpec,
        plan: &AggregatePlan,
    ) -> Result<()> {
        if !self.group_values.is_empty() || spec.empty_group_indices.is_empty() {
            return Ok(());
        }
        let n_empty = spec.empty_group_indices.len();
        let n_expr = self.group_exprs.len();
        let mut cols = Vec::with_capacity(n_expr + 1);
        for j in 0..n_expr {
            cols.push(new_null_array(
                self.group_schema.field(j).data_type(),
                n_empty,
            ));
        }
        let ids: Vec<u64> = spec
            .empty_group_indices
            .iter()
            .map(|&idx| spec.grouping_ids[idx])
            .collect();
        cols.push(spec.grouping_id_array_for_values(&ids));
        self.group_values.intern(&cols, &mut self.group_indices)?;
        let total_num_groups = self.group_values.len();
        for (acc, phys_spec) in self.accumulators.iter_mut().zip(&plan.phys_aggrs) {
            acc.init_empty_groups(total_num_groups, phys_spec)?;
        }
        self.update_reservation()
    }

    #[cfg(test)]
    fn ingest_dense_unchecked(
        &mut self,
        batch: &RecordBatch,
        rebound: bool,
    ) -> Result<()> {
        if let Some(spec) = self.grouping_sets.clone() {
            let num_rows = batch.num_rows();
            if num_rows == 0 {
                return Ok(());
            }
            let base_group_arrays = self.eval_group_exprs(batch, rebound)?;
            let null_arrays = self.build_null_arrays(&spec, num_rows);
            let pre_eval_args = self.pre_eval_batch_args(batch, rebound)?;
            let mut key_cols = Vec::with_capacity(base_group_arrays.len() + 1);
            for (g_idx, group_mask) in spec.groups.iter().enumerate() {
                key_cols.clear();
                for (j, &is_null) in group_mask.iter().enumerate() {
                    if is_null {
                        key_cols.push(Arc::clone(
                            null_arrays[j].as_ref().expect("precomputed null array"),
                        ));
                    } else {
                        key_cols.push(Arc::clone(&base_group_arrays[j]));
                    }
                }
                key_cols.push(spec.grouping_id_array(g_idx, num_rows));
                self.ingest_dense_with_pre_eval(
                    batch,
                    rebound,
                    &key_cols,
                    &pre_eval_args,
                )?;
            }
            return Ok(());
        }
        let group_arrays = self.eval_group_exprs(batch, rebound)?;
        self.ingest_dense_with_group_arrays(batch, rebound, &group_arrays)
    }

    #[cfg(test)]
    fn add_view(&mut self, view: &BatchView) -> Result<()> {
        if view.is_all() {
            return self.add_batch(view.batch());
        }
        let compact = view.materialize_columns(&self.needed_columns)?;
        self.ingest_dense_unchecked(&compact, true)?;
        self.update_reservation()
    }

    #[cfg(test)]
    fn add_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.ingest_dense_unchecked(batch, false)?;
        self.update_reservation()
    }

    fn add_view_spillable(
        &mut self,
        view: &BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        let (batch, rebound) = if view.is_all() {
            (view.batch().clone(), false)
        } else {
            (view.materialize_columns(&self.needed_columns)?, true)
        };
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(());
        }

        if self.radix.is_some() && self.is_shared_radix_active() {
            self.activate_and_flush_to_shared_radix(tx)?;
        }

        if let Some(spec) = self.grouping_sets.clone() {
            let base_group_arrays = self.eval_group_exprs(&batch, rebound)?;
            let null_arrays = self.build_null_arrays(&spec, num_rows);
            let pre_eval_args = self.pre_eval_batch_args(&batch, rebound)?;
            let mut key_cols = Vec::with_capacity(base_group_arrays.len() + 1);
            for (g_idx, group_mask) in spec.groups.iter().enumerate() {
                key_cols.clear();
                for (j, &is_null) in group_mask.iter().enumerate() {
                    if is_null {
                        key_cols.push(Arc::clone(
                            null_arrays[j].as_ref().expect("precomputed null array"),
                        ));
                    } else {
                        key_cols.push(Arc::clone(&base_group_arrays[j]));
                    }
                }
                key_cols.push(spec.grouping_id_array(g_idx, num_rows));

                if self.spill.is_some() && !self.group_values.is_empty() {
                    let est = self.estimate_batch_delta(num_rows, &key_cols);
                    if !self.check_batch_headroom(est) {
                        self.spill_on_oom(tx)?;
                    }
                } else if self.is_shared_radix_active()
                    && self.table_tracked_bytes >= 64 * 1024
                {
                    let est = self.estimate_batch_delta(num_rows, &key_cols);
                    if !self.check_batch_headroom(est) {
                        self.flush_to_radix(tx)?;
                    }
                }

                self.ingest_dense_with_pre_eval(
                    &batch,
                    rebound,
                    &key_cols,
                    &pre_eval_args,
                )?;
                if let Err(err) = self.update_reservation() {
                    if matches!(err, DataFusionError::ResourcesExhausted(_)) {
                        if self.spill.is_some() {
                            self.spill_on_oom(tx)?;
                            continue;
                        } else if self.shared_radix.is_some() {
                            self.activate_and_flush_to_shared_radix(tx)?;
                            continue;
                        }
                    }
                    return Err(err);
                }
                self.maybe_flush_preagg(tx)?;
            }
            return Ok(());
        }

        let group_arrays = self.eval_group_exprs(&batch, rebound)?;

        if self.direct_scatter
            && !self.is_shared_radix_active()
            && num_rows >= MIN_DIRECT_SCATTER_ROWS
        {
            return self.direct_scatter_raw_batch(&batch, rebound, group_arrays, tx);
        }

        // If spilling is enabled and we already hold groups, pre-check whether
        // this batch might exceed the pool; flush consistent state first so we
        // stay well within budget.
        if self.spill.is_some() && !self.group_values.is_empty() {
            let est = self.estimate_batch_delta(num_rows, &group_arrays);
            if !self.check_batch_headroom(est) {
                self.spill_on_oom(tx)?;
            }
        } else if self.is_shared_radix_active() && self.table_tracked_bytes >= 64 * 1024 {
            let est = self.estimate_batch_delta(num_rows, &group_arrays);
            if !self.check_batch_headroom(est) {
                self.rows_since_flush = 0;
                self.flush_to_radix(tx)?;
            }
        }

        self.ingest_dense_with_group_arrays(&batch, rebound, &group_arrays)?;
        self.rows_since_flush = self.rows_since_flush.saturating_add(num_rows);
        if let Err(err) = self.update_reservation() {
            if matches!(err, DataFusionError::ResourcesExhausted(_)) {
                if self.spill.is_some() {
                    // Both `group_values` and `accumulators` already include `batch`
                    // and are 100% consistent: spill them cleanly now and verify
                    // minimum headroom.
                    self.spill_on_oom(tx)?;
                    return Ok(());
                } else if self.shared_radix.is_some() {
                    self.rows_since_flush = 0;
                    self.activate_and_flush_to_shared_radix(tx)?;
                    return Ok(());
                }
            }
            return Err(err);
        }
        self.maybe_flush_preagg(tx)
    }

    async fn merge_from(
        &mut self,
        mut other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        self.total_direct_scatter_rows = self
            .total_direct_scatter_rows
            .saturating_add(other.total_direct_scatter_rows);
        self.preagg_reused_flushes = self
            .preagg_reused_flushes
            .saturating_add(other.preagg_reused_flushes);
        if self.radix.is_some()
            || other.radix.is_some()
            || self.is_shared_radix_active()
            || other.is_shared_radix_active()
            || self
                .group_values
                .len()
                .saturating_add(other.group_values.len())
                >= RADIX_TRANSITION_GROUPS
            || (self.shared_radix.is_some()
                && self
                    .table_tracked_bytes
                    .saturating_add(other.table_tracked_bytes)
                    >= PREAGG_FLUSH_BYTES)
        {
            self.flush_to_radix(tx)?;
            other.flush_to_radix(tx)?;
            if tx.is_closed() {
                return Ok(false);
            }
            // Coordinator never inserts into pre-agg again once in radix mode:
            // release both sides' idle pre-agg capacities immediately.
            self.release_preagg_reservation();
            other.release_preagg_reservation();
            if self.is_shared_radix_active() {
                self.drain_radix_to_shared(tx)?;
                other.drain_radix_to_shared(tx)?;
                return Ok(true);
            }
            if let Some(other_radix) = other.radix.take() {
                let store_hashes = self.should_store_radix_hashes();
                let radix = self
                    .radix
                    .get_or_insert_with(|| new_radix_partition_store(store_hashes));
                if self.radix_ticket.is_none()
                    && let Some(shared) = &self.shared_radix
                {
                    self.radix_ticket = Some(shared.register_radix_worker());
                }
                other.radix_ticket = None;
                let transferred = other.reservation.free();
                self.reservation.grow(transferred);
                radix.combine_from(other_radix);
            }
            return Ok(true);
        }

        if other.group_values.is_empty() {
            return Ok(true);
        }
        if self.group_values.is_empty() {
            std::mem::swap(self, &mut other);
            return Ok(true);
        }
        if other.group_values.len() > self.group_values.len() {
            std::mem::swap(self, &mut other);
        }

        // Emit all groups from `other` once in O(N) instead of repeated O(N)
        // `EmitTo::First` shifts, then merge in zero-copy slices so we stay
        // cooperative on cancellation and track peak merge memory accurately.
        let total_other = other.group_values.len();
        let (group_arrays, has_hashes) = other
            .group_values
            .emit_with_hashes(EmitTo::All, &mut other.hash_buf)?;
        let other_hashes = has_hashes.then(|| std::mem::take(&mut other.hash_buf));
        let state_arrays =
            drain_fast_groups_state(&mut other.accumulators, other.count_star_idx)?;
        let emitted_bytes = arrays_memory_size(&group_arrays).saturating_add(
            state_arrays
                .iter()
                .map(|states| arrays_memory_size(states))
                .fold(0usize, usize::saturating_add),
        );
        let emitted_reservation = other.reservation.new_empty();
        drop(other);
        emitted_reservation.try_grow(emitted_bytes)?;

        let cs_full_arr = self
            .count_star_idx
            .map(|cs_idx| Arc::clone(&state_arrays[cs_idx][0]));
        let cs_full_vals = cs_full_arr.as_ref().map(|a| {
            a.as_any()
                .downcast_ref::<Int64Array>()
                .expect("CountStar partial array must be Int64")
                .values()
        });

        let mut offset = 0usize;
        while offset < total_other {
            if tx.is_closed() {
                return Ok(false);
            }
            let len = (total_other - offset).min(MERGE_CHUNK_SIZE);
            let chunk_keys: Vec<ArrayRef> = group_arrays
                .iter()
                .map(|array| array.slice(offset, len))
                .collect();
            let prev_num_groups = self.group_values.len();
            if let Some(ref hashes) = other_hashes {
                self.group_values.intern_with_hashes(
                    &chunk_keys,
                    &hashes[offset..offset + len],
                    &mut self.group_indices,
                )?;
            } else {
                self.group_values
                    .intern(&chunk_keys, &mut self.group_indices)?;
            }
            let total_num_groups = self.group_values.len();
            let cs_chunk = cs_full_vals.map(|vals| &vals[offset..offset + len]);

            for (acc, states) in self.accumulators.iter_mut().zip(&state_arrays) {
                let same_as_cs = cs_full_arr
                    .as_ref()
                    .is_some_and(|cs| states.len() == 1 && Arc::ptr_eq(&states[0], cs));
                let chunk_states: Vec<ArrayRef> = states
                    .iter()
                    .map(|array| array.slice(offset, len))
                    .collect();
                acc.merge_state(
                    &chunk_states,
                    &self.group_indices,
                    prev_num_groups,
                    total_num_groups,
                    cs_chunk,
                    same_as_cs,
                )?;
            }
            self.update_reservation()?;

            offset += len;
            if offset < total_other {
                tokio::task::yield_now().await;
            }
        }
        drop(group_arrays);
        drop(cs_full_arr);
        drop(state_arrays);
        drop(emitted_reservation);
        Ok(true)
    }

    async fn emit(
        mut self,
        schema: &SchemaRef,
        output_plan: &[OutputAggPlan],
        result_operators: &[Operator],
        batch_size: usize,
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<()> {
        if self.group_values.is_empty() || tx.is_closed() {
            return Ok(());
        }
        let mut columns = self.group_values.emit(EmitTo::All)?;
        columns.extend(evaluate_fast_groups(
            &mut self.accumulators,
            self.count_star_idx,
            output_plan,
        )?);
        let batch = RecordBatch::try_new(Arc::clone(schema), columns)?;
        let batch_bytes = batch.get_array_memory_size();
        let batch_reservation = self.reservation.new_empty();
        drop(self);
        batch_reservation.try_grow(batch_bytes)?;
        emit_finalized_batch(batch, result_operators, batch_size, tx, measurement)
            .await?;
        drop(batch_reservation);
        Ok(())
    }
}

enum DirectAggState {
    CountStar(Vec<i64>),
    CountCol {
        col: usize,
        count_star_idx: Option<usize>,
        counts: Vec<i64>,
        null_counts: Option<Vec<i64>>,
    },
    SumInt64 {
        col: usize,
        sums: Vec<i64>,
        has_val: Option<Vec<bool>>,
    },
    SumInt32 {
        col: usize,
        sums: Vec<i64>,
        has_val: Option<Vec<bool>>,
    },
    SumFloat64 {
        col: usize,
        sums: Vec<f64>,
        has_val: Option<Vec<bool>>,
    },
    SumDecimal128 {
        data_type: DataType,
        input: Decimal128Input,
        sums: Vec<i128>,
        has_val: Option<Vec<bool>>,
    },
    AvgFloat64 {
        col: usize,
        sums: Vec<f64>,
        counts: Vec<u64>,
    },
    MinInt64 {
        col: usize,
        vals: Vec<i64>,
        has_val: Vec<bool>,
    },
    MinInt32 {
        col: usize,
        vals: Vec<i32>,
        has_val: Vec<bool>,
    },
    MaxInt64 {
        col: usize,
        vals: Vec<i64>,
        has_val: Vec<bool>,
    },
    MaxInt32 {
        col: usize,
        vals: Vec<i32>,
        has_val: Vec<bool>,
    },
}

impl DirectAggState {
    fn from_spec(spec: &DirectAggSpec) -> Self {
        match spec {
            DirectAggSpec::CountStar => Self::CountStar(Vec::new()),
            DirectAggSpec::CountCol {
                col,
                count_star_idx,
            } => Self::CountCol {
                col: *col,
                count_star_idx: *count_star_idx,
                counts: Vec::new(),
                null_counts: None,
            },
            DirectAggSpec::SumInt64(col) => Self::SumInt64 {
                col: *col,
                sums: Vec::new(),
                has_val: None,
            },
            DirectAggSpec::SumInt32(col) => Self::SumInt32 {
                col: *col,
                sums: Vec::new(),
                has_val: None,
            },
            DirectAggSpec::SumFloat64(col) => Self::SumFloat64 {
                col: *col,
                sums: Vec::new(),
                has_val: None,
            },
            DirectAggSpec::SumDecimal128 { data_type, input } => Self::SumDecimal128 {
                data_type: data_type.clone(),
                input: *input,
                sums: Vec::new(),
                has_val: None,
            },
            DirectAggSpec::AvgFloat64(col) => Self::AvgFloat64 {
                col: *col,
                sums: Vec::new(),
                counts: Vec::new(),
            },
            DirectAggSpec::MinInt64(col) => Self::MinInt64 {
                col: *col,
                vals: Vec::new(),
                has_val: Vec::new(),
            },
            DirectAggSpec::MinInt32(col) => Self::MinInt32 {
                col: *col,
                vals: Vec::new(),
                has_val: Vec::new(),
            },
            DirectAggSpec::MaxInt64(col) => Self::MaxInt64 {
                col: *col,
                vals: Vec::new(),
                has_val: Vec::new(),
            },
            DirectAggSpec::MaxInt32(col) => Self::MaxInt32 {
                col: *col,
                vals: Vec::new(),
                has_val: Vec::new(),
            },
        }
    }

    fn resize(&mut self, num_groups: usize) {
        match self {
            Self::CountStar(c) => c.resize(num_groups, 0),
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    if let Some(nc) = null_counts.as_mut() {
                        nc.resize(num_groups, 0);
                    }
                } else {
                    counts.resize(num_groups, 0);
                }
            }
            Self::SumInt64 { sums, has_val, .. }
            | Self::SumInt32 { sums, has_val, .. } => {
                sums.resize(num_groups, 0);
                if let Some(hv) = has_val.as_mut() {
                    hv.resize(num_groups, false);
                }
            }
            Self::SumDecimal128 { sums, has_val, .. } => {
                sums.resize(num_groups, 0);
                if let Some(hv) = has_val.as_mut() {
                    hv.resize(num_groups, false);
                }
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                sums.resize(num_groups, 0.0);
                if let Some(hv) = has_val.as_mut() {
                    hv.resize(num_groups, false);
                }
            }
            Self::AvgFloat64 { sums, counts, .. } => {
                sums.resize(num_groups, 0.0);
                counts.resize(num_groups, 0);
            }
            Self::MinInt64 { vals, has_val, .. }
            | Self::MaxInt64 { vals, has_val, .. } => {
                vals.resize(num_groups, 0);
                has_val.resize(num_groups, false);
            }
            Self::MinInt32 { vals, has_val, .. }
            | Self::MaxInt32 { vals, has_val, .. } => {
                vals.resize(num_groups, 0);
                has_val.resize(num_groups, false);
            }
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::CountStar(c) => c.capacity().saturating_mul(size_of::<i64>()),
            Self::CountCol {
                counts,
                null_counts,
                ..
            } => counts
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(
                    null_counts
                        .as_ref()
                        .map_or(0, |v| v.capacity().saturating_mul(size_of::<i64>())),
                ),
            Self::SumInt64 { sums, has_val, .. }
            | Self::SumInt32 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::SumDecimal128 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<i128>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::SumFloat64 { sums, has_val, .. } => sums
                .capacity()
                .saturating_mul(size_of::<f64>())
                .saturating_add(has_val.as_ref().map_or(0, Vec::capacity)),
            Self::AvgFloat64 { sums, counts, .. } => sums
                .capacity()
                .saturating_mul(size_of::<f64>())
                .saturating_add(counts.capacity().saturating_mul(size_of::<u64>())),
            Self::MinInt64 { vals, has_val, .. }
            | Self::MaxInt64 { vals, has_val, .. } => vals
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(has_val.capacity()),
            Self::MinInt32 { vals, has_val, .. }
            | Self::MaxInt32 { vals, has_val, .. } => vals
                .capacity()
                .saturating_mul(size_of::<i32>())
                .saturating_add(has_val.capacity()),
        }
    }

    fn update_from_view(
        &mut self,
        view: &BatchView,
        group_indices: &[usize],
        prev_num_groups: usize,
        num_groups: usize,
    ) -> Result<()> {
        let batch = view.batch();
        let selection = view.selection();
        macro_rules! for_each_selected_row {
            ($row:ident, $gid:ident => $body:expr) => {
                match selection {
                    Selection::All => {
                        for ($row, &$gid) in group_indices.iter().enumerate() {
                            $body
                        }
                    }
                    Selection::Mask { bits, .. } => {
                        for ($row, &$gid) in bits.set_indices().zip(group_indices.iter())
                        {
                            $body
                        }
                    }
                    Selection::Indices(indices) => {
                        for (&idx, &$gid) in
                            indices.values().iter().zip(group_indices.iter())
                        {
                            let $row = idx as usize;
                            $body
                        }
                    }
                }
            };
        }

        match self {
            Self::CountStar(counts) => {
                for &gid in group_indices {
                    counts[gid] =
                        counts[gid].checked_add(1).ok_or_else(count_overflow)?;
                }
            }
            Self::CountCol {
                col,
                count_star_idx,
                counts,
                null_counts,
            } => {
                let array = batch.column(*col);
                if count_star_idx.is_some() {
                    if array_has_no_nulls_fast(array) {
                        return Ok(());
                    }
                    if matches!(array.data_type(), DataType::Null) {
                        let nc = null_counts.get_or_insert_with(Vec::new);
                        if nc.len() < num_groups {
                            nc.resize(num_groups, 0);
                        }
                        for &gid in group_indices {
                            nc[gid] =
                                nc[gid].checked_add(1).ok_or_else(count_overflow)?;
                        }
                    } else if let Some(nulls) = array.logical_nulls()
                        && nulls.null_count() > 0
                    {
                        let nc = null_counts.get_or_insert_with(Vec::new);
                        if nc.len() < num_groups {
                            nc.resize(num_groups, 0);
                        }
                        if nulls.null_count() == array.len() {
                            for &gid in group_indices {
                                nc[gid] =
                                    nc[gid].checked_add(1).ok_or_else(count_overflow)?;
                            }
                        } else {
                            for_each_selected_row!(row, gid => {
                                if !nulls.is_valid(row) {
                                    nc[gid] =
                                        nc[gid].checked_add(1).ok_or_else(count_overflow)?;
                                }
                            });
                        }
                    }
                } else if matches!(array.data_type(), DataType::Null) {
                    // Every element of a NullArray is logically NULL.
                } else if array_has_no_nulls_fast(array) {
                    for &gid in group_indices {
                        counts[gid] =
                            counts[gid].checked_add(1).ok_or_else(count_overflow)?;
                    }
                } else if let Some(nulls) = array.logical_nulls() {
                    let null_count = nulls.null_count();
                    if null_count == 0 {
                        for &gid in group_indices {
                            counts[gid] =
                                counts[gid].checked_add(1).ok_or_else(count_overflow)?;
                        }
                    } else if null_count < array.len() {
                        for_each_selected_row!(row, gid => {
                            if nulls.is_valid(row) {
                                counts[gid] =
                                    counts[gid].checked_add(1).ok_or_else(count_overflow)?;
                            }
                        });
                    }
                } else {
                    for &gid in group_indices {
                        counts[gid] =
                            counts[gid].checked_add(1).ok_or_else(count_overflow)?;
                    }
                }
            }
            Self::SumInt64 { col, sums, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 column for SUM"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    if let Some(hv) = has_val.as_mut() {
                        for_each_selected_row!(row, gid => {
                            sums[gid] = sums[gid].wrapping_add(values[row]);
                            hv[gid] = true;
                        });
                    } else {
                        for_each_selected_row!(row, gid => {
                            sums[gid] = sums[gid].wrapping_add(values[row]);
                        });
                    }
                } else {
                    let hv = ensure_has_val(has_val, prev_num_groups, num_groups);
                    if arr.null_count() < arr.len() {
                        let nulls = arr.nulls().unwrap();
                        for_each_selected_row!(row, gid => {
                            if nulls.is_valid(row) {
                                sums[gid] = sums[gid].wrapping_add(values[row]);
                                hv[gid] = true;
                            }
                        });
                    }
                }
            }
            Self::SumInt32 { col, sums, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 column for SUM"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    if let Some(hv) = has_val.as_mut() {
                        for_each_selected_row!(row, gid => {
                            sums[gid] = sums[gid].wrapping_add(values[row] as i64);
                            hv[gid] = true;
                        });
                    } else {
                        for_each_selected_row!(row, gid => {
                            sums[gid] = sums[gid].wrapping_add(values[row] as i64);
                        });
                    }
                } else {
                    let hv = ensure_has_val(has_val, prev_num_groups, num_groups);
                    if arr.null_count() < arr.len() {
                        let nulls = arr.nulls().unwrap();
                        for_each_selected_row!(row, gid => {
                            if nulls.is_valid(row) {
                                sums[gid] = sums[gid].wrapping_add(values[row] as i64);
                                hv[gid] = true;
                            }
                        });
                    }
                }
            }
            Self::SumFloat64 { col, sums, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Float64 column for SUM"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    if let Some(hv) = has_val.as_mut() {
                        for_each_selected_row!(row, gid => {
                            sums[gid] += values[row];
                            hv[gid] = true;
                        });
                    } else {
                        for_each_selected_row!(row, gid => {
                            sums[gid] += values[row];
                        });
                    }
                } else {
                    let hv = ensure_has_val(has_val, prev_num_groups, num_groups);
                    if arr.null_count() < arr.len() {
                        let nulls = arr.nulls().unwrap();
                        for_each_selected_row!(row, gid => {
                            if nulls.is_valid(row) {
                                sums[gid] += values[row];
                                hv[gid] = true;
                            }
                        });
                    }
                }
            }
            Self::SumDecimal128 {
                input,
                sums,
                has_val,
                ..
            } => match *input {
                Decimal128Input::Col(col) => {
                    let arr = batch
                        .column(col)
                        .as_any()
                        .downcast_ref::<Decimal128Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Decimal128 column for SUM"
                            )
                        })?;
                    let values = arr.values();
                    if arr.null_count() == 0 {
                        if let Some(hv) = has_val.as_mut() {
                            for_each_selected_row!(row, gid => {
                                sums[gid] = sums[gid].wrapping_add(values[row]);
                                hv[gid] = true;
                            });
                        } else {
                            for_each_selected_row!(row, gid => {
                                sums[gid] = sums[gid].wrapping_add(values[row]);
                            });
                        }
                    } else {
                        let hv = ensure_has_val(has_val, prev_num_groups, num_groups);
                        if arr.null_count() < arr.len() {
                            let nulls = arr.nulls().unwrap();
                            for_each_selected_row!(row, gid => {
                                if nulls.is_valid(row) {
                                    sums[gid] = sums[gid].wrapping_add(values[row]);
                                    hv[gid] = true;
                                }
                            });
                        }
                    }
                }
                Decimal128Input::MulColCol { a, b }
                | Decimal128Input::MulColAddLit { a, b, .. }
                | Decimal128Input::MulColSubFromLit { a, b, .. }
                | Decimal128Input::MulColSubLit { a, b, .. } => {
                    let arr_a = batch
                        .column(a)
                        .as_any()
                        .downcast_ref::<Decimal128Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Decimal128 column at {a}"
                            )
                        })?;
                    let arr_b = batch
                        .column(b)
                        .as_any()
                        .downcast_ref::<Decimal128Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Decimal128 column at {b}"
                            )
                        })?;
                    let va = arr_a.values();
                    let vb = arr_b.values();
                    if arr_a.null_count() == 0 && arr_b.null_count() == 0 {
                        if let Some(hv) = has_val.as_mut() {
                            for_each_selected_row!(row, gid => {
                                let val = match *input {
                                    Decimal128Input::MulColCol { .. } => {
                                        checked_mul_i128_fast(va[row], vb[row])?
                                    }
                                    Decimal128Input::MulColAddLit { lit, .. } => {
                                        let rhs = checked_add_i128(lit, vb[row])?;
                                        checked_mul_i128_fast(va[row], rhs)?
                                    }
                                    Decimal128Input::MulColSubFromLit { lit, .. } => {
                                        let rhs = checked_sub_i128(lit, vb[row])?;
                                        checked_mul_i128_fast(va[row], rhs)?
                                    }
                                    Decimal128Input::MulColSubLit { lit, .. } => {
                                        let rhs = checked_sub_i128(vb[row], lit)?;
                                        checked_mul_i128_fast(va[row], rhs)?
                                    }
                                    Decimal128Input::Col(_) => unreachable!(),
                                };
                                sums[gid] = sums[gid].wrapping_add(val);
                                hv[gid] = true;
                            });
                        } else {
                            match *input {
                                Decimal128Input::MulColCol { .. } => {
                                    for_each_selected_row!(row, gid => {
                                        let val = checked_mul_i128_fast(va[row], vb[row])?;
                                        sums[gid] = sums[gid].wrapping_add(val);
                                    });
                                }
                                Decimal128Input::MulColAddLit { lit, .. } => {
                                    for_each_selected_row!(row, gid => {
                                        let rhs = checked_add_i128(lit, vb[row])?;
                                        let val = checked_mul_i128_fast(va[row], rhs)?;
                                        sums[gid] = sums[gid].wrapping_add(val);
                                    });
                                }
                                Decimal128Input::MulColSubFromLit { lit, .. } => {
                                    for_each_selected_row!(row, gid => {
                                        let rhs = checked_sub_i128(lit, vb[row])?;
                                        let val = checked_mul_i128_fast(va[row], rhs)?;
                                        sums[gid] = sums[gid].wrapping_add(val);
                                    });
                                }
                                Decimal128Input::MulColSubLit { lit, .. } => {
                                    for_each_selected_row!(row, gid => {
                                        let rhs = checked_sub_i128(vb[row], lit)?;
                                        let val = checked_mul_i128_fast(va[row], rhs)?;
                                        sums[gid] = sums[gid].wrapping_add(val);
                                    });
                                }
                                Decimal128Input::Col(_) => unreachable!(),
                            }
                        }
                    } else {
                        let hv = ensure_has_val(has_val, prev_num_groups, num_groups);
                        if arr_a.null_count() < arr_a.len()
                            && arr_b.null_count() < arr_b.len()
                        {
                            let na = arr_a.nulls();
                            let nb = arr_b.nulls();
                            for_each_selected_row!(row, gid => {
                                if na.is_none_or(|m| m.is_valid(row))
                                    && nb.is_none_or(|m| m.is_valid(row))
                                {
                                    let val = match *input {
                                        Decimal128Input::MulColCol { .. } => {
                                            checked_mul_i128_fast(va[row], vb[row])?
                                        }
                                        Decimal128Input::MulColAddLit { lit, .. } => {
                                            let rhs = checked_add_i128(lit, vb[row])?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::MulColSubFromLit { lit, .. } => {
                                            let rhs = checked_sub_i128(lit, vb[row])?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::MulColSubLit { lit, .. } => {
                                            let rhs = checked_sub_i128(vb[row], lit)?;
                                            checked_mul_i128_fast(va[row], rhs)?
                                        }
                                        Decimal128Input::Col(_) => unreachable!(),
                                    };
                                    sums[gid] = sums[gid].wrapping_add(val);
                                    hv[gid] = true;
                                }
                            });
                        }
                    }
                }
            },
            Self::AvgFloat64 { col, sums, counts } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Float64 column for AVG"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    for_each_selected_row!(row, gid => {
                        sums[gid] += values[row];
                        counts[gid] += 1;
                    });
                } else if arr.null_count() < arr.len() {
                    let nulls = arr.nulls().unwrap();
                    for_each_selected_row!(row, gid => {
                        if nulls.is_valid(row) {
                            sums[gid] += values[row];
                            counts[gid] += 1;
                        }
                    });
                }
            }
            Self::MinInt64 { col, vals, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 column for MIN"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    for_each_selected_row!(row, gid => {
                        let v = values[row];
                        if !has_val[gid] || v < vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    });
                } else if arr.null_count() < arr.len() {
                    let nulls = arr.nulls().unwrap();
                    for_each_selected_row!(row, gid => {
                        if nulls.is_valid(row) {
                            let v = values[row];
                            if !has_val[gid] || v < vals[gid] {
                                vals[gid] = v;
                                has_val[gid] = true;
                            }
                        }
                    });
                }
            }
            Self::MinInt32 { col, vals, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 column for MIN"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    for_each_selected_row!(row, gid => {
                        let v = values[row];
                        if !has_val[gid] || v < vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    });
                } else if arr.null_count() < arr.len() {
                    let nulls = arr.nulls().unwrap();
                    for_each_selected_row!(row, gid => {
                        if nulls.is_valid(row) {
                            let v = values[row];
                            if !has_val[gid] || v < vals[gid] {
                                vals[gid] = v;
                                has_val[gid] = true;
                            }
                        }
                    });
                }
            }
            Self::MaxInt64 { col, vals, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 column for MAX"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    for_each_selected_row!(row, gid => {
                        let v = values[row];
                        if !has_val[gid] || v > vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    });
                } else if arr.null_count() < arr.len() {
                    let nulls = arr.nulls().unwrap();
                    for_each_selected_row!(row, gid => {
                        if nulls.is_valid(row) {
                            let v = values[row];
                            if !has_val[gid] || v > vals[gid] {
                                vals[gid] = v;
                                has_val[gid] = true;
                            }
                        }
                    });
                }
            }
            Self::MaxInt32 { col, vals, has_val } => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 column for MAX"
                        )
                    })?;
                let values = arr.values();
                if arr.null_count() == 0 {
                    for_each_selected_row!(row, gid => {
                        let v = values[row];
                        if !has_val[gid] || v > vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    });
                } else if arr.null_count() < arr.len() {
                    let nulls = arr.nulls().unwrap();
                    for_each_selected_row!(row, gid => {
                        if nulls.is_valid(row) {
                            let v = values[row];
                            if !has_val[gid] || v > vals[gid] {
                                vals[gid] = v;
                                has_val[gid] = true;
                            }
                        }
                    });
                }
            }
        }
        Ok(())
    }

    fn merge_group(
        &mut self,
        dst_gid: usize,
        src: &Self,
        src_gid: usize,
        prev_num_groups: usize,
        num_groups: usize,
    ) -> Result<()> {
        match (self, src) {
            (Self::CountStar(dst), Self::CountStar(s)) => {
                dst[dst_gid] = dst[dst_gid]
                    .checked_add(s[src_gid])
                    .ok_or_else(count_overflow)?;
            }
            (
                Self::CountCol {
                    count_star_idx,
                    counts: dst,
                    null_counts: dst_nc,
                    ..
                },
                Self::CountCol {
                    counts: s,
                    null_counts: src_nc,
                    ..
                },
            ) => {
                if count_star_idx.is_some() {
                    if let Some(s_nc) = src_nc {
                        let delta = s_nc.get(src_gid).copied().unwrap_or(0);
                        if delta != 0 {
                            let d_nc = dst_nc.get_or_insert_with(Vec::new);
                            if d_nc.len() < num_groups {
                                d_nc.resize(num_groups, 0);
                            }
                            d_nc[dst_gid] = d_nc[dst_gid]
                                .checked_add(delta)
                                .ok_or_else(count_overflow)?;
                        }
                    }
                } else {
                    dst[dst_gid] = dst[dst_gid]
                        .checked_add(s[src_gid])
                        .ok_or_else(count_overflow)?;
                }
            }
            (
                Self::SumInt64 {
                    sums: ds,
                    has_val: dh,
                    ..
                },
                Self::SumInt64 {
                    sums: ss,
                    has_val: sh,
                    ..
                },
            )
            | (
                Self::SumInt32 {
                    sums: ds,
                    has_val: dh,
                    ..
                },
                Self::SumInt32 {
                    sums: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                let src_has = sh.as_ref().is_none_or(|v| v[src_gid]);
                if src_has {
                    ds[dst_gid] = ds[dst_gid].wrapping_add(ss[src_gid]);
                    if let Some(hv) = dh.as_mut() {
                        hv[dst_gid] = true;
                    }
                } else if dh.is_none() && dst_gid >= prev_num_groups {
                    let _ = ensure_has_val(dh, prev_num_groups, num_groups);
                }
            }
            (
                Self::SumDecimal128 {
                    sums: ds,
                    has_val: dh,
                    ..
                },
                Self::SumDecimal128 {
                    sums: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                let src_has = sh.as_ref().is_none_or(|v| v[src_gid]);
                if src_has {
                    ds[dst_gid] = ds[dst_gid].wrapping_add(ss[src_gid]);
                    if let Some(hv) = dh.as_mut() {
                        hv[dst_gid] = true;
                    }
                } else if dh.is_none() && dst_gid >= prev_num_groups {
                    let _ = ensure_has_val(dh, prev_num_groups, num_groups);
                }
            }
            (
                Self::SumFloat64 {
                    sums: ds,
                    has_val: dh,
                    ..
                },
                Self::SumFloat64 {
                    sums: ss,
                    has_val: sh,
                    ..
                },
            ) => {
                let src_has = sh.as_ref().is_none_or(|v| v[src_gid]);
                if src_has {
                    ds[dst_gid] += ss[src_gid];
                    if let Some(hv) = dh.as_mut() {
                        hv[dst_gid] = true;
                    }
                } else if dh.is_none() && dst_gid >= prev_num_groups {
                    let _ = ensure_has_val(dh, prev_num_groups, num_groups);
                }
            }
            (
                Self::AvgFloat64 {
                    sums: ds,
                    counts: dc,
                    ..
                },
                Self::AvgFloat64 {
                    sums: ss,
                    counts: sc,
                    ..
                },
            ) => {
                if sc[src_gid] > 0 {
                    ds[dst_gid] += ss[src_gid];
                    dc[dst_gid] += sc[src_gid];
                }
            }
            (
                Self::MinInt64 {
                    vals: dv,
                    has_val: dh,
                    ..
                },
                Self::MinInt64 {
                    vals: sv,
                    has_val: sh,
                    ..
                },
            ) => {
                if sh[src_gid] && (!dh[dst_gid] || sv[src_gid] < dv[dst_gid]) {
                    dv[dst_gid] = sv[src_gid];
                    dh[dst_gid] = true;
                }
            }
            (
                Self::MinInt32 {
                    vals: dv,
                    has_val: dh,
                    ..
                },
                Self::MinInt32 {
                    vals: sv,
                    has_val: sh,
                    ..
                },
            ) => {
                if sh[src_gid] && (!dh[dst_gid] || sv[src_gid] < dv[dst_gid]) {
                    dv[dst_gid] = sv[src_gid];
                    dh[dst_gid] = true;
                }
            }
            (
                Self::MaxInt64 {
                    vals: dv,
                    has_val: dh,
                    ..
                },
                Self::MaxInt64 {
                    vals: sv,
                    has_val: sh,
                    ..
                },
            ) => {
                if sh[src_gid] && (!dh[dst_gid] || sv[src_gid] > dv[dst_gid]) {
                    dv[dst_gid] = sv[src_gid];
                    dh[dst_gid] = true;
                }
            }
            (
                Self::MaxInt32 {
                    vals: dv,
                    has_val: dh,
                    ..
                },
                Self::MaxInt32 {
                    vals: sv,
                    has_val: sh,
                    ..
                },
            ) => {
                if sh[src_gid] && (!dh[dst_gid] || sv[src_gid] > dv[dst_gid]) {
                    dv[dst_gid] = sv[src_gid];
                    dh[dst_gid] = true;
                }
            }
            _ => return internal_err!("DirectGroupedState accumulator mismatch"),
        }
        Ok(())
    }

    fn drain_to_partial_arrays(
        &mut self,
        cs_arr: Option<&Arc<Int64Array>>,
        out: &mut Vec<ArrayRef>,
    ) -> Result<()> {
        match self {
            Self::CountStar(c) => {
                let vals = std::mem::take(c);
                out.push(Arc::new(Int64Array::from(vals)));
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    let cs = cs_arr.ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Missing CountStar array in DirectAggState drain"
                        )
                    })?;
                    let Some(nc) = null_counts.take() else {
                        out.push(Arc::clone(cs) as ArrayRef);
                        return Ok(());
                    };
                    let vals: Vec<i64> = cs
                        .values()
                        .iter()
                        .enumerate()
                        .map(|(i, &total)| total - nc.get(i).copied().unwrap_or(0))
                        .collect();
                    out.push(Arc::new(Int64Array::from(vals)));
                } else {
                    let vals = std::mem::take(counts);
                    out.push(Arc::new(Int64Array::from(vals)));
                }
            }
            Self::SumInt64 { sums, has_val, .. }
            | Self::SumInt32 { sums, has_val, .. } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                out.push(Arc::new(Int64Array::new(vals.into(), nulls)));
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                out.push(Arc::new(Float64Array::new(vals.into(), nulls)));
            }
            Self::SumDecimal128 {
                data_type,
                sums,
                has_val,
                ..
            } => {
                let vals = std::mem::take(sums);
                let nulls = build_null_buffer_from_has_val(has_val.take());
                let (p, s) = match data_type {
                    DataType::Decimal128(p, s) => (*p, *s),
                    _ => return internal_err!("Expected Decimal128 type"),
                };
                out.push(Arc::new(
                    Decimal128Array::new(vals.into(), nulls)
                        .with_precision_and_scale(p, s)?,
                ));
            }
            Self::AvgFloat64 { sums, counts, .. } => {
                let s = std::mem::take(sums);
                let c = std::mem::take(counts);
                out.push(Arc::new(Float64Array::from(s)));
                out.push(Arc::new(UInt64Array::from(c)));
            }
            Self::MinInt64 { vals, has_val, .. }
            | Self::MaxInt64 { vals, has_val, .. } => {
                let v = std::mem::take(vals);
                let hv = std::mem::take(has_val);
                let mut nulls = NullBufferBuilder::new(hv.len());
                for b in hv {
                    nulls.append(b);
                }
                out.push(Arc::new(Int64Array::new(v.into(), nulls.finish())));
            }
            Self::MinInt32 { vals, has_val, .. }
            | Self::MaxInt32 { vals, has_val, .. } => {
                let v = std::mem::take(vals);
                let hv = std::mem::take(has_val);
                let mut nulls = NullBufferBuilder::new(hv.len());
                for b in hv {
                    nulls.append(b);
                }
                out.push(Arc::new(Int32Array::new(v.into(), nulls.finish())));
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn merge_partial_columns_slice(
        &mut self,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
        col_offset: &mut usize,
        group_indices: &[usize],
        prev_num_groups: usize,
        num_groups: usize,
        cs_col: Option<&ArrayRef>,
    ) -> Result<()> {
        let end = offset + len;
        let full = offset == 0 && len == batch.num_rows();
        match self {
            Self::CountStar(counts) => {
                let arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 partial count column"
                        )
                    })?;
                *col_offset += 1;
                for (&c, &gid) in
                    arr.values()[offset..end].iter().zip(group_indices.iter())
                {
                    counts[gid] =
                        counts[gid].checked_add(c).ok_or_else(count_overflow)?;
                }
            }
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                let col_ref = batch.column(*col_offset);
                *col_offset += 1;
                if count_star_idx.is_some() {
                    if let Some(cs_ref) = cs_col
                        && Arc::ptr_eq(col_ref, cs_ref)
                    {
                        return Ok(());
                    }
                    let cs = &cs_col
                        .and_then(|c| c.as_any().downcast_ref::<Int64Array>())
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Missing CountStar partial column in DirectAggState merge"
                            )
                        })?
                        .values()[offset..end];
                    let cc = &col_ref
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial count column"
                            )
                        })?
                        .values()[offset..end];
                    for ((&cs_v, &cc_v), &gid) in
                        cs.iter().zip(cc.iter()).zip(group_indices.iter())
                    {
                        let diff = cs_v - cc_v;
                        if diff != 0 {
                            let nc = null_counts.get_or_insert_with(Vec::new);
                            if nc.len() < num_groups {
                                nc.resize(num_groups, 0);
                            }
                            nc[gid] =
                                nc[gid].checked_add(diff).ok_or_else(count_overflow)?;
                        }
                    }
                } else {
                    let arr = col_ref.as_any().downcast_ref::<Int64Array>().ok_or_else(
                        || {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial count column"
                            )
                        },
                    )?;
                    for (&c, &gid) in
                        arr.values()[offset..end].iter().zip(group_indices.iter())
                    {
                        counts[gid] =
                            counts[gid].checked_add(c).ok_or_else(count_overflow)?;
                    }
                }
            }
            Self::SumInt64 { sums, has_val, .. }
            | Self::SumInt32 { sums, has_val, .. } => {
                let col_ref = batch.column(*col_offset);
                *col_offset += 1;
                let sliced;
                let arr_ref = if full {
                    col_ref
                } else {
                    sliced = col_ref.slice(offset, len);
                    &sliced
                };
                let arr =
                    arr_ref
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Int64 partial sum column"
                            )
                        })?;
                update_sum_int64_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    num_groups,
                    sums,
                    has_val,
                );
            }
            Self::SumDecimal128 { sums, has_val, .. } => {
                let col_ref = batch.column(*col_offset);
                *col_offset += 1;
                let sliced;
                let arr_ref = if full {
                    col_ref
                } else {
                    sliced = col_ref.slice(offset, len);
                    &sliced
                };
                let arr = arr_ref
                    .as_any()
                    .downcast_ref::<Decimal128Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Decimal128 partial sum column"
                        )
                    })?;
                update_sum_decimal128_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    num_groups,
                    sums,
                    has_val,
                );
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                let col_ref = batch.column(*col_offset);
                *col_offset += 1;
                let sliced;
                let arr_ref = if full {
                    col_ref
                } else {
                    sliced = col_ref.slice(offset, len);
                    &sliced
                };
                let arr =
                    arr_ref
                        .as_any()
                        .downcast_ref::<Float64Array>()
                        .ok_or_else(|| {
                            datafusion_common::internal_datafusion_err!(
                                "Expected Float64 partial sum column"
                            )
                        })?;
                update_sum_float64_array(
                    arr,
                    group_indices,
                    prev_num_groups,
                    num_groups,
                    sums,
                    has_val,
                );
            }
            Self::AvgFloat64 { sums, counts, .. } => {
                let s_arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Float64 partial avg sum column"
                        )
                    })?;
                let c_arr = batch
                    .column(*col_offset + 1)
                    .as_any()
                    .downcast_ref::<UInt64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected UInt64 partial avg count column"
                        )
                    })?;
                *col_offset += 2;
                for ((&s, &c), &gid) in s_arr.values()[offset..end]
                    .iter()
                    .zip(c_arr.values()[offset..end].iter())
                    .zip(group_indices.iter())
                {
                    sums[gid] += s;
                    counts[gid] += c;
                }
            }
            Self::MinInt64 { vals, has_val, .. } => {
                let arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 partial min column"
                        )
                    })?;
                *col_offset += 1;
                let src = &arr.values()[offset..end];
                if arr.null_count() == 0 {
                    for (&v, &gid) in src.iter().zip(group_indices.iter()) {
                        if !has_val[gid] || v < vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                } else {
                    let nulls = arr.nulls().unwrap();
                    for (i, (&v, &gid)) in
                        src.iter().zip(group_indices.iter()).enumerate()
                    {
                        if nulls.is_valid(offset + i) && (!has_val[gid] || v < vals[gid])
                        {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                }
            }
            Self::MinInt32 { vals, has_val, .. } => {
                let arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 partial min column"
                        )
                    })?;
                *col_offset += 1;
                let src = &arr.values()[offset..end];
                if arr.null_count() == 0 {
                    for (&v, &gid) in src.iter().zip(group_indices.iter()) {
                        if !has_val[gid] || v < vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                } else {
                    let nulls = arr.nulls().unwrap();
                    for (i, (&v, &gid)) in
                        src.iter().zip(group_indices.iter()).enumerate()
                    {
                        if nulls.is_valid(offset + i) && (!has_val[gid] || v < vals[gid])
                        {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                }
            }
            Self::MaxInt64 { vals, has_val, .. } => {
                let arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Int64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int64 partial max column"
                        )
                    })?;
                *col_offset += 1;
                let src = &arr.values()[offset..end];
                if arr.null_count() == 0 {
                    for (&v, &gid) in src.iter().zip(group_indices.iter()) {
                        if !has_val[gid] || v > vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                } else {
                    let nulls = arr.nulls().unwrap();
                    for (i, (&v, &gid)) in
                        src.iter().zip(group_indices.iter()).enumerate()
                    {
                        if nulls.is_valid(offset + i) && (!has_val[gid] || v > vals[gid])
                        {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                }
            }
            Self::MaxInt32 { vals, has_val, .. } => {
                let arr = batch
                    .column(*col_offset)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 partial max column"
                        )
                    })?;
                *col_offset += 1;
                let src = &arr.values()[offset..end];
                if arr.null_count() == 0 {
                    for (&v, &gid) in src.iter().zip(group_indices.iter()) {
                        if !has_val[gid] || v > vals[gid] {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                } else {
                    let nulls = arr.nulls().unwrap();
                    for (i, (&v, &gid)) in
                        src.iter().zip(group_indices.iter()).enumerate()
                    {
                        if nulls.is_valid(offset + i) && (!has_val[gid] || v > vals[gid])
                        {
                            vals[gid] = v;
                            has_val[gid] = true;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn evaluate_range(
        &self,
        start: usize,
        len: usize,
        cs_arr: Option<&Arc<Int64Array>>,
    ) -> Result<ArrayRef> {
        let end = start + len;
        Ok(match self {
            Self::CountStar(c) => Arc::new(Int64Array::from(c[start..end].to_vec())),
            Self::CountCol {
                count_star_idx,
                counts,
                null_counts,
                ..
            } => {
                if count_star_idx.is_some() {
                    let cs = cs_arr.ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Missing CountStar array in DirectAggState evaluate_range"
                        )
                    })?;
                    let Some(nc) = null_counts else {
                        return Ok(Arc::clone(cs) as ArrayRef);
                    };
                    let vals: Vec<i64> = cs
                        .values()
                        .iter()
                        .enumerate()
                        .map(|(i, &total)| {
                            total - nc.get(start + i).copied().unwrap_or(0)
                        })
                        .collect();
                    Arc::new(Int64Array::from(vals))
                } else {
                    Arc::new(Int64Array::from(counts[start..end].to_vec()))
                }
            }
            Self::SumInt64 { sums, has_val, .. }
            | Self::SumInt32 { sums, has_val, .. } => {
                let nulls = has_val.as_ref().and_then(|hv| {
                    let mut b = NullBufferBuilder::new(len);
                    for &v in &hv[start..end] {
                        b.append(v);
                    }
                    b.finish()
                });
                Arc::new(Int64Array::new(sums[start..end].to_vec().into(), nulls))
            }
            Self::SumFloat64 { sums, has_val, .. } => {
                let nulls = has_val.as_ref().and_then(|hv| {
                    let mut b = NullBufferBuilder::new(len);
                    for &v in &hv[start..end] {
                        b.append(v);
                    }
                    b.finish()
                });
                Arc::new(Float64Array::new(sums[start..end].to_vec().into(), nulls))
            }
            Self::SumDecimal128 {
                data_type,
                sums,
                has_val,
                ..
            } => {
                let nulls = has_val.as_ref().and_then(|hv| {
                    let mut b = NullBufferBuilder::new(len);
                    for &v in &hv[start..end] {
                        b.append(v);
                    }
                    b.finish()
                });
                let (p, s) = match data_type {
                    DataType::Decimal128(p, s) => (*p, *s),
                    _ => return internal_err!("Expected Decimal128 type"),
                };
                Arc::new(
                    Decimal128Array::new(sums[start..end].to_vec().into(), nulls)
                        .with_precision_and_scale(p, s)?,
                )
            }
            Self::AvgFloat64 { sums, counts, .. } => {
                let mut vals = Vec::with_capacity(len);
                let mut nulls = NullBufferBuilder::new(len);
                for i in start..end {
                    if counts[i] > 0 {
                        vals.push(sums[i] / counts[i] as f64);
                        nulls.append_non_null();
                    } else {
                        vals.push(0.0);
                        nulls.append_null();
                    }
                }
                Arc::new(Float64Array::new(vals.into(), nulls.finish()))
            }
            Self::MinInt64 { vals, has_val, .. }
            | Self::MaxInt64 { vals, has_val, .. } => {
                let mut nulls = NullBufferBuilder::new(len);
                for &v in &has_val[start..end] {
                    nulls.append(v);
                }
                Arc::new(Int64Array::new(
                    vals[start..end].to_vec().into(),
                    nulls.finish(),
                ))
            }
            Self::MinInt32 { vals, has_val, .. }
            | Self::MaxInt32 { vals, has_val, .. } => {
                let mut nulls = NullBufferBuilder::new(len);
                for &v in &has_val[start..end] {
                    nulls.append(v);
                }
                Arc::new(Int32Array::new(
                    vals[start..end].to_vec().into(),
                    nulls.finish(),
                ))
            }
        })
    }
}

fn build_direct_raw_partial_batch(
    view: &BatchView,
    spec: &DirectGroupedSpec,
    partial_schema: &SchemaRef,
) -> Result<RecordBatch> {
    let batch = if view.is_all() {
        view.batch().clone()
    } else {
        view.clone().materialize()?
    };
    let n = batch.num_rows();
    let mut cols: Vec<ArrayRef> = Vec::with_capacity(partial_schema.fields().len());
    cols.push(Arc::clone(batch.column(spec.key_index)));
    let ones_col: Option<ArrayRef> = spec
        .count_star_idx
        .map(|_| Arc::new(Int64Array::from(vec![1i64; n])) as ArrayRef);
    for agg in &spec.aggs {
        match agg {
            DirectAggSpec::CountStar => {
                cols.push(Arc::clone(ones_col.as_ref().unwrap()));
            }
            DirectAggSpec::CountCol { col, .. } => {
                let arr = batch.column(*col);
                if matches!(arr.data_type(), DataType::Null) {
                    cols.push(Arc::new(Int64Array::from(vec![0i64; n])));
                } else if array_has_no_nulls_fast(arr) {
                    if let Some(ones) = &ones_col {
                        cols.push(Arc::clone(ones));
                    } else {
                        cols.push(Arc::new(Int64Array::from(vec![1i64; n])));
                    }
                } else if let Some(nulls) = arr.logical_nulls() {
                    if nulls.null_count() == 0 {
                        if let Some(ones) = &ones_col {
                            cols.push(Arc::clone(ones));
                        } else {
                            cols.push(Arc::new(Int64Array::from(vec![1i64; n])));
                        }
                    } else {
                        let counts: Vec<i64> =
                            (0..n).map(|i| i64::from(nulls.is_valid(i))).collect();
                        cols.push(Arc::new(Int64Array::from(counts)));
                    }
                } else if let Some(ones) = &ones_col {
                    cols.push(Arc::clone(ones));
                } else {
                    cols.push(Arc::new(Int64Array::from(vec![1i64; n])));
                }
            }
            DirectAggSpec::SumInt64(col)
            | DirectAggSpec::MinInt64(col)
            | DirectAggSpec::MaxInt64(col)
            | DirectAggSpec::SumFloat64(col)
            | DirectAggSpec::MinInt32(col)
            | DirectAggSpec::MaxInt32(col) => {
                cols.push(Arc::clone(batch.column(*col)));
            }
            DirectAggSpec::SumInt32(col) => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Int32Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Int32 column for SUM"
                        )
                    })?;
                let vals: Vec<i64> = arr.values().iter().map(|&v| v as i64).collect();
                cols.push(Arc::new(Int64Array::new(vals.into(), arr.nulls().cloned())));
            }
            DirectAggSpec::SumDecimal128 { data_type, input } => {
                cols.push(input.eval_to_array(&batch, data_type)?);
            }
            DirectAggSpec::AvgFloat64(col) => {
                let arr = batch
                    .column(*col)
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .ok_or_else(|| {
                        datafusion_common::internal_datafusion_err!(
                            "Expected Float64 column for AVG"
                        )
                    })?;
                if arr.null_count() == 0 {
                    cols.push(Arc::new(Float64Array::from(arr.values().to_vec())));
                    cols.push(Arc::new(UInt64Array::from(vec![1u64; n])));
                } else {
                    let nulls = arr.nulls().unwrap();
                    let mut sums = Vec::with_capacity(n);
                    let mut counts = Vec::with_capacity(n);
                    for (i, &v) in arr.values().iter().enumerate() {
                        if nulls.is_valid(i) {
                            sums.push(v);
                            counts.push(1u64);
                        } else {
                            sums.push(0.0);
                            counts.push(0u64);
                        }
                    }
                    cols.push(Arc::new(Float64Array::from(sums)));
                    cols.push(Arc::new(UInt64Array::from(counts)));
                }
            }
        }
    }
    Ok(RecordBatch::try_new(Arc::clone(partial_schema), cols)?)
}

struct DirectIntGroupMap<T: ArrowPrimitiveType>
where
    T::Native: Eq + Hash + IntKeyHash,
{
    key_index: usize,
    map: HashMap<T::Native, usize>,
    null_gid: Option<usize>,
    keys: Vec<Option<T::Native>>,
    aggs: Vec<DirectAggState>,
    output_plan: Vec<OutputAggPlan>,
    count_star_idx: Option<usize>,
    group_indices: Vec<usize>,
    table_tracked_bytes: usize,
    reservation: MemoryReservation,
}

impl<T: ArrowPrimitiveType> DirectIntGroupMap<T>
where
    T::Native: Eq + Hash + IntKeyHash,
{
    fn new_with_capacity(
        spec: &DirectGroupedSpec,
        reservation: MemoryReservation,
        estimated_groups: usize,
    ) -> (Self, bool) {
        if estimated_groups == 0 {
            return (
                Self {
                    key_index: spec.key_index,
                    map: HashMap::new(),
                    null_gid: None,
                    keys: Vec::new(),
                    aggs: spec.aggs.iter().map(DirectAggState::from_spec).collect(),
                    output_plan: spec.output_plan.clone(),
                    count_star_idx: spec.count_star_idx,
                    group_indices: Vec::new(),
                    table_tracked_bytes: 0,
                    reservation,
                },
                false,
            );
        }
        let est_bytes = estimated_groups
            .next_power_of_two()
            .saturating_mul(size_of::<(T::Native, usize)>().saturating_add(2))
            .saturating_add(
                estimated_groups.saturating_mul(size_of::<Option<T::Native>>()),
            );
        if reservation.try_grow(est_bytes).is_err() {
            return Self::new_with_capacity(spec, reservation, 0);
        }
        reservation.shrink(est_bytes);
        let map = HashMap::with_capacity(estimated_groups);
        let keys = Vec::with_capacity(estimated_groups);
        let mut s = Self {
            key_index: spec.key_index,
            map,
            null_gid: None,
            keys,
            aggs: spec.aggs.iter().map(DirectAggState::from_spec).collect(),
            output_plan: spec.output_plan.clone(),
            count_star_idx: spec.count_star_idx,
            group_indices: Vec::new(),
            table_tracked_bytes: 0,
            reservation,
        };
        let presized = if s.update_reservation().is_err() {
            s.map = HashMap::new();
            s.keys = Vec::new();
            s.table_tracked_bytes = 0;
            false
        } else {
            s.map.capacity() >= estimated_groups
        };
        (s, presized)
    }

    fn release_capacity(&mut self) {
        self.map = HashMap::new();
        self.keys = Vec::new();
        self.null_gid = None;
        self.group_indices = Vec::new();
        if self.table_tracked_bytes > 0 {
            self.reservation.shrink(self.table_tracked_bytes);
            self.table_tracked_bytes = 0;
        }
    }

    fn tracked_bytes(&self) -> usize {
        let map_bytes = self.map.allocation_size();
        let keys_bytes = self
            .keys
            .capacity()
            .saturating_mul(size_of::<Option<T::Native>>());
        let aggs_bytes = self
            .aggs
            .iter()
            .map(DirectAggState::memory_bytes)
            .fold(0usize, usize::saturating_add);
        let idx_bytes = self
            .group_indices
            .capacity()
            .saturating_mul(size_of::<usize>());
        map_bytes
            .saturating_add(keys_bytes)
            .saturating_add(aggs_bytes)
            .saturating_add(idx_bytes)
    }

    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.tracked_bytes();
        if bytes > self.table_tracked_bytes {
            self.reservation
                .try_grow(bytes - self.table_tracked_bytes)?;
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
        Ok(())
    }

    fn sync_reservation_unconditional(&mut self) {
        let bytes = self.tracked_bytes();
        if bytes > self.table_tracked_bytes {
            self.reservation.grow(bytes - self.table_tracked_bytes);
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
    }

    fn drain_to_partial_batch_inner(
        &mut self,
        partial_schema: &SchemaRef,
        keep_capacity: bool,
    ) -> Result<(RecordBatch, Vec<u64>)> {
        let total = self.keys.len();
        let mut key_vals = Vec::with_capacity(total);
        let mut hashes = Vec::with_capacity(total);
        let mut key_nulls = NullBufferBuilder::new(total);
        for key in self.keys.drain(..) {
            match key {
                Some(k) => {
                    key_vals.push(k);
                    hashes.push(k.hash_group_key());
                    key_nulls.append_non_null();
                }
                None => {
                    key_vals.push(T::Native::default());
                    hashes.push(NULL_GROUP_HASH);
                    key_nulls.append_null();
                }
            }
        }
        if keep_capacity {
            self.map.clear();
            if self.map.allocation_size() >= PREAGG_FLUSH_BYTES / 2 {
                self.map.shrink_to(PREAGG_FLUSH_GROUPS);
                self.keys.shrink_to(PREAGG_FLUSH_GROUPS);
            }
        } else {
            self.map = HashMap::new();
            self.keys = Vec::new();
            self.group_indices = Vec::new();
        }
        self.null_gid = None;
        let cs_arr: Option<Arc<Int64Array>> = if let Some(cs_idx) = self.count_star_idx {
            let DirectAggState::CountStar(c) = &mut self.aggs[cs_idx] else {
                return internal_err!("Expected CountStar at count_star_idx");
            };
            Some(Arc::new(Int64Array::from(std::mem::take(c))))
        } else {
            None
        };
        let mut cols = Vec::with_capacity(partial_schema.fields().len());
        cols.push(Arc::new(PrimitiveArray::<T>::new(
            key_vals.into(),
            key_nulls.finish(),
        )) as ArrayRef);
        for (idx, agg) in self.aggs.iter_mut().enumerate() {
            if Some(idx) == self.count_star_idx {
                cols.push(Arc::clone(cs_arr.as_ref().unwrap()) as ArrayRef);
            } else {
                agg.drain_to_partial_arrays(cs_arr.as_ref(), &mut cols)?;
            }
        }
        self.sync_reservation_unconditional();
        let batch = RecordBatch::try_new(Arc::clone(partial_schema), cols)?;
        Ok((batch, hashes))
    }

    fn drain_to_partial_batch(
        &mut self,
        partial_schema: &SchemaRef,
    ) -> Result<(RecordBatch, Vec<u64>)> {
        self.drain_to_partial_batch_inner(partial_schema, false)
    }

    fn drain_to_partial_batch_keeping_capacity(
        &mut self,
        partial_schema: &SchemaRef,
    ) -> Result<(RecordBatch, Vec<u64>)> {
        self.drain_to_partial_batch_inner(partial_schema, true)
    }

    fn merge_partial_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        self.merge_partial_slice(batch, 0, batch.num_rows())
    }

    fn merge_partial_slice(
        &mut self,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let end = offset + len;
        let key_arr = batch
            .column(0)
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "DirectGrouped partial key array type mismatch"
                )
            })?;
        let prev_num_groups = self.keys.len();
        let values = &key_arr.values()[offset..end];
        self.group_indices.clear();
        self.group_indices.try_reserve(values.len()).map_err(|e| {
            datafusion_common::exec_datafusion_err!(
                "Morsel DirectGrouped index buffer allocation failed: {e}"
            )
        })?;
        if key_arr.null_count() == 0 {
            for &k in values.iter() {
                let gid = self.intern_key_unchecked(k);
                self.group_indices.push(gid);
            }
        } else {
            let nulls = key_arr.nulls().unwrap();
            for (i, &k) in values.iter().enumerate() {
                let gid = if nulls.is_valid(offset + i) {
                    self.intern_key_unchecked(k)
                } else {
                    self.intern_null()
                };
                self.group_indices.push(gid);
            }
        }
        let num_groups = self.keys.len();
        for agg in &mut self.aggs {
            agg.resize(num_groups);
        }
        let cs_col_idx = self.count_star_idx.map(|cs_idx| {
            let mut col_off = 1usize;
            for agg in &self.aggs[..cs_idx] {
                col_off += if matches!(agg, DirectAggState::AvgFloat64 { .. }) {
                    2
                } else {
                    1
                };
            }
            col_off
        });
        let cs_col = cs_col_idx.map(|idx| batch.column(idx));
        let mut col_offset = 1usize;
        for agg in &mut self.aggs {
            agg.merge_partial_columns_slice(
                batch,
                offset,
                len,
                &mut col_offset,
                &self.group_indices,
                prev_num_groups,
                num_groups,
                cs_col,
            )?;
        }
        self.update_reservation()
    }

    #[inline]
    fn intern_key_unchecked(&mut self, key: T::Native) -> usize {
        if let Some(&gid) = self.map.get(&key) {
            return gid;
        }
        let gid = self.keys.len();
        self.map.insert(key, gid);
        self.keys.push(Some(key));
        gid
    }

    #[inline]
    fn intern_key(&mut self, key: T::Native) -> Result<usize> {
        if let Some(&gid) = self.map.get(&key) {
            return Ok(gid);
        }
        self.insert_new_key(key)
    }

    #[cold]
    fn insert_new_key(&mut self, key: T::Native) -> Result<usize> {
        if self.map.len() == self.map.capacity() {
            let min_alloc = 8 * (size_of::<(T::Native, usize)>() + 1) + 32;
            let next_bytes = self.map.allocation_size().saturating_mul(2).max(min_alloc);
            self.reservation.try_grow(next_bytes)?;
            let gid = self.keys.len();
            self.map.insert(key, gid);
            self.keys.push(Some(key));
            self.reservation.shrink(next_bytes);
            self.update_reservation()?;
            return Ok(gid);
        }
        let gid = self.keys.len();
        self.map.insert(key, gid);
        self.keys.push(Some(key));
        Ok(gid)
    }

    #[inline]
    fn intern_null(&mut self) -> usize {
        if let Some(gid) = self.null_gid {
            return gid;
        }
        let gid = self.keys.len();
        self.null_gid = Some(gid);
        self.keys.push(None);
        gid
    }

    fn add_view_unchecked(&mut self, view: &BatchView) -> Result<()> {
        let key_col = view.batch().column(self.key_index);
        let key_arr = key_col
            .as_any()
            .downcast_ref::<PrimitiveArray<T>>()
            .ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "Morsel DirectGrouped key type mismatch: expected {:?}, got {:?}",
                    T::DATA_TYPE,
                    key_col.data_type()
                )
            })?;
        let prev_num_groups = self.keys.len();
        let values = key_arr.values();
        let null_count = key_arr.null_count();
        self.group_indices.clear();
        let selected = view.num_rows();
        self.group_indices.try_reserve(selected).map_err(|e| {
            datafusion_common::exec_datafusion_err!(
                "Morsel DirectGrouped index buffer allocation failed: {e}"
            )
        })?;

        match view.selection() {
            Selection::All => {
                if null_count == 0 {
                    for &k in values.iter() {
                        let gid = self.intern_key_unchecked(k);
                        self.group_indices.push(gid);
                    }
                } else if null_count == key_arr.len() {
                    let gid = self.intern_null();
                    self.group_indices.resize(selected, gid);
                } else {
                    let nulls = key_arr.nulls().unwrap();
                    for (i, &k) in values.iter().enumerate() {
                        let gid = if nulls.is_valid(i) {
                            self.intern_key_unchecked(k)
                        } else {
                            self.intern_null()
                        };
                        self.group_indices.push(gid);
                    }
                }
            }
            Selection::Mask { bits, .. } => {
                if null_count == 0 {
                    for i in bits.set_indices() {
                        let gid = self.intern_key_unchecked(values[i]);
                        self.group_indices.push(gid);
                    }
                } else if null_count == key_arr.len() {
                    let gid = self.intern_null();
                    self.group_indices.resize(selected, gid);
                } else {
                    let nulls = key_arr.nulls().unwrap();
                    for i in bits.set_indices() {
                        let gid = if nulls.is_valid(i) {
                            self.intern_key_unchecked(values[i])
                        } else {
                            self.intern_null()
                        };
                        self.group_indices.push(gid);
                    }
                }
            }
            Selection::Indices(indices) => {
                if null_count == 0 {
                    for &idx in indices.values() {
                        let gid = self.intern_key_unchecked(values[idx as usize]);
                        self.group_indices.push(gid);
                    }
                } else if null_count == key_arr.len() {
                    let gid = self.intern_null();
                    self.group_indices.resize(selected, gid);
                } else {
                    let nulls = key_arr.nulls().unwrap();
                    for &idx in indices.values() {
                        let i = idx as usize;
                        let gid = if nulls.is_valid(i) {
                            self.intern_key_unchecked(values[i])
                        } else {
                            self.intern_null()
                        };
                        self.group_indices.push(gid);
                    }
                }
            }
        }

        let num_groups = self.keys.len();
        for agg in &mut self.aggs {
            agg.resize(num_groups);
        }
        for agg in &mut self.aggs {
            agg.update_from_view(view, &self.group_indices, prev_num_groups, num_groups)?;
        }
        Ok(())
    }

    #[cfg(test)]
    fn add_view(&mut self, view: &BatchView) -> Result<()> {
        self.add_view_unchecked(view)?;
        self.update_reservation()
    }

    async fn merge_from(
        &mut self,
        mut other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        if other.keys.is_empty() {
            return Ok(true);
        }
        if self.keys.is_empty() {
            std::mem::swap(self, &mut other);
            return Ok(true);
        }
        if other.keys.len() > self.keys.len() {
            std::mem::swap(self, &mut other);
        }

        let total_other = other.keys.len();
        for src_gid in 0..total_other {
            if src_gid > 0 && src_gid.is_multiple_of(MERGE_CHUNK_SIZE) {
                if tx.is_closed() {
                    return Ok(false);
                }
                self.update_reservation()?;
                tokio::task::yield_now().await;
            }
            let prev_num_groups = self.keys.len();
            let dst_gid = match other.keys[src_gid] {
                Some(k) => self.intern_key(k)?,
                None => self.intern_null(),
            };
            let num_groups = self.keys.len();
            for (dst_agg, src_agg) in self.aggs.iter_mut().zip(&other.aggs) {
                dst_agg.resize(num_groups);
                dst_agg.merge_group(
                    dst_gid,
                    src_agg,
                    src_gid,
                    prev_num_groups,
                    num_groups,
                )?;
            }
        }
        drop(other);
        self.update_reservation()?;
        Ok(true)
    }

    async fn emit(
        self,
        schema: &SchemaRef,
        result_operators: &[Operator],
        batch_size: usize,
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<()> {
        let total = self.keys.len();
        if total == 0 || tx.is_closed() {
            return Ok(());
        }
        let batch_size = batch_size.max(1);
        let mut offset = 0usize;
        while offset < total && !tx.is_closed() {
            let len = (total - offset).min(batch_size);
            let mut key_vals = Vec::with_capacity(len);
            let mut key_nulls = NullBufferBuilder::new(len);
            for key in &self.keys[offset..offset + len] {
                match key {
                    Some(k) => {
                        key_vals.push(*k);
                        key_nulls.append_non_null();
                    }
                    None => {
                        key_vals.push(T::Native::default());
                        key_nulls.append_null();
                    }
                }
            }
            let cs_arr: Option<Arc<Int64Array>> =
                if let Some(cs_idx) = self.count_star_idx {
                    let DirectAggState::CountStar(c) = &self.aggs[cs_idx] else {
                        return internal_err!("Expected CountStar at count_star_idx");
                    };
                    Some(Arc::new(Int64Array::from(c[offset..offset + len].to_vec())))
                } else {
                    None
                };
            let mut phys_cols = Vec::with_capacity(self.aggs.len());
            for (idx, agg) in self.aggs.iter().enumerate() {
                if Some(idx) == self.count_star_idx {
                    phys_cols.push(Arc::clone(cs_arr.as_ref().unwrap()) as ArrayRef);
                } else {
                    phys_cols.push(agg.evaluate_range(offset, len, cs_arr.as_ref())?);
                }
            }
            let mut columns = Vec::with_capacity(1 + self.output_plan.len());
            columns.push(Arc::new(PrimitiveArray::<T>::new(
                key_vals.into(),
                key_nulls.finish(),
            )) as ArrayRef);
            columns.extend(evaluate_output_plan(&self.output_plan, &phys_cols)?);
            let batch = RecordBatch::try_new(Arc::clone(schema), columns)?;
            let batch_bytes = batch.get_array_memory_size();
            let batch_res = self.reservation.new_empty();
            batch_res.try_grow(batch_bytes)?;
            let out = apply_operators(result_operators, batch)?;
            if out.num_rows() > 0 {
                let sent = if let Some(run) = measurement {
                    metrics::send(run, None, tx, out).await
                } else {
                    tx.send(out).await.is_ok()
                };
                drop(batch_res);
                if !sent {
                    break;
                }
            } else {
                drop(batch_res);
            }
            offset += len;
            if offset < total {
                tokio::task::yield_now().await;
            }
        }
        drop(self);
        Ok(())
    }
}

enum DirectGroupedKind {
    Int8(DirectIntGroupMap<Int8Type>),
    Int16(DirectIntGroupMap<Int16Type>),
    Int32(DirectIntGroupMap<Int32Type>),
    Int64(DirectIntGroupMap<Int64Type>),
    UInt8(DirectIntGroupMap<UInt8Type>),
    UInt16(DirectIntGroupMap<UInt16Type>),
    UInt32(DirectIntGroupMap<UInt32Type>),
    UInt64(DirectIntGroupMap<UInt64Type>),
}

macro_rules! dispatch_direct_kind {
    ($kind:expr, $m:ident => $body:expr) => {
        match $kind {
            DirectGroupedKind::Int8($m) => $body,
            DirectGroupedKind::Int16($m) => $body,
            DirectGroupedKind::Int32($m) => $body,
            DirectGroupedKind::Int64($m) => $body,
            DirectGroupedKind::UInt8($m) => $body,
            DirectGroupedKind::UInt16($m) => $body,
            DirectGroupedKind::UInt32($m) => $body,
            DirectGroupedKind::UInt64($m) => $body,
        }
    };
}

impl DirectGroupedKind {
    fn new(spec: &DirectGroupedSpec, reservation: MemoryReservation) -> Self {
        Self::new_with_capacity(spec, reservation, 0).0
    }

    fn new_with_capacity(
        spec: &DirectGroupedSpec,
        reservation: MemoryReservation,
        estimated_groups: usize,
    ) -> (Self, bool) {
        match spec.key_type {
            IntKeyType::Int8 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::Int8(m), ok)
            }
            IntKeyType::Int16 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::Int16(m), ok)
            }
            IntKeyType::Int32 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::Int32(m), ok)
            }
            IntKeyType::Int64 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::Int64(m), ok)
            }
            IntKeyType::UInt8 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::UInt8(m), ok)
            }
            IntKeyType::UInt16 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::UInt16(m), ok)
            }
            IntKeyType::UInt32 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::UInt32(m), ok)
            }
            IntKeyType::UInt64 => {
                let (m, ok) = DirectIntGroupMap::new_with_capacity(
                    spec,
                    reservation,
                    estimated_groups,
                );
                (Self::UInt64(m), ok)
            }
        }
    }

    fn release_capacity(&mut self) {
        dispatch_direct_kind!(self, m => m.release_capacity())
    }

    fn len(&self) -> usize {
        dispatch_direct_kind!(self, m => m.keys.len())
    }

    fn is_empty(&self) -> bool {
        dispatch_direct_kind!(self, m => m.keys.is_empty())
    }

    fn table_tracked_bytes(&self) -> usize {
        dispatch_direct_kind!(self, m => m.table_tracked_bytes)
    }

    fn reservation(&self) -> &MemoryReservation {
        dispatch_direct_kind!(self, m => &m.reservation)
    }

    fn into_reservation(self) -> MemoryReservation {
        dispatch_direct_kind!(self, m => m.reservation)
    }

    fn update_reservation(&mut self) -> Result<()> {
        dispatch_direct_kind!(self, m => m.update_reservation())
    }

    fn drain_to_partial_batch(
        &mut self,
        partial_schema: &SchemaRef,
    ) -> Result<(RecordBatch, Vec<u64>)> {
        dispatch_direct_kind!(self, m => m.drain_to_partial_batch(partial_schema))
    }

    fn drain_to_partial_batch_keeping_capacity(
        &mut self,
        partial_schema: &SchemaRef,
    ) -> Result<(RecordBatch, Vec<u64>)> {
        dispatch_direct_kind!(self, m => m.drain_to_partial_batch_keeping_capacity(partial_schema))
    }

    fn merge_partial_batch(&mut self, batch: &RecordBatch) -> Result<()> {
        dispatch_direct_kind!(self, m => m.merge_partial_batch(batch))
    }

    fn merge_partial_slice(
        &mut self,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        dispatch_direct_kind!(self, m => m.merge_partial_slice(batch, offset, len))
    }

    fn add_view_unchecked(&mut self, view: &BatchView) -> Result<()> {
        dispatch_direct_kind!(self, m => m.add_view_unchecked(view))
    }

    async fn emit(
        self,
        schema: &SchemaRef,
        result_operators: &[Operator],
        batch_size: usize,
        tx: &mpsc::Sender<RecordBatch>,
        measurement: Option<&RunMetrics>,
    ) -> Result<()> {
        dispatch_direct_kind!(self, m => {
            m.emit(schema, result_operators, batch_size, tx, measurement).await
        })
    }
}

pub(super) struct DirectGroupedState {
    kind: DirectGroupedKind,
    spec: DirectGroupedSpec,
    partial_schema: SchemaRef,
    radix: Option<RadixPartitionStore>,
    radix_ticket: Option<SharedRadixWorkerTicket>,
    shared_radix: Option<Arc<SharedRadixAggState<DirectGroupedRadixMerger>>>,
    worker_id: usize,
    spill: Option<SpillContext>,
    direct_scatter: bool,
    direct_scatter_rows: usize,
    total_direct_scatter_rows: usize,
    preagg_reused_flushes: usize,
    rows_since_flush: usize,
    hash_buf: Vec<u64>,
}

impl DirectGroupedState {
    fn new(
        spec: &DirectGroupedSpec,
        partial_schema: SchemaRef,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
        shared_radix: Option<Arc<SharedRadixAggState<DirectGroupedRadixMerger>>>,
    ) -> Self {
        let worker_id = shared_radix.as_ref().map_or(0, |s| s.next_worker_id());
        Self {
            kind: DirectGroupedKind::new(spec, reservation),
            spec: spec.clone(),
            partial_schema,
            radix: None,
            radix_ticket: None,
            shared_radix,
            worker_id,
            spill,
            direct_scatter: false,
            direct_scatter_rows: 0,
            total_direct_scatter_rows: 0,
            preagg_reused_flushes: 0,
            rows_since_flush: 0,
            hash_buf: Vec::new(),
        }
    }

    #[inline]
    fn is_shared_radix_active(&self) -> bool {
        self.shared_radix.as_ref().is_some_and(|s| s.is_activated())
    }

    #[cfg(test)]
    fn add_view(&mut self, view: &BatchView) -> Result<()> {
        dispatch_direct_kind!(&mut self.kind, m => m.add_view(view))
    }

    fn drain_radix_to_shared(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        self.direct_scatter = false;
        let Some(store) = self.radix.take() else {
            self.radix_ticket = None;
            return Ok(());
        };
        let Some(shared) = self.shared_radix.clone() else {
            self.radix = Some(store);
            return Ok(());
        };
        self.radix_ticket = None;
        if self.kind.is_empty() {
            self.kind.release_capacity();
        }
        let extra = self.kind.table_tracked_bytes();
        let res = self.kind.reservation();
        shared.drain_radix_store(store, extra, res, self.worker_id, tx)
    }

    fn activate_and_flush_to_shared_radix(
        &mut self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        self.direct_scatter = false;
        self.direct_scatter_rows = 0;
        let Some(shared) = self.shared_radix.clone() else {
            return Err(DataFusionError::ResourcesExhausted(
                "DirectGrouped spilling is disabled".into(),
            ));
        };
        self.radix_ticket = None;
        shared.activate();

        // Drain the L2 table first so its reservation is released before
        // draining `self.radix` and pushing into `shared`.
        let pending = if !self.kind.is_empty() {
            Some(self.kind.drain_to_partial_batch(&self.partial_schema)?)
        } else {
            self.kind.release_capacity();
            None
        };

        if let Some(store) = self.radix.take() {
            let extra = self.kind.table_tracked_bytes();
            let res = self.kind.reservation();
            shared.drain_radix_store(store, extra, res, self.worker_id, tx)?;
        }

        if let Some((partial, hashes)) = pending {
            shared.push_partial_batch(partial, &hashes, self.worker_id, tx)?;
        }
        Ok(())
    }

    fn flush_to_radix(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        if self.is_shared_radix_active() {
            return self.activate_and_flush_to_shared_radix(tx);
        }
        if self.kind.is_empty() {
            return Ok(());
        }
        let keep_cap = self.shared_radix.as_ref().is_none_or(|s| {
            s.allow_keep_preagg_capacity(self.kind.table_tracked_bytes())
        });
        let (partial, hashes) = if keep_cap {
            self.preagg_reused_flushes = self.preagg_reused_flushes.saturating_add(1);
            self.kind
                .drain_to_partial_batch_keeping_capacity(&self.partial_schema)?
        } else {
            self.kind.drain_to_partial_batch(&self.partial_schema)?
        };
        let shared = self.shared_radix.as_ref();
        let radix = self
            .radix
            .get_or_insert_with(RadixPartitionStore::new_default);
        let extra = self.kind.table_tracked_bytes();
        let res = self.kind.reservation();
        match radix.push_partial_batch_with_fallback(
            partial,
            &hashes,
            extra,
            res,
            self.spill.as_ref(),
            shared.is_some(),
            |incoming| shared.is_some_and(|s| s.should_activate_for_pressure(incoming)),
            || shared.is_some_and(|s| s.is_activated()),
            tx,
        )? {
            PushPartialOutcome::Stored => {
                if let Some(shared) = &self.shared_radix
                    && self.radix_ticket.is_none()
                {
                    self.radix_ticket = Some(shared.register_radix_worker());
                }
                Ok(())
            }
            PushPartialOutcome::NeedsSharedRadix {
                permuted,
                permuted_hashes: _,
                ranges,
            } => {
                self.direct_scatter = false;
                self.direct_scatter_rows = 0;
                let shared = Arc::clone(
                    self.shared_radix
                        .as_ref()
                        .expect("NeedsSharedRadix requires shared_radix"),
                );
                self.radix_ticket = None;
                shared.activate();
                self.kind.release_capacity();
                if let Some(store) = self.radix.take() {
                    let extra = self.kind.table_tracked_bytes();
                    let res = self.kind.reservation();
                    shared.drain_radix_store(store, extra, res, self.worker_id, tx)?;
                }
                shared.push_permuted_batch(permuted, None, &ranges, self.worker_id, tx)
            }
        }
    }

    fn spill_on_oom(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let Some(spill_ctx) = self.spill.clone() else {
            return Err(DataFusionError::ResourcesExhausted(
                "DirectGrouped spilling is disabled".into(),
            ));
        };
        spill_ctx.mark_spilled();
        self.rows_since_flush = 0;
        if !self.kind.is_empty() {
            self.flush_to_radix(tx)?;
        }
        self.kind.release_capacity();
        let radix = self
            .radix
            .get_or_insert_with(RadixPartitionStore::new_default);
        let extra = self.kind.table_tracked_bytes();
        let res = self.kind.reservation();
        radix.spill_all_mem(extra, res, &spill_ctx, tx)?;
        Ok(())
    }

    fn add_view_spillable(
        &mut self,
        view: &BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if view.is_empty() {
            return Ok(());
        }
        if self.radix.is_some() && self.is_shared_radix_active() {
            self.activate_and_flush_to_shared_radix(tx)?;
        }
        // Adaptive direct radix scatter for low-reduction high-cardinality
        // integer GROUP BY (e.g. TPC-H Q13: 750K distinct c_custkey over 7.5M rows).
        // Skip scattering tiny filtered views (e.g. Q15's 3.7%-selectivity views)
        // which would otherwise fragment into tens of thousands of tiny 4-row slices.
        if self.direct_scatter
            && self.shared_radix.is_none()
            && view.num_rows() >= MIN_DIRECT_SCATTER_ROWS
        {
            let scattered_rows = view.num_rows();
            let partial =
                build_direct_raw_partial_batch(view, &self.spec, &self.partial_schema)?;
            hash_int_key_array(
                partial.column(0),
                self.spec.key_type,
                &mut self.hash_buf,
            )?;
            let radix = self
                .radix
                .get_or_insert_with(RadixPartitionStore::new_default);
            let extra = self.kind.table_tracked_bytes();
            let res = self.kind.reservation();
            radix.push_partial_batch(
                partial,
                &self.hash_buf,
                extra,
                res,
                self.spill.as_ref(),
                tx,
            )?;
            self.direct_scatter_rows =
                self.direct_scatter_rows.saturating_add(scattered_rows);
            self.total_direct_scatter_rows = self
                .total_direct_scatter_rows
                .saturating_add(scattered_rows);
            if self.direct_scatter_rows >= DIRECT_SCATTER_REPROBE_ROWS {
                self.direct_scatter = false;
                self.direct_scatter_rows = 0;
            }
            return Ok(());
        }

        // Pre-check memory before mutating `kind` when spilling is enabled and
        // groups are already buffered.
        if self.spill.is_some() && !self.kind.is_empty() {
            let per_row = 32usize.saturating_add(self.spec.aggs.len().saturating_mul(16));
            let est = view.num_rows().saturating_mul(per_row);
            let probe = self.kind.reservation().new_empty();
            if probe.try_grow(est).is_err() {
                drop(probe);
                self.spill_on_oom(tx)?;
            }
        } else if self.is_shared_radix_active()
            && self.kind.table_tracked_bytes() >= 64 * 1024
        {
            let per_row = 32usize.saturating_add(self.spec.aggs.len().saturating_mul(16));
            let est = view.num_rows().saturating_mul(per_row);
            let probe = self.kind.reservation().new_empty();
            if probe.try_grow(est).is_err() {
                drop(probe);
                self.flush_to_radix(tx)?;
                self.rows_since_flush = 0;
            }
        }

        self.kind.add_view_unchecked(view)?;
        self.rows_since_flush = self.rows_since_flush.saturating_add(view.num_rows());
        if let Err(err) = self.kind.update_reservation() {
            if matches!(err, DataFusionError::ResourcesExhausted(_)) {
                if self.spill.is_some() {
                    self.spill_on_oom(tx)?;
                    self.rows_since_flush = 0;
                    return Ok(());
                } else if self.shared_radix.is_some() {
                    self.activate_and_flush_to_shared_radix(tx)?;
                    self.rows_since_flush = 0;
                    return Ok(());
                }
            }
            return Err(err);
        }

        let groups = self.kind.len();
        let had_radix = self.radix.is_some() || self.is_shared_radix_active();
        let should_flush = if had_radix {
            groups >= PREAGG_FLUSH_GROUPS
                || self.kind.table_tracked_bytes() >= PREAGG_FLUSH_BYTES
        } else {
            groups >= RADIX_TRANSITION_GROUPS
        };
        if should_flush {
            let rows = self.rows_since_flush.max(1);
            // Switch to direct radix scatter only after a full pre-aggregation
            // flush (`had_radix`) shows >= 75% unique ratio; checking on the
            // first 4096-group transition misclassifies medium-cardinality
            // uniform keys (e.g. Q15's 50K suppliers over 1.1M rows). Keep L2
            // pre-agg enabled whenever bounded-memory `SharedRadixAggState` is
            // attached (`self.shared_radix.is_some()`).
            let enable_direct = self.shared_radix.is_none()
                && had_radix
                && is_low_dedup_ratio(groups, rows);
            self.rows_since_flush = 0;
            self.flush_to_radix(tx)?;
            if enable_direct {
                self.direct_scatter = true;
                self.direct_scatter_rows = 0;
                self.kind.release_capacity();
            }
        }
        Ok(())
    }

    async fn merge_from(
        &mut self,
        mut other: Self,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        self.total_direct_scatter_rows = self
            .total_direct_scatter_rows
            .saturating_add(other.total_direct_scatter_rows);
        self.preagg_reused_flushes = self
            .preagg_reused_flushes
            .saturating_add(other.preagg_reused_flushes);
        if self.radix.is_some()
            || other.radix.is_some()
            || self.is_shared_radix_active()
            || other.is_shared_radix_active()
            || self.kind.len().saturating_add(other.kind.len()) >= RADIX_TRANSITION_GROUPS
        {
            self.flush_to_radix(tx)?;
            other.flush_to_radix(tx)?;
            if tx.is_closed() {
                return Ok(false);
            }
            self.kind.release_capacity();
            other.kind.release_capacity();
            if self.is_shared_radix_active() {
                self.drain_radix_to_shared(tx)?;
                other.drain_radix_to_shared(tx)?;
                return Ok(true);
            }
            if let Some(other_radix) = other.radix.take() {
                let radix = self
                    .radix
                    .get_or_insert_with(RadixPartitionStore::new_default);
                if self.radix_ticket.is_none()
                    && let Some(shared) = &self.shared_radix
                {
                    self.radix_ticket = Some(shared.register_radix_worker());
                }
                other.radix_ticket = None;
                let transferred = other.kind.reservation().free();
                self.kind.reservation().grow(transferred);
                radix.combine_from(other_radix);
            }
            return Ok(true);
        }

        match (&mut self.kind, other.kind) {
            (DirectGroupedKind::Int8(a), DirectGroupedKind::Int8(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::Int16(a), DirectGroupedKind::Int16(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::Int32(a), DirectGroupedKind::Int32(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::Int64(a), DirectGroupedKind::Int64(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::UInt8(a), DirectGroupedKind::UInt8(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::UInt16(a), DirectGroupedKind::UInt16(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::UInt32(a), DirectGroupedKind::UInt32(b)) => {
                a.merge_from(b, tx).await
            }
            (DirectGroupedKind::UInt64(a), DirectGroupedKind::UInt64(b)) => {
                a.merge_from(b, tx).await
            }
            _ => internal_err!("Morsel DirectGrouped worker state key type mismatch"),
        }
    }
}

struct GroupedPartitionTable {
    group_values: FastGroupValues,
    accumulators: Vec<FastGroupsAccumulator>,
    group_indices: Vec<usize>,
    reservation: MemoryReservation,
}

impl GroupedPartitionTable {
    fn tracked_bytes(&self) -> usize {
        let gv = self.group_values.size();
        let accs = self
            .accumulators
            .iter()
            .map(FastGroupsAccumulator::size)
            .fold(0usize, usize::saturating_add);
        let idx = self
            .group_indices
            .capacity()
            .saturating_mul(size_of::<usize>());
        gv.saturating_add(accs).saturating_add(idx)
    }
}

struct GroupedRadixMerger {
    schema: SchemaRef,
    group_schema: SchemaRef,
    partial_schema: SchemaRef,
    plan: AggregatePlan,
    state_col_counts: Vec<usize>,
    has_float_keys: bool,
}

impl GroupedRadixMerger {
    fn merge_partial_batch_inner(
        &self,
        table: &mut GroupedPartitionTable,
        batch: &RecordBatch,
        hashes: Option<&[u64]>,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        let n_keys = self.num_group_cols();
        let key_cols = &batch.columns()[..n_keys];
        let prev_groups = table.group_values.len();
        match hashes {
            Some(h) => table.group_values.intern_with_hashes(
                key_cols,
                h,
                &mut table.group_indices,
            )?,
            None => table
                .group_values
                .intern(key_cols, &mut table.group_indices)?,
        }
        let total_groups = table.group_values.len();
        let cs_col_idx = self.plan.count_star_idx.map(|cs_idx| {
            n_keys
                + self.state_col_counts[..cs_idx]
                    .iter()
                    .copied()
                    .sum::<usize>()
        });
        let cs_col_ref = cs_col_idx.map(|idx| batch.column(idx));
        let cs_vals = cs_col_ref.map(|col| {
            col.as_any()
                .downcast_ref::<Int64Array>()
                .expect("CountStar partial column must be Int64")
                .values()
                .as_ref()
        });
        let mut offset = n_keys;
        for (acc, &n_state) in table.accumulators.iter_mut().zip(&self.state_col_counts) {
            let state_cols = &batch.columns()[offset..offset + n_state];
            let same_as_cs = cs_col_ref
                .is_some_and(|cs| n_state == 1 && Arc::ptr_eq(&state_cols[0], cs));
            acc.merge_state(
                state_cols,
                &table.group_indices,
                prev_groups,
                total_groups,
                cs_vals,
                same_as_cs,
            )?;
            offset += n_state;
        }
        let bytes = table.tracked_bytes();
        table.reservation.try_resize(bytes)?;
        Ok(())
    }
}

impl RadixGroupMerger for GroupedRadixMerger {
    type Table = GroupedPartitionTable;

    fn partial_schema(&self) -> &SchemaRef {
        &self.partial_schema
    }

    fn num_group_cols(&self) -> usize {
        self.group_schema.fields().len()
    }

    fn new_table(&self, reservation: MemoryReservation) -> Result<Self::Table> {
        Ok(self.new_table_with_capacity(reservation, 0)?.0)
    }

    fn new_table_with_capacity(
        &self,
        reservation: MemoryReservation,
        estimated_groups: usize,
    ) -> Result<(Self::Table, bool)> {
        let group_values = FastGroupValues::new(Arc::clone(&self.group_schema))?;
        let accumulators = self
            .plan
            .phys_aggrs
            .iter()
            .map(FastGroupsAccumulator::from_spec)
            .collect::<Result<Vec<_>>>()?;
        let mut table = GroupedPartitionTable {
            group_values,
            accumulators,
            group_indices: Vec::new(),
            reservation,
        };
        let mut presized = false;
        if estimated_groups > 0 {
            let est_bytes = estimated_groups.next_power_of_two().saturating_mul(32);
            if table.reservation.try_grow(est_bytes).is_ok() {
                table.reservation.shrink(est_bytes);
                table.group_values.reserve(estimated_groups);
                let bytes = table.tracked_bytes();
                if table.reservation.try_resize(bytes).is_err() {
                    table.group_values.clear_shrink(0);
                    table.reservation.resize(0);
                } else {
                    presized = true;
                }
            }
        }
        Ok((table, presized))
    }

    fn merge_partial_batch(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
    ) -> Result<()> {
        self.merge_partial_batch_inner(table, batch, None)
    }

    fn uses_precomputed_hashes(&self) -> bool {
        group_schema_consumes_hashes(self.group_schema.as_ref())
    }

    fn merge_partial_slice_with_hashes(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
        hashes: &[u64],
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let slice = batch.slice(offset, len);
        self.merge_partial_batch_inner(table, &slice, Some(hashes))
    }

    fn hash_partial_batch(
        &self,
        batch: &RecordBatch,
        hashes: &mut Vec<u64>,
    ) -> Result<()> {
        let n_keys = self.num_group_cols();
        hash_group_columns(&batch.columns()[..n_keys], self.has_float_keys, hashes)
    }

    fn table_is_empty(&self, table: &Self::Table) -> bool {
        table.group_values.is_empty()
    }

    fn emit_table<'a>(
        &'a self,
        mut table: Self::Table,
        result_operators: &'a [Operator],
        batch_size: usize,
        tx: &'a mpsc::Sender<RecordBatch>,
        measurement: Option<&'a RunMetrics>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            if table.group_values.is_empty() || tx.is_closed() {
                return Ok(());
            }
            let mut columns = table.group_values.emit(EmitTo::All)?;
            columns.extend(evaluate_fast_groups(
                &mut table.accumulators,
                self.plan.count_star_idx,
                &self.plan.output_plan,
            )?);
            let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
            let batch_bytes = get_record_batch_memory_size(&batch);
            let GroupedPartitionTable {
                group_values,
                accumulators,
                group_indices,
                reservation: batch_res,
            } = table;
            drop(group_values);
            drop(accumulators);
            drop(group_indices);
            batch_res.try_resize(batch_bytes)?;
            emit_finalized_batch(batch, result_operators, batch_size, tx, measurement)
                .await?;
            drop(batch_res);
            Ok(())
        })
    }
}

struct DirectGroupedRadixMerger {
    schema: SchemaRef,
    partial_schema: SchemaRef,
    spec: DirectGroupedSpec,
}

impl RadixGroupMerger for DirectGroupedRadixMerger {
    type Table = DirectGroupedKind;

    fn partial_schema(&self) -> &SchemaRef {
        &self.partial_schema
    }

    fn num_group_cols(&self) -> usize {
        1
    }

    fn new_table(&self, reservation: MemoryReservation) -> Result<Self::Table> {
        Ok(DirectGroupedKind::new(&self.spec, reservation))
    }

    fn new_table_with_capacity(
        &self,
        reservation: MemoryReservation,
        estimated_groups: usize,
    ) -> Result<(Self::Table, bool)> {
        Ok(DirectGroupedKind::new_with_capacity(
            &self.spec,
            reservation,
            estimated_groups,
        ))
    }

    fn merge_partial_batch(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
    ) -> Result<()> {
        table.merge_partial_batch(batch)
    }

    fn merge_partial_slice(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        table.merge_partial_slice(batch, offset, len)
    }

    fn hash_partial_batch(
        &self,
        batch: &RecordBatch,
        hashes: &mut Vec<u64>,
    ) -> Result<()> {
        hash_int_key_array(batch.column(0), self.spec.key_type, hashes)
    }

    fn table_is_empty(&self, table: &Self::Table) -> bool {
        table.is_empty()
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
            table
                .emit(&self.schema, result_operators, batch_size, tx, measurement)
                .await
        })
    }
}

pub(super) struct FinalizedAggregate {
    schema: SchemaRef,
    group_schema: Option<SchemaRef>,
    grouping_sets: Option<Arc<GroupingSetSpec>>,
    plan: AggregatePlan,
    state_col_counts: Vec<usize>,
    has_float_keys: bool,
    direct_grouped: Option<DirectGroupedSpec>,
    state: AggregateState,
    presized_partitions: Arc<AtomicUsize>,
    presized_groups: Arc<AtomicUsize>,
    radix_hashed_chunks: Arc<AtomicUsize>,
}

impl FinalizedAggregate {
    pub(super) fn has_spilled(&self) -> bool {
        match &self.state {
            AggregateState::Ungrouped(_) => false,
            AggregateState::Grouped(s) => s.radix.as_ref().is_some_and(|r| r.spilled),
            AggregateState::DirectGrouped(s) => {
                s.radix.as_ref().is_some_and(|r| r.spilled)
            }
        }
    }

    pub(super) fn shared_radix_activated_flag(&self) -> Option<Arc<AtomicBool>> {
        match &self.state {
            AggregateState::Ungrouped(_) => None,
            AggregateState::Grouped(s) => {
                s.shared_radix.as_ref().map(|r| r.activated_flag())
            }
            AggregateState::DirectGrouped(s) => {
                s.shared_radix.as_ref().map(|r| r.activated_flag())
            }
        }
    }

    pub(super) fn total_direct_scatter_rows(&self) -> usize {
        match &self.state {
            AggregateState::Ungrouped(_) => 0,
            AggregateState::Grouped(s) => s.total_direct_scatter_rows,
            AggregateState::DirectGrouped(s) => s.total_direct_scatter_rows,
        }
    }

    pub(super) fn preagg_reused_flushes(&self) -> usize {
        match &self.state {
            AggregateState::Ungrouped(_) => 0,
            AggregateState::Grouped(s) => s.preagg_reused_flushes,
            AggregateState::DirectGrouped(s) => s.preagg_reused_flushes,
        }
    }

    pub(super) fn presized_partitions_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.presized_partitions)
    }

    pub(super) fn presized_groups_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.presized_groups)
    }

    pub(super) fn radix_hashed_chunks_counter(&self) -> Arc<AtomicUsize> {
        Arc::clone(&self.radix_hashed_chunks)
    }

    pub(super) async fn emit(
        self,
        result_operators: ResultOpsRef,
        workers: usize,
        batch_size: usize,
        memory_pool: &Arc<dyn MemoryPool>,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<Arc<RunMetrics>>,
    ) -> Result<()> {
        match self.state {
            AggregateState::Ungrouped(state) => {
                state
                    .emit(
                        &self.schema,
                        &self.plan.output_plan,
                        result_operators.ops(),
                        &tx,
                        measurement.as_deref(),
                    )
                    .await
            }
            AggregateState::Grouped(mut state) => {
                if state.radix.is_some() || state.is_shared_radix_active() {
                    state.flush_to_radix(&tx)?;
                    if state.is_shared_radix_active() {
                        let shared = state.shared_radix.take().expect("shared radix");
                        drop(state);
                        return shared
                            .emit_all(
                                workers,
                                batch_size,
                                result_operators,
                                tx,
                                measurement,
                            )
                            .await;
                    }
                    state.release_preagg_reservation();
                    let store = state.radix.take().expect("radix store");
                    let hashed_chunks = store
                        .mem_chunks
                        .iter()
                        .filter(|c| c.hashes.is_some())
                        .count();
                    self.radix_hashed_chunks
                        .fetch_add(hashed_chunks, Ordering::Relaxed);
                    let spill = state.spill.take();
                    let partial_schema = state.partial_schema;
                    let input_res = state.reservation;
                    let merger = Arc::new(GroupedRadixMerger {
                        schema: self.schema,
                        group_schema: self
                            .group_schema
                            .expect("grouped aggregate group_schema"),
                        partial_schema,
                        plan: self.plan,
                        state_col_counts: self.state_col_counts,
                        has_float_keys: self.has_float_keys,
                    });
                    return finalize_and_emit_radix(
                        merger,
                        store,
                        input_res,
                        RadixFinalizeConfig {
                            workers,
                            batch_size,
                            memory_pool,
                            spill,
                            consumer_name: "MorselAggregateFinalize",
                            result_operators,
                            measurement,
                            presized_partitions: Some(self.presized_partitions),
                            presized_groups: Some(self.presized_groups),
                        },
                        tx,
                    )
                    .await;
                }
                if state.group_values.is_empty()
                    && let Some(spec) = &self.grouping_sets
                    && !spec.empty_group_indices.is_empty()
                {
                    state.init_empty_grouping_sets(spec, &self.plan)?;
                }
                state
                    .emit(
                        &self.schema,
                        &self.plan.output_plan,
                        result_operators.ops(),
                        batch_size,
                        &tx,
                        measurement.as_deref(),
                    )
                    .await
            }
            AggregateState::DirectGrouped(mut state) => {
                if state.radix.is_some() || state.is_shared_radix_active() {
                    state.flush_to_radix(&tx)?;
                    if state.is_shared_radix_active() {
                        let shared = state.shared_radix.take().expect("shared radix");
                        drop(state);
                        return shared
                            .emit_all(
                                workers,
                                batch_size,
                                result_operators,
                                tx,
                                measurement,
                            )
                            .await;
                    }
                    state.kind.release_capacity();
                    let store = state.radix.take().expect("radix store");
                    let spill = state.spill.take();
                    let partial_schema = state.partial_schema;
                    let input_res = state.kind.into_reservation();
                    let merger = Arc::new(DirectGroupedRadixMerger {
                        schema: self.schema,
                        partial_schema,
                        spec: self.direct_grouped.expect("direct grouped spec"),
                    });
                    return finalize_and_emit_radix(
                        merger,
                        store,
                        input_res,
                        RadixFinalizeConfig {
                            workers,
                            batch_size,
                            memory_pool,
                            spill,
                            consumer_name: "MorselAggregateFinalize",
                            result_operators,
                            measurement,
                            presized_partitions: Some(self.presized_partitions),
                            presized_groups: Some(self.presized_groups),
                        },
                        tx,
                    )
                    .await;
                }
                state
                    .kind
                    .emit(
                        &self.schema,
                        result_operators.ops(),
                        batch_size,
                        &tx,
                        measurement.as_deref(),
                    )
                    .await
            }
        }
    }
}

/// Upper bound on `skip + fetch` for `LimitedDistinctSink` (beyond this, fall
/// back to spillable `AggregateSink` + `LimitSink` so memory remains bounded).
pub(super) const MAX_LIMITED_DISTINCT_TARGET: usize = 262_144;

/// Upper bound on `skip + fetch` for frozen-group `LimitedAggregateSink`.
pub(super) const MAX_LIMITED_AGG_TARGET: usize = 4096;

/// Early-terminating sink for unordered `SELECT DISTINCT ... LIMIT K [OFFSET O]`
/// and zero-aggregate `GROUP BY ... LIMIT K [OFFSET O]` (DuckDB
/// `PhysicalLimitedDistinct` pattern).
#[derive(Debug)]
pub(super) struct LimitedDistinctSink {
    schema: SchemaRef,
    group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    group_names: Vec<String>,
    needed_columns: Vec<usize>,
    rebound_group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    skip: usize,
    fetch: usize,
}

impl LimitedDistinctSink {
    pub(super) fn try_new_from_aggregate(
        aggregate: &Aggregate,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
        skip: usize,
        fetch: usize,
    ) -> Result<std::result::Result<Self, String>> {
        if aggregate.group_expr.is_empty() || !aggregate.aggr_expr.is_empty() {
            return internal_err!(
                "LimitedDistinctSink requires non-empty group_expr and empty aggr_expr"
            );
        }
        let logical_input_schema = aggregate.input.schema();
        let props = session.execution_props();
        let mut pairs = Vec::with_capacity(aggregate.group_expr.len());
        let mut group_exprs = Vec::with_capacity(aggregate.group_expr.len());
        let mut group_names = Vec::with_capacity(aggregate.group_expr.len());
        for expr in &aggregate.group_expr {
            let phys =
                create_physical_expr(expr, logical_input_schema, props, planning_ctx)?;
            let name = physical_name(expr)?;
            group_exprs.push(Arc::clone(&phys));
            group_names.push(name.clone());
            pairs.push((phys, name));
        }
        let group_by = PhysicalGroupBy::new_single(pairs);
        let group_schema = group_by.group_schema(input_schema)?;
        if let Err(err) =
            new_group_values(Arc::clone(&group_schema), &GroupClustering::None)
        {
            return Ok(Err(format!("unsupported GROUP BY key type: {err}")));
        }
        let schema = Arc::new(Schema::new_with_metadata(
            group_schema.fields().to_vec(),
            input_schema.metadata().clone(),
        ));
        let needed_columns = collect_expr_column_indices(&group_exprs);
        let rebound_group_exprs = group_exprs
            .iter()
            .map(|e| remap_expr_columns(Arc::clone(e), &needed_columns))
            .collect::<Result<Vec<_>>>()?;
        Ok(Ok(Self {
            schema,
            group_exprs,
            group_names,
            needed_columns,
            rebound_group_exprs,
            skip,
            fetch,
        }))
    }

    pub(super) fn try_new_from_distinct(
        input_schema: &SchemaRef,
        skip: usize,
        fetch: usize,
    ) -> Result<std::result::Result<Self, String>> {
        if input_schema.fields().is_empty() {
            return Ok(Err(
                "DISTINCT on zero-column schema is not supported in native morsels"
                    .into(),
            ));
        }
        let mut group_exprs: Vec<Arc<dyn PhysicalExpr>> =
            Vec::with_capacity(input_schema.fields().len());
        let mut group_names = Vec::with_capacity(input_schema.fields().len());
        for (idx, field) in input_schema.fields().iter().enumerate() {
            group_exprs.push(Arc::new(Column::new(field.name(), idx)));
            group_names.push(field.name().clone());
        }
        if let Err(err) =
            new_group_values(Arc::clone(input_schema), &GroupClustering::None)
        {
            return Ok(Err(format!("unsupported DISTINCT key type: {err}")));
        }
        let needed_columns: Vec<usize> = (0..input_schema.fields().len()).collect();
        let rebound_group_exprs = group_exprs.clone();
        Ok(Ok(Self {
            schema: Arc::clone(input_schema),
            group_exprs,
            group_names,
            needed_columns,
            rebound_group_exprs,
            skip,
            fetch,
        }))
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.schema
    }

    pub(super) fn partial_schema(&self) -> SchemaRef {
        let fields: Vec<Arc<Field>> = self
            .schema
            .fields()
            .iter()
            .map(|f| Arc::new((**f).clone().with_nullable(true)))
            .collect();
        Arc::new(Schema::new(fields))
    }

    pub(super) fn fetch(&self) -> usize {
        self.fetch
    }

    pub(super) fn target(&self) -> usize {
        self.skip.saturating_add(self.fetch)
    }

    pub(super) fn new_shared(
        &self,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> Result<Arc<SharedLimitedDistinct>> {
        let group_values = new_group_values_with_random_state(
            Arc::clone(&self.schema),
            &GroupClustering::None,
            group_random_state(),
        )?;
        Ok(Arc::new(SharedLimitedDistinct {
            target: self.target(),
            stopped: AtomicBool::new(self.fetch == 0),
            spilled: AtomicBool::new(false),
            local_cache_evicted: AtomicBool::new(false),
            seed_released: AtomicBool::new(self.fetch == 0 || self.target() > 64),
            seed_notify: Notify::new(),
            global: Mutex::new(SharedDistinctGlobal {
                partial_schema: self.partial_schema(),
                has_float_keys: has_float_group_type(&self.schema),
                store_radix_hashes: distinct_schema_consumes_hashes(self.schema.as_ref()),
                group_values,
                scratch_ids: Vec::new(),
                hash_buf: Vec::new(),
                table_tracked_bytes: 0,
                radix: None,
                spill,
                reservation,
            }),
            #[cfg(feature = "parquet")]
            cancel_ready: OnceLock::new(),
        }))
    }

    pub(super) fn new_worker_state(
        &self,
        shared: Arc<SharedLimitedDistinct>,
        reservation: MemoryReservation,
    ) -> Result<LimitedDistinctWorkerState> {
        let direct_int = if self.group_exprs.len() == 1
            && let Some(col) = self.group_exprs[0].downcast_ref::<Column>()
            && let Some(key_type) =
                IntKeyType::from_data_type(self.schema.field(0).data_type())
        {
            Some(DirectIntDistinctLocal::new(col.index(), key_type))
        } else {
            None
        };
        let local_values =
            new_group_values(Arc::clone(&self.schema), &GroupClustering::None)?;
        let group_exprs = self
            .group_exprs
            .iter()
            .cloned()
            .map(ArgEvaluator::new)
            .collect();
        let rebound_group_exprs = self
            .rebound_group_exprs
            .iter()
            .cloned()
            .map(ArgEvaluator::new)
            .collect();
        let micro_chunk = shared.target <= 512;
        Ok(LimitedDistinctWorkerState {
            schema: Arc::clone(&self.schema),
            shared,
            direct_int,
            local_values,
            local_cache_disabled: false,
            group_exprs,
            rebound_group_exprs,
            needed_columns: self.needed_columns.clone(),
            group_indices: Vec::new(),
            new_row_indices: Vec::new(),
            seen_new_ids: Vec::new(),
            micro_chunk,
            tracked_bytes: 0,
            reservation,
        })
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) async fn finalize_and_emit(
        &self,
        shared: &SharedLimitedDistinct,
        result_operators: &[Operator],
        workers: usize,
        batch_size: usize,
        memory_pool: &Arc<dyn MemoryPool>,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<Arc<RunMetrics>>,
    ) -> Result<()> {
        if self.fetch == 0 || tx.is_closed() {
            return Ok(());
        }
        let spilled_handoff = {
            let mut global = shared.global.lock();
            if global.radix.is_some() {
                global.flush_to_radix(&tx)?;
                global.group_values.clear_shrink(0);
                if global.table_tracked_bytes > 0 {
                    global.reservation.shrink(global.table_tracked_bytes);
                    global.table_tracked_bytes = 0;
                }
                let store = global.radix.take().expect("radix store");
                let spill = global.spill.take();
                let partial_schema = Arc::clone(&global.partial_schema);
                let has_float_keys = global.has_float_keys;
                let mut input_res = global.reservation.new_empty();
                std::mem::swap(&mut input_res, &mut global.reservation);
                global.table_tracked_bytes = 0;
                Some((store, spill, partial_schema, has_float_keys, input_res))
            } else {
                None
            }
        };

        if let Some((store, spill, partial_schema, has_float_keys, input_res)) =
            spilled_handoff
        {
            let (lim_tx, mut lim_rx) = mpsc::channel(4);
            let merger = Arc::new(DistinctRadixMerger {
                schema: Arc::clone(&self.schema),
                partial_schema,
                has_float_keys,
            });
            let pool = Arc::clone(memory_pool);
            let meas_clone = measurement.clone();
            let emit_task = SpawnedTask::spawn(async move {
                finalize_and_emit_radix(
                    merger,
                    store,
                    input_res,
                    RadixFinalizeConfig {
                        workers,
                        batch_size,
                        memory_pool: &pool,
                        spill,
                        consumer_name: "MorselLimitedDistinctFinalize",
                        result_operators: ResultOpsRef::Empty,
                        measurement: meas_clone,
                        presized_partitions: None,
                        presized_groups: None,
                    },
                    lim_tx,
                )
                .await
            });
            let mut remaining_skip = self.skip;
            let mut remaining_fetch = self.fetch;
            while let Some(mut batch) = lim_rx.recv().await {
                let n = batch.num_rows();
                if n == 0 {
                    continue;
                }
                if remaining_skip >= n {
                    remaining_skip -= n;
                    continue;
                }
                if remaining_skip > 0 {
                    batch = batch.slice(remaining_skip, n - remaining_skip);
                    remaining_skip = 0;
                }
                if batch.num_rows() > remaining_fetch {
                    batch = batch.slice(0, remaining_fetch);
                }
                remaining_fetch -= batch.num_rows();
                emit_finalized_batch(
                    batch,
                    result_operators,
                    batch_size,
                    &tx,
                    measurement.as_deref(),
                )
                .await?;
                if remaining_fetch == 0 {
                    break;
                }
            }
            drop(lim_rx);
            emit_task.join().await.map_err(|e| {
                datafusion_common::exec_datafusion_err!(
                    "LimitedDistinct radix task failed: {e}"
                )
            })??;
            return Ok(());
        }

        let batch_opt = {
            let mut global = shared.global.lock();
            if global.group_values.is_empty() {
                None
            } else {
                let cols = global.group_values.emit(EmitTo::All)?;
                global.sync_reservation();
                Some(RecordBatch::try_new(Arc::clone(&self.schema), cols)?)
            }
        };
        let Some(batch) = batch_opt else {
            return Ok(());
        };
        let total = batch.num_rows();
        if self.skip >= total {
            return Ok(());
        }
        let take_len = (total - self.skip).min(self.fetch);
        if take_len == 0 {
            return Ok(());
        }
        let mut out = batch.slice(self.skip, take_len);
        if out.num_columns() > 0
            && take_len.saturating_mul(2) < total
            && u32::try_from(take_len).is_ok()
        {
            let indices = UInt32Array::from_iter_values(0..take_len as u32);
            let compacted = take_record_batch(&out, &indices)?;
            out = gc_view_batch(&compacted)?;
        }
        emit_finalized_batch(
            out,
            result_operators,
            batch_size,
            &tx,
            measurement.as_deref(),
        )
        .await
    }

    pub(super) fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        apply_expression_roots(&self.group_exprs, f)
    }

    pub(super) fn display_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LimitedDistinctSink[group=[{}], skip={}, fetch={}]",
            self.group_names.join(", "),
            self.skip,
            self.fetch
        )
    }
}

struct DistinctPartitionTable {
    group_values: Box<dyn GroupValues>,
    scratch_ids: Vec<usize>,
    tracked_bytes: usize,
    reservation: MemoryReservation,
}

impl DistinctPartitionTable {
    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.group_values.size();
        if bytes > self.tracked_bytes {
            self.reservation.try_grow(bytes - self.tracked_bytes)?;
        } else if bytes < self.tracked_bytes {
            self.reservation.shrink(self.tracked_bytes - bytes);
        }
        self.tracked_bytes = bytes;
        Ok(())
    }
}

struct DistinctRadixMerger {
    schema: SchemaRef,
    partial_schema: SchemaRef,
    has_float_keys: bool,
}

impl RadixGroupMerger for DistinctRadixMerger {
    type Table = DistinctPartitionTable;

    fn partial_schema(&self) -> &SchemaRef {
        &self.partial_schema
    }

    fn num_group_cols(&self) -> usize {
        self.schema.fields().len()
    }

    fn new_table(&self, reservation: MemoryReservation) -> Result<Self::Table> {
        Ok(self.new_table_with_capacity(reservation, 0)?.0)
    }

    fn new_table_with_capacity(
        &self,
        reservation: MemoryReservation,
        estimated_groups: usize,
    ) -> Result<(Self::Table, bool)> {
        let mut table = DistinctPartitionTable {
            group_values: new_group_values_with_random_state(
                Arc::clone(&self.schema),
                &GroupClustering::None,
                group_random_state(),
            )?,
            scratch_ids: Vec::new(),
            tracked_bytes: 0,
            reservation,
        };
        let mut presized = false;
        if estimated_groups > 0 {
            let est_bytes = estimated_groups.next_power_of_two().saturating_mul(32);
            if table.reservation.try_grow(est_bytes).is_ok() {
                table.reservation.shrink(est_bytes);
                table.group_values.reserve(estimated_groups);
                if table.update_reservation().is_err() {
                    table.group_values.clear_shrink(0);
                    table.reservation.resize(0);
                    table.tracked_bytes = 0;
                } else {
                    presized = true;
                }
            }
        }
        Ok((table, presized))
    }

    fn merge_partial_batch(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
    ) -> Result<()> {
        if batch.num_rows() == 0 {
            return Ok(());
        }
        table
            .group_values
            .intern(batch.columns(), &mut table.scratch_ids)?;
        table.update_reservation()
    }

    fn merge_partial_slice(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let slice = batch.slice(offset, len);
        self.merge_partial_batch(table, &slice)
    }

    fn uses_precomputed_hashes(&self) -> bool {
        distinct_schema_consumes_hashes(self.schema.as_ref())
    }

    fn merge_partial_slice_with_hashes(
        &self,
        table: &mut Self::Table,
        batch: &RecordBatch,
        offset: usize,
        len: usize,
        hashes: &[u64],
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let slice = batch.slice(offset, len);
        table.group_values.intern_with_hashes(
            slice.columns(),
            hashes,
            &mut table.scratch_ids,
        )?;
        table.update_reservation()
    }

    fn hash_partial_batch(
        &self,
        batch: &RecordBatch,
        hashes: &mut Vec<u64>,
    ) -> Result<()> {
        hash_group_columns(batch.columns(), self.has_float_keys, hashes)
    }

    fn table_is_empty(&self, table: &Self::Table) -> bool {
        table.group_values.is_empty()
    }

    fn emit_table<'a>(
        &'a self,
        mut table: Self::Table,
        result_operators: &'a [Operator],
        batch_size: usize,
        tx: &'a mpsc::Sender<RecordBatch>,
        measurement: Option<&'a RunMetrics>,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            if table.group_values.is_empty() || tx.is_closed() {
                return Ok(());
            }
            let cols = table.group_values.emit(EmitTo::All)?;
            let batch = RecordBatch::try_new(Arc::clone(&self.schema), cols)?;
            let batch_bytes = batch.get_array_memory_size();
            let batch_res = table.reservation.new_empty();
            drop(table);
            batch_res.try_grow(batch_bytes)?;
            emit_finalized_batch(batch, result_operators, batch_size, tx, measurement)
                .await?;
            drop(batch_res);
            Ok(())
        })
    }
}

struct SharedDistinctGlobal {
    partial_schema: SchemaRef,
    has_float_keys: bool,
    store_radix_hashes: bool,
    group_values: Box<dyn GroupValues>,
    scratch_ids: Vec<usize>,
    hash_buf: Vec<u64>,
    table_tracked_bytes: usize,
    radix: Option<RadixPartitionStore>,
    spill: Option<SpillContext>,
    reservation: MemoryReservation,
}

impl SharedDistinctGlobal {
    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.group_values.size();
        if bytes > self.table_tracked_bytes {
            self.reservation
                .try_grow(bytes - self.table_tracked_bytes)?;
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
        Ok(())
    }

    fn sync_reservation(&mut self) {
        let bytes = self.group_values.size();
        if bytes > self.table_tracked_bytes {
            self.reservation.grow(bytes - self.table_tracked_bytes);
        } else if bytes < self.table_tracked_bytes {
            self.reservation.shrink(self.table_tracked_bytes - bytes);
        }
        self.table_tracked_bytes = bytes;
    }

    fn check_batch_headroom(&self, est_bytes: usize) -> bool {
        if est_bytes == 0 {
            return true;
        }
        let probe = self.reservation.new_empty();
        probe.try_grow(est_bytes).is_ok()
    }

    fn flush_to_radix(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        if self.group_values.is_empty() {
            return Ok(());
        }
        let (cols, has_hashes) = self
            .group_values
            .emit_with_hashes(EmitTo::All, &mut self.hash_buf)?;
        self.group_values.clear_keeping_capacity();
        if self.group_values.size() >= PREAGG_FLUSH_BYTES / 2 {
            self.group_values.clear_shrink(PREAGG_FLUSH_GROUPS);
        }
        if !has_hashes {
            hash_group_columns(&cols, self.has_float_keys, &mut self.hash_buf)?;
        }
        let batch = RecordBatch::try_new(Arc::clone(&self.partial_schema), cols)?;
        self.sync_reservation();
        let store_hashes = self.store_radix_hashes;
        let radix = self
            .radix
            .get_or_insert_with(|| new_radix_partition_store(store_hashes));
        radix.push_partial_batch(
            batch,
            &self.hash_buf,
            self.table_tracked_bytes,
            &self.reservation,
            self.spill.as_ref(),
            tx,
        )
    }

    fn spill_on_oom(&mut self, tx: &mpsc::Sender<RecordBatch>) -> Result<()> {
        let Some(spill_ctx) = self.spill.clone() else {
            return Err(DataFusionError::ResourcesExhausted(
                "LimitedDistinct spilling is disabled".into(),
            ));
        };
        spill_ctx.mark_spilled();
        if !self.group_values.is_empty() {
            self.flush_to_radix(tx)?;
        }
        self.group_values.clear_shrink(0);
        self.sync_reservation();
        let store_hashes = self.store_radix_hashes;
        let radix = self
            .radix
            .get_or_insert_with(|| new_radix_partition_store(store_hashes));
        radix.spill_all_mem(self.table_tracked_bytes, &self.reservation, &spill_ctx, tx)
    }
}

/// Cap each worker-local `LimitedDistinct` dedup cache at 512 KiB so
/// low-cardinality scans (`AdvEngineID`, `SearchEngineID`, `RegionID`) keep
/// 100% cache hit rates while large-`LIMIT` high-cardinality scans immediately
/// evict worker caches and avoid doubling memory usage under tight pools.
const MAX_LOCAL_DISTINCT_CACHE_BYTES: usize = 512 * 1024;

enum DistinctInsertOutcome {
    Continue,
    Stopped,
    RetryAfterLocalEvict,
}

pub(super) struct SharedLimitedDistinct {
    target: usize,
    stopped: AtomicBool,
    spilled: AtomicBool,
    local_cache_evicted: AtomicBool,
    seed_released: AtomicBool,
    seed_notify: Notify,
    global: Mutex<SharedDistinctGlobal>,
    #[cfg(feature = "parquet")]
    cancel_ready: OnceLock<ReadyReaders>,
}

impl SharedLimitedDistinct {
    #[cfg(feature = "parquet")]
    pub(super) fn attach_parquet_ready(&self, ready: ReadyReaders) {
        let _ = self.cancel_ready.set(ready);
        if self.is_stopped()
            && let Some(r) = self.cancel_ready.get()
        {
            r.cancel();
        }
    }

    #[cfg(feature = "parquet")]
    pub(super) fn is_seed_released(&self) -> bool {
        self.seed_released.load(Ordering::Acquire)
    }

    pub(super) fn release_seed(&self) {
        if !self.seed_released.swap(true, Ordering::AcqRel) {
            self.seed_notify.notify_waiters();
        }
    }

    #[cfg(feature = "parquet")]
    pub(super) async fn wait_seed(&self) {
        while !self.seed_released.load(Ordering::Acquire) && !self.is_stopped() {
            let notified = self.seed_notify.notified();
            if self.seed_released.load(Ordering::Acquire) || self.is_stopped() {
                break;
            }
            notified.await;
        }
    }

    pub(super) fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn is_spilled(&self) -> bool {
        self.spilled.load(Ordering::Acquire)
    }

    fn should_evict_local_cache(&self) -> bool {
        self.local_cache_evicted.load(Ordering::Acquire)
    }

    pub(super) fn trigger_stop(&self) {
        if !self.stopped.swap(true, Ordering::AcqRel) {
            self.release_seed();
            #[cfg(feature = "parquet")]
            if let Some(ready) = self.cancel_ready.get() {
                ready.cancel();
            }
        }
    }

    fn retry_reservation_after_evict(&self) -> Result<bool> {
        if self.is_stopped() {
            return Ok(true);
        }
        let mut g = self.global.lock();
        if self.is_stopped() {
            return Ok(true);
        }
        g.update_reservation()?;
        if g.radix.is_none() && g.group_values.len() >= self.target {
            drop(g);
            self.trigger_stop();
            return Ok(true);
        }
        Ok(false)
    }

    fn insert_new_keys(
        &self,
        new_key_cols: &[ArrayRef],
        tx: &mpsc::Sender<RecordBatch>,
        caller_has_local_cache: bool,
    ) -> Result<DistinctInsertOutcome> {
        if self.is_stopped() {
            return Ok(DistinctInsertOutcome::Stopped);
        }
        let mut g = self.global.lock();
        if self.is_stopped() {
            return Ok(DistinctInsertOutcome::Stopped);
        }
        let num_rows = new_key_cols.first().map_or(0, |a| a.len());
        if num_rows == 0 {
            return Ok(DistinctInsertOutcome::Continue);
        }
        if g.spill.is_some() && !g.group_values.is_empty() {
            let est = arrays_memory_size(new_key_cols)
                .saturating_add(num_rows.saturating_mul(24));
            if !g.check_batch_headroom(est) {
                g.spill_on_oom(tx)?;
                self.spilled.store(true, Ordering::Release);
            }
        }
        let SharedDistinctGlobal {
            group_values,
            scratch_ids,
            ..
        } = &mut *g;
        group_values.intern(new_key_cols, scratch_ids)?;
        if let Err(err) = g.update_reservation() {
            if matches!(err, DataFusionError::ResourcesExhausted(_)) {
                if g.spill.is_some() {
                    let reached_target_before_spill =
                        g.radix.is_none() && g.group_values.len() >= self.target;
                    g.spill_on_oom(tx)?;
                    self.spilled.store(true, Ordering::Release);
                    if reached_target_before_spill {
                        drop(g);
                        self.trigger_stop();
                        return Ok(DistinctInsertOutcome::Stopped);
                    }
                    return Ok(DistinctInsertOutcome::Continue);
                }
                self.local_cache_evicted.store(true, Ordering::Release);
                if caller_has_local_cache {
                    return Ok(DistinctInsertOutcome::RetryAfterLocalEvict);
                }
            }
            return Err(err);
        }
        if g.radix.is_none() && g.group_values.len() >= self.target {
            drop(g);
            self.trigger_stop();
            return Ok(DistinctInsertOutcome::Stopped);
        }
        if g.radix.is_some()
            && (g.group_values.len() >= PREAGG_FLUSH_GROUPS
                || g.table_tracked_bytes >= PREAGG_FLUSH_BYTES)
        {
            g.spill_on_oom(tx)?;
        }
        Ok(DistinctInsertOutcome::Continue)
    }
}

/// Direct integer-key deduplicator for single-column integer `SELECT DISTINCT ... LIMIT K`,
/// avoiding `GroupValuesPrimitive` / `ArgEvaluator` overhead on low-cardinality columns
/// that never hit `K + O`.
enum DirectIntDistinctState {
    Int8 {
        seen: Box<[bool; 256]>,
        has_null: bool,
        count: usize,
    },
    UInt8 {
        seen: Box<[bool; 256]>,
        has_null: bool,
        count: usize,
    },
    Int16 {
        seen: Vec<bool>,
        has_null: bool,
        count: usize,
    },
    UInt16 {
        seen: Vec<bool>,
        has_null: bool,
        count: usize,
    },
    Int32 {
        seen: datafusion_common::HashSet<i32>,
        has_null: bool,
    },
    UInt32 {
        seen: datafusion_common::HashSet<u32>,
        has_null: bool,
    },
    Int64 {
        seen: datafusion_common::HashSet<i64>,
        has_null: bool,
    },
    UInt64 {
        seen: datafusion_common::HashSet<u64>,
        has_null: bool,
    },
}

struct DirectIntDistinctLocal {
    col_idx: usize,
    state: DirectIntDistinctState,
}

impl DirectIntDistinctLocal {
    fn new(col_idx: usize, key_type: IntKeyType) -> Self {
        let state = match key_type {
            IntKeyType::Int8 => DirectIntDistinctState::Int8 {
                seen: Box::new([false; 256]),
                has_null: false,
                count: 0,
            },
            IntKeyType::UInt8 => DirectIntDistinctState::UInt8 {
                seen: Box::new([false; 256]),
                has_null: false,
                count: 0,
            },
            IntKeyType::Int16 => DirectIntDistinctState::Int16 {
                seen: vec![false; 65_536],
                has_null: false,
                count: 0,
            },
            IntKeyType::UInt16 => DirectIntDistinctState::UInt16 {
                seen: vec![false; 65_536],
                has_null: false,
                count: 0,
            },
            IntKeyType::Int32 => DirectIntDistinctState::Int32 {
                seen: datafusion_common::HashSet::new(),
                has_null: false,
            },
            IntKeyType::UInt32 => DirectIntDistinctState::UInt32 {
                seen: datafusion_common::HashSet::new(),
                has_null: false,
            },
            IntKeyType::Int64 => DirectIntDistinctState::Int64 {
                seen: datafusion_common::HashSet::new(),
                has_null: false,
            },
            IntKeyType::UInt64 => DirectIntDistinctState::UInt64 {
                seen: datafusion_common::HashSet::new(),
                has_null: false,
            },
        };
        Self { col_idx, state }
    }

    fn size(&self) -> usize {
        match &self.state {
            DirectIntDistinctState::Int8 { .. }
            | DirectIntDistinctState::UInt8 { .. } => 256,
            DirectIntDistinctState::Int16 { seen, .. }
            | DirectIntDistinctState::UInt16 { seen, .. } => seen.capacity(),
            DirectIntDistinctState::Int32 { seen, .. } => {
                seen.capacity().saturating_mul(8)
            }
            DirectIntDistinctState::UInt32 { seen, .. } => {
                seen.capacity().saturating_mul(8)
            }
            DirectIntDistinctState::Int64 { seen, .. } => {
                seen.capacity().saturating_mul(16)
            }
            DirectIntDistinctState::UInt64 { seen, .. } => {
                seen.capacity().saturating_mul(16)
            }
        }
    }

    /// Scan `arr`, recording newly-seen values and returning `Some(new_keys_array)`
    /// (capped to `target` new keys) if at least one new value was discovered.
    fn scan_array(&mut self, arr: &ArrayRef, target: usize) -> Result<Option<ArrayRef>> {
        macro_rules! scan_dense_small {
            ($arr_ty:ty, $seen:expr, $has_null:expr, $count:expr, $to_idx:expr) => {{
                let a = arr.as_any().downcast_ref::<$arr_ty>().ok_or_else(|| {
                    datafusion_common::internal_datafusion_err!(
                        "DirectIntDistinct array type mismatch"
                    )
                })?;
                let vals = a.values().as_ref();
                let mut new_vals = Vec::new();
                let mut saw_new_null = false;
                if a.null_count() == 0 {
                    for &v in vals {
                        let idx = ($to_idx)(v);
                        // SAFETY: `idx < $seen.len()` (256 or 65536).
                        let slot = unsafe { $seen.get_unchecked_mut(idx) };
                        if !*slot {
                            *slot = true;
                            *$count += 1;
                            new_vals.push(v);
                            if new_vals.len() >= target {
                                break;
                            }
                        }
                    }
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        if a.is_null(i) {
                            if !*$has_null {
                                *$has_null = true;
                                *$count += 1;
                                saw_new_null = true;
                                if new_vals.len() + usize::from(saw_new_null) >= target {
                                    break;
                                }
                            }
                        } else {
                            let idx = ($to_idx)(v);
                            let slot = unsafe { $seen.get_unchecked_mut(idx) };
                            if !*slot {
                                *slot = true;
                                *$count += 1;
                                new_vals.push(v);
                                if new_vals.len() + usize::from(saw_new_null) >= target {
                                    break;
                                }
                            }
                        }
                    }
                }
                if new_vals.is_empty() && !saw_new_null {
                    return Ok(None);
                }
                let total = new_vals.len() + usize::from(saw_new_null);
                let mut nb = saw_new_null.then(|| NullBufferBuilder::new(total));
                if let Some(b) = nb.as_mut() {
                    b.append_n_non_nulls(new_vals.len());
                    b.append_null();
                    new_vals.push(Default::default());
                }
                let nulls = nb.and_then(|mut b| b.finish());
                Ok(Some(
                    Arc::new(<$arr_ty>::new(new_vals.into(), nulls)) as ArrayRef
                ))
            }};
        }

        macro_rules! scan_hash_int {
            ($arr_ty:ty, $seen:expr, $has_null:expr) => {{
                let a = arr.as_any().downcast_ref::<$arr_ty>().ok_or_else(|| {
                    datafusion_common::internal_datafusion_err!(
                        "DirectIntDistinct array type mismatch"
                    )
                })?;
                let vals = a.values().as_ref();
                let mut new_vals = Vec::new();
                let mut saw_new_null = false;
                if a.null_count() == 0 {
                    for &v in vals {
                        if $seen.insert(v) {
                            new_vals.push(v);
                            if new_vals.len() >= target {
                                break;
                            }
                        }
                    }
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        if a.is_null(i) {
                            if !*$has_null {
                                *$has_null = true;
                                saw_new_null = true;
                                if new_vals.len() + usize::from(saw_new_null) >= target {
                                    break;
                                }
                            }
                        } else if $seen.insert(v) {
                            new_vals.push(v);
                            if new_vals.len() + usize::from(saw_new_null) >= target {
                                break;
                            }
                        }
                    }
                }
                if new_vals.is_empty() && !saw_new_null {
                    return Ok(None);
                }
                let total = new_vals.len() + usize::from(saw_new_null);
                let mut nb = saw_new_null.then(|| NullBufferBuilder::new(total));
                if let Some(b) = nb.as_mut() {
                    b.append_n_non_nulls(new_vals.len());
                    b.append_null();
                    new_vals.push(Default::default());
                }
                let nulls = nb.and_then(|mut b| b.finish());
                Ok(Some(
                    Arc::new(<$arr_ty>::new(new_vals.into(), nulls)) as ArrayRef
                ))
            }};
        }

        match &mut self.state {
            DirectIntDistinctState::Int8 {
                seen,
                has_null,
                count,
            } => scan_dense_small!(Int8Array, seen, has_null, count, |v: i8| (v as u8)
                as usize),
            DirectIntDistinctState::UInt8 {
                seen,
                has_null,
                count,
            } => scan_dense_small!(UInt8Array, seen, has_null, count, |v: u8| v as usize),
            DirectIntDistinctState::Int16 {
                seen,
                has_null,
                count,
            } => {
                scan_dense_small!(Int16Array, seen, has_null, count, |v: i16| (v as u16)
                    as usize)
            }
            DirectIntDistinctState::UInt16 {
                seen,
                has_null,
                count,
            } => {
                scan_dense_small!(UInt16Array, seen, has_null, count, |v: u16| v as usize)
            }
            DirectIntDistinctState::Int32 { seen, has_null } => {
                scan_hash_int!(Int32Array, seen, has_null)
            }
            DirectIntDistinctState::UInt32 { seen, has_null } => {
                scan_hash_int!(UInt32Array, seen, has_null)
            }
            DirectIntDistinctState::Int64 { seen, has_null } => {
                scan_hash_int!(Int64Array, seen, has_null)
            }
            DirectIntDistinctState::UInt64 { seen, has_null } => {
                scan_hash_int!(UInt64Array, seen, has_null)
            }
        }
    }
}

pub(super) struct LimitedDistinctWorkerState {
    schema: SchemaRef,
    shared: Arc<SharedLimitedDistinct>,
    direct_int: Option<DirectIntDistinctLocal>,
    local_values: Box<dyn GroupValues>,
    local_cache_disabled: bool,
    group_exprs: Vec<ArgEvaluator>,
    rebound_group_exprs: Vec<ArgEvaluator>,
    needed_columns: Vec<usize>,
    group_indices: Vec<usize>,
    new_row_indices: Vec<u32>,
    seen_new_ids: Vec<bool>,
    micro_chunk: bool,
    tracked_bytes: usize,
    reservation: MemoryReservation,
}

fn collect_new_group_row_indices(
    group_indices: &[usize],
    prev_len: usize,
    new_len: usize,
    max_count: usize,
    seen_new_ids: &mut Vec<bool>,
    out: &mut Vec<u32>,
) {
    out.clear();
    let delta = new_len.saturating_sub(prev_len);
    let mut remaining = delta.min(max_count);
    if remaining == 0 {
        return;
    }
    seen_new_ids.clear();
    seen_new_ids.resize(delta, false);
    for (row_idx, &gid) in group_indices.iter().enumerate() {
        if gid >= prev_len {
            let rel = gid - prev_len;
            if rel < delta && !seen_new_ids[rel] {
                seen_new_ids[rel] = true;
                out.push(row_idx as u32);
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
        }
    }
}

impl LimitedDistinctWorkerState {
    pub(super) fn is_stopped(&self) -> bool {
        self.shared.is_stopped()
    }

    #[cfg(feature = "parquet")]
    pub(super) fn on_parquet_rg_completed(&self) {
        self.shared.release_seed();
    }

    fn evict_local_cache(&mut self) -> Result<()> {
        self.direct_int = None;
        self.local_values =
            new_group_values(Arc::clone(&self.schema), &GroupClustering::None)?;
        self.local_cache_disabled = true;
        self.reservation.free();
        self.tracked_bytes = 0;
        Ok(())
    }

    fn update_reservation(&mut self) -> Result<()> {
        let bytes = if self.local_cache_disabled {
            0
        } else {
            self.direct_int
                .as_ref()
                .map_or_else(|| self.local_values.size(), DirectIntDistinctLocal::size)
        };
        if bytes > MAX_LOCAL_DISTINCT_CACHE_BYTES {
            return Err(DataFusionError::ResourcesExhausted(
                "LimitedDistinct worker cache exceeded cap".into(),
            ));
        }
        if bytes > self.tracked_bytes {
            self.reservation.try_grow(bytes - self.tracked_bytes)?;
        } else if bytes < self.tracked_bytes {
            self.reservation.shrink(self.tracked_bytes - bytes);
        }
        self.tracked_bytes = bytes;
        Ok(())
    }

    fn insert_into_shared(
        &mut self,
        keys: &[ArrayRef],
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        match self
            .shared
            .insert_new_keys(keys, tx, !self.local_cache_disabled)?
        {
            DistinctInsertOutcome::Continue => Ok(false),
            DistinctInsertOutcome::Stopped => Ok(true),
            DistinctInsertOutcome::RetryAfterLocalEvict => {
                self.evict_local_cache()?;
                self.shared.retry_reservation_after_evict()
            }
        }
    }

    /// Consume a batch view, returning `Ok(true)` to continue scanning or
    /// `Ok(false)` once `skip + fetch` distinct groups have been collected.
    pub(super) fn add_view(
        &mut self,
        view: &BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        if self.shared.is_stopped() {
            return Ok(false);
        }
        if view.is_empty() {
            return Ok(true);
        }
        if !self.local_cache_disabled
            && (self.shared.is_spilled() || self.shared.should_evict_local_cache())
        {
            self.evict_local_cache()?;
        }

        // Fast path for single-column integer DISTINCT: direct dense/hash set
        // scan with zero `GroupValuesPrimitive` or `ArgEvaluator` overhead.
        if !self.local_cache_disabled
            && let Some(direct) = self.direct_int.as_mut()
        {
            let col_idx = direct.col_idx;
            let arr = if view.is_all() {
                Arc::clone(view.batch().column(col_idx))
            } else {
                let compact = view.materialize_columns(&[col_idx])?;
                Arc::clone(compact.column(0))
            };
            if let Some(new_keys) = direct.scan_array(&arr, self.shared.target)? {
                match self.update_reservation() {
                    Ok(()) => {
                        if self.insert_into_shared(&[new_keys], tx)? {
                            return Ok(false);
                        }
                    }
                    Err(DataFusionError::ResourcesExhausted(_)) => {
                        // Local cache hit memory cap/ceiling: evict it and let global dedupe.
                        self.evict_local_cache()?;
                        if self.insert_into_shared(&[arr], tx)? {
                            return Ok(false);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            // Release any 1-RG seed gate after the first batch does not stop
            // so low-cardinality scans immediately engage all parallel lanes.
            self.shared.release_seed();
            return Ok(!self.shared.is_stopped());
        }

        let (batch, rebound) = if view.is_all() {
            (view.batch().clone(), false)
        } else {
            (view.materialize_columns(&self.needed_columns)?, true)
        };
        let num_rows = batch.num_rows();
        if num_rows == 0 {
            return Ok(true);
        }

        let mut offset = 0usize;
        while offset < num_rows {
            if self.shared.is_stopped() {
                return Ok(false);
            }
            if !self.local_cache_disabled
                && (self.shared.is_spilled() || self.shared.should_evict_local_cache())
            {
                self.evict_local_cache()?;
            }
            let remaining = self
                .shared
                .target
                .saturating_sub(self.local_values.len())
                .max(1);
            let near_target = !self.local_cache_disabled && remaining <= 256;
            let chunk_len = if !self.shared.is_spilled()
                && (self.micro_chunk || (near_target && offset == 0))
            {
                remaining
                    .saturating_mul(2)
                    .clamp(64, 1024)
                    .min(num_rows - offset)
            } else {
                num_rows - offset
            };
            let chunk = if offset == 0 && chunk_len == num_rows {
                batch.clone()
            } else {
                batch.slice(offset, chunk_len)
            };
            let exprs = if rebound {
                &mut self.rebound_group_exprs
            } else {
                &mut self.group_exprs
            };
            let mut group_cols = Vec::with_capacity(exprs.len());
            for eval in exprs.iter_mut() {
                group_cols.push(eval.evaluate(&chunk)?);
            }

            if self.local_cache_disabled {
                if self.insert_into_shared(&group_cols, tx)? {
                    return Ok(false);
                }
                offset += chunk_len;
                continue;
            }

            let prev_len = self.local_values.len();
            self.local_values
                .intern(&group_cols, &mut self.group_indices)?;
            let new_len = self.local_values.len();
            let added = new_len - prev_len;
            if added > 0 {
                match self.update_reservation() {
                    Ok(()) => {
                        collect_new_group_row_indices(
                            &self.group_indices,
                            prev_len,
                            new_len,
                            self.shared.target,
                            &mut self.seen_new_ids,
                            &mut self.new_row_indices,
                        );
                        if !self.new_row_indices.is_empty() {
                            let take_idx =
                                UInt32Array::from(self.new_row_indices.clone());
                            let new_key_cols: Vec<ArrayRef> = group_cols
                                .iter()
                                .map(|c| Ok(take(c.as_ref(), &take_idx, None)?))
                                .collect::<Result<Vec<_>>>()?;
                            if self.insert_into_shared(&new_key_cols, tx)? {
                                return Ok(false);
                            }
                        }
                    }
                    Err(DataFusionError::ResourcesExhausted(_)) => {
                        // Treat worker-local table as an evictable cache: drop it
                        // to free half of peak memory and let `shared.global` dedupe.
                        self.evict_local_cache()?;
                        if self.insert_into_shared(&group_cols, tx)? {
                            return Ok(false);
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            // If a small probe chunk produced very few new keys, switch to
            // whole-batch interning so low-cardinality scans never slice.
            if chunk_len < num_rows - offset && added <= remaining / 4 {
                self.micro_chunk = false;
            }
            offset += chunk_len;
        }
        // Release any 1-RG seed gate after the first batch completes without stopping.
        self.shared.release_seed();
        Ok(!self.shared.is_stopped())
    }
}

/// Returns `true` if `group_schema` can be keyed with `RowConverter` without
/// floating-point `-0.0`/`NaN` normalization issues for frozen-group aggregation.
pub(super) fn can_freeze_group_schema(group_schema: &SchemaRef) -> bool {
    if has_float_group_type(group_schema) {
        return false;
    }
    let sort_fields: Vec<SortField> = group_schema
        .fields()
        .iter()
        .map(|f| SortField::new(f.data_type().clone()))
        .collect();
    RowConverter::new(sort_fields).is_ok()
}

/// Unordered `GROUP BY ... agg(...) LIMIT K [OFFSET O]` sink that freezes the
/// global set of `K + O` distinct groups as soon as `K + O` groups are observed
/// and then only probes/updates those `K + O` groups for the remainder of the
/// scan (plus pushes a dynamic `IN (...)` filter into `NativeParquet`).
#[derive(Debug)]
pub(super) struct LimitedAggregateSink {
    inner: AggregateSink,
    skip: usize,
    fetch: usize,
    /// When `GROUP BY` is a single integer column and the sole aggregate is
    /// `COUNT(*)`, Phase 1 uses `GroupCountState` directly (matching
    /// `GroupCountSink` speed when unfrozen) and Phase 2 counts straight into
    /// `FastPrimitiveLookup` slots.
    single_int_count: Option<(usize, IntKeyType)>,
}

impl LimitedAggregateSink {
    pub(super) fn try_new_with_context(
        aggregate: &Aggregate,
        input_schema: &SchemaRef,
        session: &dyn Session,
        planning_ctx: &PhysicalPlanningContext,
        skip: usize,
        fetch: usize,
    ) -> Result<std::result::Result<Option<Self>, String>> {
        if aggregate.group_expr.is_empty() || aggregate.aggr_expr.is_empty() {
            return internal_err!(
                "LimitedAggregateSink requires non-empty group_expr and aggr_expr"
            );
        }
        let inner = match AggregateSink::try_new_with_context(
            aggregate,
            input_schema,
            session,
            planning_ctx,
        )? {
            Ok(s) => s,
            Err(reason) => return Ok(Err(reason)),
        };
        if fetch > 0
            && (inner.aggr_exprs.iter().any(|a| a.is_distinct())
                || !inner
                    .group_schema
                    .as_ref()
                    .is_some_and(can_freeze_group_schema))
        {
            return Ok(Ok(None));
        }
        let single_int_count = if inner.group_exprs.len() == 1
            && inner.plan.phys_aggrs.len() == 1
            && matches!(inner.plan.phys_aggrs[0].kind, PhysAggKind::CountStar)
            && inner.plan.output_plan.len() == 1
            && matches!(
                inner.plan.output_plan[0],
                OutputAggPlan::Direct { phys_idx: 0 }
            )
            && let Some(col) = inner.group_exprs[0].downcast_ref::<Column>()
            && let Some(gs) = inner.group_schema.as_ref()
            && let Some(kt) = IntKeyType::from_data_type(gs.field(0).data_type())
        {
            Some((col.index(), kt))
        } else {
            None
        };
        Ok(Ok(Some(Self {
            inner,
            skip,
            fetch,
            single_int_count,
        })))
    }

    pub(super) fn schema(&self) -> &SchemaRef {
        &self.inner.schema
    }

    #[cfg(feature = "parquet")]
    pub(super) fn group_exprs(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.inner.group_exprs
    }

    pub(super) fn partial_schema(&self) -> Option<SchemaRef> {
        let group_schema = self.inner.group_schema.as_ref()?;
        let mut fields: Vec<Arc<Field>> = group_schema
            .fields()
            .iter()
            .map(|f| Arc::new((**f).clone().with_nullable(true)))
            .collect();
        for (i, phys) in self.inner.plan.phys_aggrs.iter().enumerate() {
            for (j, dt) in phys.state_types.iter().enumerate() {
                fields.push(Arc::new(Field::new(format!("s_{i}_{j}"), dt.clone(), true)));
            }
        }
        Some(Arc::new(Schema::new(fields)))
    }

    pub(super) fn fetch(&self) -> usize {
        self.fetch
    }

    pub(super) fn target(&self) -> usize {
        self.skip.saturating_add(self.fetch)
    }

    pub(super) fn new_shared(
        &self,
        reservation: MemoryReservation,
        can_spill: bool,
        #[cfg(feature = "parquet")] dynamic_filter_binding: Option<
            &FrozenGroupFilterBinding,
        >,
    ) -> Result<Arc<SharedFrozenGroups>> {
        let group_schema = Arc::clone(
            self.inner
                .group_schema
                .as_ref()
                .expect("limited aggregate group_schema"),
        );
        let candidate_gv =
            new_group_values(Arc::clone(&group_schema), &GroupClustering::None)?;
        #[cfg(feature = "parquet")]
        let dynamic_filter = dynamic_filter_binding.map(|binding| {
            let expr = Arc::new(DynamicFilterPhysicalExpr::new(
                vec![Arc::new(binding.scan_column.clone()) as Arc<dyn PhysicalExpr>],
                Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
            ));
            FrozenDynamicFilterState {
                group_key_idx: binding.group_key_idx,
                scan_column: binding.scan_column.clone(),
                scan_schema: Arc::clone(&binding.scan_schema),
                expr,
            }
        });
        let frozen_reservation = reservation.new_empty();
        Ok(Arc::new(SharedFrozenGroups {
            target: self.target(),
            group_schema,
            can_spill,
            frozen: OnceLock::new(),
            frozen_reservation: Mutex::new(frozen_reservation),
            candidates: Mutex::new(Some(SharedCandidateKeys {
                group_values: candidate_gv,
                scratch_ids: Vec::new(),
                tracked_bytes: 0,
                reservation,
            })),
            #[cfg(feature = "parquet")]
            dynamic_filter,
        }))
    }

    pub(super) fn new_worker_state(
        &self,
        shared: Arc<SharedFrozenGroups>,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> Result<LimitedAggregateWorkerState> {
        let phase = if let Some((key_col_idx, key_type)) = self.single_int_count {
            let state = GroupCountState::new_with_spill(key_type, reservation, spill);
            LimitedAggPhase::CollectingIntCount {
                state: Box::new(state),
                key_col_idx,
            }
        } else {
            let state = self
                .inner
                .new_grouped_state_with_spill(reservation, spill)?;
            LimitedAggPhase::Collecting {
                state: Box::new(state),
                new_row_indices: Vec::new(),
                seen_new_ids: Vec::new(),
            }
        };
        let single_key_col_idx = if self.inner.group_exprs.len() == 1 {
            self.inner.group_exprs[0]
                .downcast_ref::<Column>()
                .map(Column::index)
        } else {
            None
        };
        let two_key_col_indices = if self.inner.group_exprs.len() == 2
            && let (Some(c0), Some(c1)) = (
                self.inner.group_exprs[0].downcast_ref::<Column>(),
                self.inner.group_exprs[1].downcast_ref::<Column>(),
            ) {
            Some((c0.index(), c1.index()))
        } else {
            None
        };
        Ok(LimitedAggregateWorkerState {
            shared,
            phase,
            plan: (*self.inner.plan).clone(),
            group_exprs: self.inner.group_exprs.clone(),
            rebound_group_exprs: self.inner.rebound_group_exprs.clone(),
            needed_columns: self.inner.needed_columns.clone(),
            single_key_col_idx,
            two_key_col_indices,
            all_count_star: !self.inner.plan.phys_aggrs.is_empty()
                && self
                    .inner
                    .plan
                    .phys_aggrs
                    .iter()
                    .all(|p| matches!(p.kind, PhysAggKind::CountStar)),
        })
    }

    pub(super) fn new_combiner(
        &self,
        shared: Arc<SharedFrozenGroups>,
        reservation: MemoryReservation,
        spill: Option<SpillContext>,
    ) -> Result<LimitedAggregateCombiner> {
        let sink_spill = spill.clone();
        let frozen_reservation = reservation.new_empty();
        let (unfrozen, unfrozen_int_count) =
            if let Some((_, key_type)) = self.single_int_count {
                let dummy_res = reservation.new_empty();
                let gc = GroupCountState::new_with_spill(key_type, reservation, spill);
                let g = self.inner.new_grouped_state_with_spill(dummy_res, None)?;
                (g, Some(gc))
            } else {
                let g = self
                    .inner
                    .new_grouped_state_with_spill(reservation, spill)?;
                (g, None)
            };
        Ok(LimitedAggregateCombiner {
            schema: Arc::clone(&self.inner.schema),
            group_schema: Arc::clone(
                self.inner
                    .group_schema
                    .as_ref()
                    .expect("limited aggregate group_schema"),
            ),
            plan: (*self.inner.plan).clone(),
            state_col_counts: self
                .inner
                .plan
                .phys_aggrs
                .iter()
                .map(|p| p.state_types.len())
                .collect(),
            has_float_keys: self.inner.has_float_keys,
            skip: self.skip,
            fetch: self.fetch,
            shared,
            sink_spill,
            unfrozen,
            unfrozen_int_count,
            frozen_accs: None,
            frozen_reservation,
            frozen_has_updates: false,
        })
    }

    pub(super) fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }

    pub(super) fn display_summary(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "LimitedAggregateSink[group=[{}], aggr=[",
            self.inner.group_names.join(", ")
        )?;
        for (i, aggr) in self.inner.aggr_exprs.iter().enumerate() {
            if i > 0 {
                write!(f, ", ")?;
            }
            write!(f, "{}", aggr.name())?;
        }
        write!(f, "], skip={}, fetch={}]", self.skip, self.fetch)
    }
}

const EMPTY_SLOT: u16 = u16::MAX;
const MAX_DENSE_LUT_SPAN: i128 = 65_535;

#[inline]
fn hash_i64_fast(v: i64) -> usize {
    ((v as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
}

#[inline]
fn hash_i128_fast(v: i128) -> usize {
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    ((lo ^ hi.wrapping_mul(0x9e37_79b9_7f4a_7c15)).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        >> 32) as usize
}

enum FastPrimTable {
    /// Dense direct lookup table for small ranges (`max - min <= 65_535`, e.g.
    /// `Int8`, `UInt8`, `Int16`, `UInt16`, `Date32`, narrow `Int32`/`Int64`).
    DenseLut {
        min: i128,
        lut: Vec<u16>,
        null_slot: Option<u16>,
    },
    /// L1-cache-resident flat open-addressed table for 64-bit-representable primitives.
    FlatHash64 {
        keys: Vec<i64>,
        slots: Vec<u16>,
        mask: usize,
        null_slot: Option<u16>,
    },
    /// Flat open-addressed table for `UInt64` and `Decimal128`.
    FlatHash128 {
        keys: Vec<i128>,
        slots: Vec<u16>,
        mask: usize,
        null_slot: Option<u16>,
    },
}

impl FastPrimTable {
    fn from_pairs(pairs: &[(i128, u16)], null_slot: Option<u16>, wide_128: bool) -> Self {
        if let (Some(&min), Some(&max)) = (
            pairs.iter().map(|(v, _)| v).min(),
            pairs.iter().map(|(v, _)| v).max(),
        ) && let Some(span) = max.checked_sub(min)
            && span <= MAX_DENSE_LUT_SPAN
        {
            let mut lut = vec![EMPTY_SLOT; (span as usize) + 1];
            for &(v, slot) in pairs {
                let idx = (v - min) as usize;
                if lut[idx] == EMPTY_SLOT {
                    lut[idx] = slot;
                }
            }
            return Self::DenseLut {
                min,
                lut,
                null_slot,
            };
        }

        let cap = pairs.len().saturating_mul(2).next_power_of_two().max(8);
        let mask = cap - 1;
        if wide_128 {
            let mut keys = vec![0i128; cap];
            let mut slots = vec![EMPTY_SLOT; cap];
            for &(v, slot) in pairs {
                let mut pos = hash_i128_fast(v) & mask;
                loop {
                    if slots[pos] == EMPTY_SLOT {
                        keys[pos] = v;
                        slots[pos] = slot;
                        break;
                    }
                    if keys[pos] == v {
                        break;
                    }
                    pos = (pos + 1) & mask;
                }
            }
            Self::FlatHash128 {
                keys,
                slots,
                mask,
                null_slot,
            }
        } else {
            let mut keys = vec![0i64; cap];
            let mut slots = vec![EMPTY_SLOT; cap];
            for &(v, slot) in pairs {
                let k = v as i64;
                let mut pos = hash_i64_fast(k) & mask;
                loop {
                    if slots[pos] == EMPTY_SLOT {
                        keys[pos] = k;
                        slots[pos] = slot;
                        break;
                    }
                    if keys[pos] == k {
                        break;
                    }
                    pos = (pos + 1) & mask;
                }
            }
            Self::FlatHash64 {
                keys,
                slots,
                mask,
                null_slot,
            }
        }
    }

    fn memory_size(&self) -> usize {
        match self {
            Self::DenseLut { lut, .. } => lut.capacity().saturating_mul(size_of::<u16>()),
            Self::FlatHash64 { keys, slots, .. } => keys
                .capacity()
                .saturating_mul(size_of::<i64>())
                .saturating_add(slots.capacity().saturating_mul(size_of::<u16>())),
            Self::FlatHash128 { keys, slots, .. } => keys
                .capacity()
                .saturating_mul(size_of::<i128>())
                .saturating_add(slots.capacity().saturating_mul(size_of::<u16>())),
        }
    }

    #[inline]
    fn null_slot(&self) -> Option<u16> {
        match self {
            Self::DenseLut { null_slot, .. }
            | Self::FlatHash64 { null_slot, .. }
            | Self::FlatHash128 { null_slot, .. } => *null_slot,
        }
    }

    #[inline]
    fn lookup_i64(&self, v: i64) -> u16 {
        match self {
            Self::DenseLut { min, lut, .. } => {
                if let Some(diff) = (v as i128).checked_sub(*min)
                    && diff >= 0
                    && diff < lut.len() as i128
                {
                    unsafe { *lut.get_unchecked(diff as usize) }
                } else {
                    EMPTY_SLOT
                }
            }
            Self::FlatHash64 {
                keys, slots, mask, ..
            } => {
                let mut pos = hash_i64_fast(v) & *mask;
                loop {
                    let s = unsafe { *slots.get_unchecked(pos) };
                    if s == EMPTY_SLOT {
                        return EMPTY_SLOT;
                    }
                    if unsafe { *keys.get_unchecked(pos) } == v {
                        return s;
                    }
                    pos = (pos + 1) & *mask;
                }
            }
            Self::FlatHash128 { .. } => self.lookup_i128(v as i128),
        }
    }

    #[inline]
    fn lookup_i128(&self, v: i128) -> u16 {
        match self {
            Self::DenseLut { min, lut, .. } => {
                if let Some(diff) = v.checked_sub(*min)
                    && diff >= 0
                    && diff < lut.len() as i128
                {
                    unsafe { *lut.get_unchecked(diff as usize) }
                } else {
                    EMPTY_SLOT
                }
            }
            Self::FlatHash128 {
                keys, slots, mask, ..
            } => {
                let mut pos = hash_i128_fast(v) & *mask;
                loop {
                    let s = unsafe { *slots.get_unchecked(pos) };
                    if s == EMPTY_SLOT {
                        return EMPTY_SLOT;
                    }
                    if unsafe { *keys.get_unchecked(pos) } == v {
                        return s;
                    }
                    pos = (pos + 1) & *mask;
                }
            }
            Self::FlatHash64 { .. } => self.lookup_i64(v as i64),
        }
    }
}

/// Fast O(1) lookup table for primitive integer, date, time, timestamp,
/// duration, and decimal128 group keys (`num_groups <= 4096`).
/// Used both as a direct value->slot map for single-column frozen keys (no
/// `RowConverter` or `HashMap<Vec<u8>>`) and as a first-column pre-filter for
/// multi-column frozen keys.
struct FastPrimitiveLookup {
    data_type: DataType,
    table: FastPrimTable,
}

trait PrimLookupVal: Copy {
    fn to_i64(self) -> i64;
    fn to_i128(self) -> i128;
}

impl PrimLookupVal for i64 {
    #[inline]
    fn to_i64(self) -> i64 {
        self
    }

    #[inline]
    fn to_i128(self) -> i128 {
        self as i128
    }
}

impl PrimLookupVal for i128 {
    #[inline]
    fn to_i64(self) -> i64 {
        self as i64
    }

    #[inline]
    fn to_i128(self) -> i128 {
        self
    }
}

macro_rules! dispatch_prim_array {
    ($col:expr, $dt:expr, $arr:ident, $to_val:ident, $wide:ident => $body:expr) => {
        match $dt {
            DataType::Int8 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Int8Type>>()?;
                let $to_val = |v: i8| v as i64;
                let $wide = false;
                $body
            }
            DataType::UInt8 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<UInt8Type>>()?;
                let $to_val = |v: u8| v as i64;
                let $wide = false;
                $body
            }
            DataType::Int16 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Int16Type>>()?;
                let $to_val = |v: i16| v as i64;
                let $wide = false;
                $body
            }
            DataType::UInt16 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<UInt16Type>>()?;
                let $to_val = |v: u16| v as i64;
                let $wide = false;
                $body
            }
            DataType::Int32 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Int32Type>>()?;
                let $to_val = |v: i32| v as i64;
                let $wide = false;
                $body
            }
            DataType::UInt32 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<UInt32Type>>()?;
                let $to_val = |v: u32| v as i64;
                let $wide = false;
                $body
            }
            DataType::Int64 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Int64Type>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Date32 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Date32Type>>()?;
                let $to_val = |v: i32| v as i64;
                let $wide = false;
                $body
            }
            DataType::Date64 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<Date64Type>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Time32(TimeUnit::Second) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<Time32SecondType>>()?;
                let $to_val = |v: i32| v as i64;
                let $wide = false;
                $body
            }
            DataType::Time32(TimeUnit::Millisecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<Time32MillisecondType>>()?;
                let $to_val = |v: i32| v as i64;
                let $wide = false;
                $body
            }
            DataType::Time64(TimeUnit::Microsecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<Time64MicrosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Time64(TimeUnit::Nanosecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<Time64NanosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Timestamp(TimeUnit::Second, _) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<TimestampSecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Timestamp(TimeUnit::Millisecond, _) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<TimestampMillisecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Timestamp(TimeUnit::Microsecond, _) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<TimestampMicrosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Timestamp(TimeUnit::Nanosecond, _) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<TimestampNanosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Duration(TimeUnit::Second) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<DurationSecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Duration(TimeUnit::Millisecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<DurationMillisecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Duration(TimeUnit::Microsecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<DurationMicrosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::Duration(TimeUnit::Nanosecond) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<DurationNanosecondType>>()?;
                let $to_val = |v: i64| v;
                let $wide = false;
                $body
            }
            DataType::UInt64 => {
                let $arr = $col.as_any().downcast_ref::<PrimitiveArray<UInt64Type>>()?;
                let $to_val = |v: u64| v as i128;
                let $wide = true;
                $body
            }
            DataType::Decimal128(_, _) => {
                let $arr = $col
                    .as_any()
                    .downcast_ref::<PrimitiveArray<Decimal128Type>>()?;
                let $to_val = |v: i128| v;
                let $wide = true;
                $body
            }
            _ => return None,
        }
    };
}

impl FastPrimitiveLookup {
    fn try_new(col0: &ArrayRef, num_groups: usize) -> Option<Self> {
        if num_groups == 0 || num_groups >= EMPTY_SLOT as usize {
            return None;
        }
        let dt = col0.data_type().clone();
        let mut pairs: Vec<(i128, u16)> = Vec::with_capacity(num_groups);
        let mut null_slot: Option<u16> = None;
        let wide_128: bool = dispatch_prim_array!(col0, &dt, arr, to_val, wide => {
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    if null_slot.is_none() {
                        null_slot = Some(i as u16);
                    }
                } else {
                    pairs.push((to_val(arr.value(i)).to_i128(), i as u16));
                }
            }
            wide
        });
        let table = FastPrimTable::from_pairs(&pairs, null_slot, wide_128);
        Some(Self {
            data_type: dt,
            table,
        })
    }

    fn memory_size(&self) -> usize {
        self.table.memory_size()
    }

    /// Increment `counts[slot] += 1` directly in place for single-column
    /// `COUNT(*)` frozen aggregation. Returns `Some(any_matched)` on type match.
    fn count_into_slots(&self, col0: &ArrayRef, counts: &mut [i64]) -> Option<bool> {
        let null_slot = self.table.null_slot();
        let mut any = false;
        dispatch_prim_array!(col0, &self.data_type, arr, to_val, wide => {
            let vals = arr.values().as_ref();
            if !wide {
                if arr.null_count() == 0 {
                    for &v in vals {
                        let s = self.table.lookup_i64(to_val(v).to_i64());
                        if s != EMPTY_SLOT {
                            // SAFETY: `s < num_groups <= counts.len()`.
                            unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                            any = true;
                        }
                    }
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        let s = if arr.is_null(i) {
                            null_slot.unwrap_or(EMPTY_SLOT)
                        } else {
                            self.table.lookup_i64(to_val(v).to_i64())
                        };
                        if s != EMPTY_SLOT {
                            unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                            any = true;
                        }
                    }
                }
            } else if arr.null_count() == 0 {
                for &v in vals {
                    let s = self.table.lookup_i128(to_val(v).to_i128());
                    if s != EMPTY_SLOT {
                        unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                        any = true;
                    }
                }
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    let s = if arr.is_null(i) {
                        null_slot.unwrap_or(EMPTY_SLOT)
                    } else {
                        self.table.lookup_i128(to_val(v).to_i128())
                    };
                    if s != EMPTY_SLOT {
                        unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                        any = true;
                    }
                }
            }
            Some(any)
        })
    }

    /// Populate `(matched_rows, matched_groups)` directly for single-column
    /// primitive keys without `RowConverter` or `HashMap<Vec<u8>>`.
    fn match_slots(
        &self,
        col0: &ArrayRef,
        matched_rows: &mut Vec<u32>,
        matched_groups: &mut Vec<usize>,
    ) -> Option<()> {
        matched_rows.clear();
        matched_groups.clear();
        let null_slot = self.table.null_slot();
        dispatch_prim_array!(col0, &self.data_type, arr, to_val, wide => {
            let vals = arr.values().as_ref();
            if !wide {
                if arr.null_count() == 0 {
                    for (i, &v) in vals.iter().enumerate() {
                        let s = self.table.lookup_i64(to_val(v).to_i64());
                        if s != EMPTY_SLOT {
                            matched_rows.push(i as u32);
                            matched_groups.push(s as usize);
                        }
                    }
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        let s = if arr.is_null(i) {
                            null_slot.unwrap_or(EMPTY_SLOT)
                        } else {
                            self.table.lookup_i64(to_val(v).to_i64())
                        };
                        if s != EMPTY_SLOT {
                            matched_rows.push(i as u32);
                            matched_groups.push(s as usize);
                        }
                    }
                }
            } else if arr.null_count() == 0 {
                for (i, &v) in vals.iter().enumerate() {
                    let s = self.table.lookup_i128(to_val(v).to_i128());
                    if s != EMPTY_SLOT {
                        matched_rows.push(i as u32);
                        matched_groups.push(s as usize);
                    }
                }
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    let s = if arr.is_null(i) {
                        null_slot.unwrap_or(EMPTY_SLOT)
                    } else {
                        self.table.lookup_i128(to_val(v).to_i128())
                    };
                    if s != EMPTY_SLOT {
                        matched_rows.push(i as u32);
                        matched_groups.push(s as usize);
                    }
                }
            }
            Some(())
        })
    }

    /// Filter candidate row indices for multi-column frozen keys based on
    /// column 0 membership.
    fn filter_matching_rows(
        &self,
        col0: &ArrayRef,
        out_rows: &mut Vec<u32>,
    ) -> Option<()> {
        out_rows.clear();
        let has_null = self.table.null_slot().is_some();
        dispatch_prim_array!(col0, &self.data_type, arr, to_val, wide => {
            let vals = arr.values().as_ref();
            if !wide {
                if arr.null_count() == 0 {
                    for (i, &v) in vals.iter().enumerate() {
                        if self.table.lookup_i64(to_val(v).to_i64()) != EMPTY_SLOT {
                            out_rows.push(i as u32);
                        }
                    }
                } else {
                    for (i, &v) in vals.iter().enumerate() {
                        if arr.is_null(i) {
                            if has_null {
                                out_rows.push(i as u32);
                            }
                        } else if self.table.lookup_i64(to_val(v).to_i64()) != EMPTY_SLOT {
                            out_rows.push(i as u32);
                        }
                    }
                }
            } else if arr.null_count() == 0 {
                for (i, &v) in vals.iter().enumerate() {
                    if self.table.lookup_i128(to_val(v).to_i128()) != EMPTY_SLOT {
                        out_rows.push(i as u32);
                    }
                }
            } else {
                for (i, &v) in vals.iter().enumerate() {
                    if arr.is_null(i) {
                        if has_null {
                            out_rows.push(i as u32);
                        }
                    } else if self.table.lookup_i128(to_val(v).to_i128()) != EMPTY_SLOT {
                        out_rows.push(i as u32);
                    }
                }
            }
            Some(())
        })
    }
}

#[inline]
fn hash_bytes_fast(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    let mut h = (len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut i = 0usize;
    while i + 8 <= len {
        let chunk = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        h = (h ^ chunk).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        i += 8;
    }
    if i < len {
        let mut tail = 0u64;
        for (shift, &b) in bytes[i..].iter().enumerate() {
            tail |= (b as u64) << (shift * 8);
        }
        h = (h ^ tail).wrapping_mul(0x94d0_49bb_1331_11eb);
    }
    h ^ (h >> 31)
}

#[inline]
fn hash_pair_i64_fast(k0: i64, k1: i64, nm: u8) -> usize {
    let h = (k0 as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ (k1 as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ (nm as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((h ^ (h >> 32)).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 32) as usize
}

/// Fast L1-cache flat open-addressed lookup table for single-column string /
/// binary frozen keys (`Utf8`, `LargeUtf8`, `Utf8View`, `Binary`, `LargeBinary`,
/// `BinaryView`), eliminating `RowConverter` + `HashMap<Vec<u8>>` overhead.
struct FastBytesLookup {
    data_type: DataType,
    arena: Vec<u8>,
    hashes: Vec<u64>,
    offsets: Vec<u32>,
    lens: Vec<u32>,
    slots: Vec<u16>,
    mask: usize,
    empty_slot: Option<u16>,
    null_slot: Option<u16>,
}

macro_rules! dispatch_bytes_array {
    ($col:expr, $dt:expr, $arr:ident, $get_bytes:ident => $body:expr) => {
        match $dt {
            DataType::Utf8 => {
                let $arr = $col.as_any().downcast_ref::<StringArray>()?;
                #[inline]
                fn $get_bytes(a: &StringArray, i: usize) -> &[u8] {
                    a.value(i).as_bytes()
                }
                $body
            }
            DataType::LargeUtf8 => {
                let $arr = $col.as_any().downcast_ref::<LargeStringArray>()?;
                #[inline]
                fn $get_bytes(a: &LargeStringArray, i: usize) -> &[u8] {
                    a.value(i).as_bytes()
                }
                $body
            }
            DataType::Utf8View => {
                let $arr = $col.as_any().downcast_ref::<StringViewArray>()?;
                #[inline]
                fn $get_bytes(a: &StringViewArray, i: usize) -> &[u8] {
                    a.value(i).as_bytes()
                }
                $body
            }
            DataType::Binary => {
                let $arr = $col.as_any().downcast_ref::<BinaryArray>()?;
                #[inline]
                fn $get_bytes(a: &BinaryArray, i: usize) -> &[u8] {
                    a.value(i)
                }
                $body
            }
            DataType::LargeBinary => {
                let $arr = $col.as_any().downcast_ref::<LargeBinaryArray>()?;
                #[inline]
                fn $get_bytes(a: &LargeBinaryArray, i: usize) -> &[u8] {
                    a.value(i)
                }
                $body
            }
            DataType::BinaryView => {
                let $arr = $col.as_any().downcast_ref::<BinaryViewArray>()?;
                #[inline]
                fn $get_bytes(a: &BinaryViewArray, i: usize) -> &[u8] {
                    a.value(i)
                }
                $body
            }
            _ => return None,
        }
    };
}

impl FastBytesLookup {
    fn try_new(col0: &ArrayRef, num_groups: usize) -> Option<Self> {
        if num_groups == 0 || num_groups >= EMPTY_SLOT as usize {
            return None;
        }
        let dt = col0.data_type().clone();
        let cap = num_groups.saturating_mul(2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut arena = Vec::new();
        let mut hashes = vec![0u64; cap];
        let mut offsets = vec![0u32; cap];
        let mut lens = vec![0u32; cap];
        let mut slots = vec![EMPTY_SLOT; cap];
        let mut empty_slot: Option<u16> = None;
        let mut null_slot: Option<u16> = None;

        dispatch_bytes_array!(col0, &dt, arr, get_bytes => {
            for i in 0..arr.len() {
                if arr.is_null(i) {
                    if null_slot.is_none() {
                        null_slot = Some(i as u16);
                    }
                    continue;
                }
                let bytes = get_bytes(arr, i);
                if bytes.is_empty() {
                    if empty_slot.is_none() {
                        empty_slot = Some(i as u16);
                    }
                    continue;
                }
                let offset = u32::try_from(arena.len()).ok()?;
                let len = u32::try_from(bytes.len()).ok()?;
                let h = hash_bytes_fast(bytes);
                let mut pos = (h as usize) & mask;
                loop {
                    if slots[pos] == EMPTY_SLOT {
                        arena.extend_from_slice(bytes);
                        hashes[pos] = h;
                        offsets[pos] = offset;
                        lens[pos] = len;
                        slots[pos] = i as u16;
                        break;
                    }
                    if hashes[pos] == h && lens[pos] == len {
                        let o = offsets[pos] as usize;
                        if &arena[o..o + len as usize] == bytes {
                            break;
                        }
                    }
                    pos = (pos + 1) & mask;
                }
            }
        });
        Some(Self {
            data_type: dt,
            arena,
            hashes,
            offsets,
            lens,
            slots,
            mask,
            empty_slot,
            null_slot,
        })
    }

    fn memory_size(&self) -> usize {
        self.arena
            .capacity()
            .saturating_add(self.hashes.capacity().saturating_mul(size_of::<u64>()))
            .saturating_add(self.offsets.capacity().saturating_mul(size_of::<u32>()))
            .saturating_add(self.lens.capacity().saturating_mul(size_of::<u32>()))
            .saturating_add(self.slots.capacity().saturating_mul(size_of::<u16>()))
    }

    #[inline]
    fn lookup_bytes(&self, bytes: &[u8]) -> u16 {
        if bytes.is_empty() {
            return self.empty_slot.unwrap_or(EMPTY_SLOT);
        }
        let h = hash_bytes_fast(bytes);
        let len = bytes.len() as u32;
        let mut pos = (h as usize) & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(pos) };
            if s == EMPTY_SLOT {
                return EMPTY_SLOT;
            }
            if unsafe { *self.hashes.get_unchecked(pos) } == h
                && unsafe { *self.lens.get_unchecked(pos) } == len
            {
                let o = unsafe { *self.offsets.get_unchecked(pos) } as usize;
                if unsafe { self.arena.get_unchecked(o..o + bytes.len()) } == bytes {
                    return s;
                }
            }
            pos = (pos + 1) & self.mask;
        }
    }

    fn count_into_slots(&self, col0: &ArrayRef, counts: &mut [i64]) -> Option<bool> {
        let null_slot = self.null_slot;
        let mut any = false;
        dispatch_bytes_array!(col0, &self.data_type, arr, get_bytes => {
            if arr.null_count() == 0 {
                for i in 0..arr.len() {
                    let s = self.lookup_bytes(get_bytes(arr, i));
                    if s != EMPTY_SLOT {
                        unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                        any = true;
                    }
                }
            } else {
                for i in 0..arr.len() {
                    let s = if arr.is_null(i) {
                        null_slot.unwrap_or(EMPTY_SLOT)
                    } else {
                        self.lookup_bytes(get_bytes(arr, i))
                    };
                    if s != EMPTY_SLOT {
                        unsafe { *counts.get_unchecked_mut(s as usize) += 1 };
                        any = true;
                    }
                }
            }
            Some(any)
        })
    }

    fn match_slots(
        &self,
        col0: &ArrayRef,
        matched_rows: &mut Vec<u32>,
        matched_groups: &mut Vec<usize>,
    ) -> Option<()> {
        matched_rows.clear();
        matched_groups.clear();
        let null_slot = self.null_slot;
        dispatch_bytes_array!(col0, &self.data_type, arr, get_bytes => {
            if arr.null_count() == 0 {
                for i in 0..arr.len() {
                    let s = self.lookup_bytes(get_bytes(arr, i));
                    if s != EMPTY_SLOT {
                        matched_rows.push(i as u32);
                        matched_groups.push(s as usize);
                    }
                }
            } else {
                for i in 0..arr.len() {
                    let s = if arr.is_null(i) {
                        null_slot.unwrap_or(EMPTY_SLOT)
                    } else {
                        self.lookup_bytes(get_bytes(arr, i))
                    };
                    if s != EMPTY_SLOT {
                        matched_rows.push(i as u32);
                        matched_groups.push(s as usize);
                    }
                }
            }
            Some(())
        })
    }
}

/// Zero-copy borrowed slice over any `<= 64-bit` signed/unsigned/temporal Arrow
/// primitive array, allowing `FastTwoPrimLookup` to probe arbitrary 2-column
/// primitive pairs with zero allocations or `RowConverter` serialization.
enum PrimI64Slice<'a> {
    Int8(&'a [i8]),
    UInt8(&'a [u8]),
    Int16(&'a [i16]),
    UInt16(&'a [u16]),
    Int32(&'a [i32]),
    UInt32(&'a [u32]),
    Int64(&'a [i64]),
}

impl<'a> PrimI64Slice<'a> {
    fn from_array(col: &'a ArrayRef, dt: &DataType) -> Option<Self> {
        match dt {
            DataType::Int8 => Some(Self::Int8(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Int8Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::UInt8 => Some(Self::UInt8(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<UInt8Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Int16 => Some(Self::Int16(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Int16Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::UInt16 => Some(Self::UInt16(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<UInt16Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Int32 => Some(Self::Int32(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Int32Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::UInt32 => Some(Self::UInt32(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<UInt32Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Int64 => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Int64Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Date32 => Some(Self::Int32(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Date32Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Date64 => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Date64Type>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Time32(TimeUnit::Second) => Some(Self::Int32(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Time32SecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Time32(TimeUnit::Millisecond) => Some(Self::Int32(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Time32MillisecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Time64(TimeUnit::Microsecond) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Time64MicrosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Time64(TimeUnit::Nanosecond) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<Time64NanosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Timestamp(TimeUnit::Second, _) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<TimestampSecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Timestamp(TimeUnit::Millisecond, _) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<TimestampMillisecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Timestamp(TimeUnit::Microsecond, _) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<TimestampMicrosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Timestamp(TimeUnit::Nanosecond, _) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<TimestampNanosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Duration(TimeUnit::Second) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<DurationSecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Duration(TimeUnit::Millisecond) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<DurationMillisecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Duration(TimeUnit::Microsecond) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<DurationMicrosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            DataType::Duration(TimeUnit::Nanosecond) => Some(Self::Int64(
                col.as_any()
                    .downcast_ref::<PrimitiveArray<DurationNanosecondType>>()?
                    .values()
                    .as_ref(),
            )),
            _ => None,
        }
    }

    #[inline]
    unsafe fn get_unchecked(&self, idx: usize) -> i64 {
        match self {
            Self::Int8(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::UInt8(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::Int16(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::UInt16(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::Int32(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::UInt32(s) => (unsafe { *s.get_unchecked(idx) }) as i64,
            Self::Int64(s) => unsafe { *s.get_unchecked(idx) },
        }
    }
}

/// Fast L1-cache flat open-addressed lookup table for 2-column `<= 64-bit`
/// primitive frozen keys (e.g. `("SearchEngineID", "OS")`, `("OS", "AdvEngineID")`).
struct FastTwoPrimLookup {
    dt0: DataType,
    dt1: DataType,
    keys0: Vec<i64>,
    keys1: Vec<i64>,
    null_masks: Vec<u8>,
    slots: Vec<u16>,
    mask: usize,
}

impl FastTwoPrimLookup {
    fn try_new(col0: &ArrayRef, col1: &ArrayRef, num_groups: usize) -> Option<Self> {
        if num_groups == 0 || num_groups >= EMPTY_SLOT as usize {
            return None;
        }
        let dt0 = col0.data_type().clone();
        let dt1 = col1.data_type().clone();
        let s0 = PrimI64Slice::from_array(col0, &dt0)?;
        let s1 = PrimI64Slice::from_array(col1, &dt1)?;
        let cap = num_groups.saturating_mul(2).next_power_of_two().max(8);
        let mask = cap - 1;
        let mut keys0 = vec![0i64; cap];
        let mut keys1 = vec![0i64; cap];
        let mut null_masks = vec![0u8; cap];
        let mut slots = vec![EMPTY_SLOT; cap];
        for i in 0..num_groups {
            let n0 = col0.is_null(i);
            let n1 = col1.is_null(i);
            let nm = u8::from(n0) | (u8::from(n1) << 1);
            let k0 = if n0 {
                0
            } else {
                unsafe { s0.get_unchecked(i) }
            };
            let k1 = if n1 {
                0
            } else {
                unsafe { s1.get_unchecked(i) }
            };
            let mut pos = hash_pair_i64_fast(k0, k1, nm) & mask;
            loop {
                if slots[pos] == EMPTY_SLOT {
                    keys0[pos] = k0;
                    keys1[pos] = k1;
                    null_masks[pos] = nm;
                    slots[pos] = i as u16;
                    break;
                }
                if keys0[pos] == k0 && keys1[pos] == k1 && null_masks[pos] == nm {
                    break;
                }
                pos = (pos + 1) & mask;
            }
        }
        Some(Self {
            dt0,
            dt1,
            keys0,
            keys1,
            null_masks,
            slots,
            mask,
        })
    }

    fn memory_size(&self) -> usize {
        self.keys0
            .capacity()
            .saturating_mul(size_of::<i64>() * 2)
            .saturating_add(self.null_masks.capacity())
            .saturating_add(self.slots.capacity().saturating_mul(size_of::<u16>()))
    }

    #[inline]
    fn lookup(&self, k0: i64, k1: i64, nm: u8) -> u16 {
        let mut pos = hash_pair_i64_fast(k0, k1, nm) & self.mask;
        loop {
            let s = unsafe { *self.slots.get_unchecked(pos) };
            if s == EMPTY_SLOT {
                return EMPTY_SLOT;
            }
            if unsafe { *self.keys0.get_unchecked(pos) } == k0
                && unsafe { *self.keys1.get_unchecked(pos) } == k1
                && unsafe { *self.null_masks.get_unchecked(pos) } == nm
            {
                return s;
            }
            pos = (pos + 1) & self.mask;
        }
    }

    fn count_into_slots(
        &self,
        col0: &ArrayRef,
        col1: &ArrayRef,
        counts: &mut [i64],
    ) -> Option<bool> {
        let s0 = PrimI64Slice::from_array(col0, &self.dt0)?;
        let s1 = PrimI64Slice::from_array(col1, &self.dt1)?;
        let len = col0.len();
        let mut any = false;
        if col0.null_count() == 0 && col1.null_count() == 0 {
            for i in 0..len {
                let k0 = unsafe { s0.get_unchecked(i) };
                let k1 = unsafe { s1.get_unchecked(i) };
                let slot = self.lookup(k0, k1, 0);
                if slot != EMPTY_SLOT {
                    unsafe { *counts.get_unchecked_mut(slot as usize) += 1 };
                    any = true;
                }
            }
        } else {
            for i in 0..len {
                let n0 = col0.is_null(i);
                let n1 = col1.is_null(i);
                let nm = u8::from(n0) | (u8::from(n1) << 1);
                let k0 = if n0 {
                    0
                } else {
                    unsafe { s0.get_unchecked(i) }
                };
                let k1 = if n1 {
                    0
                } else {
                    unsafe { s1.get_unchecked(i) }
                };
                let slot = self.lookup(k0, k1, nm);
                if slot != EMPTY_SLOT {
                    unsafe { *counts.get_unchecked_mut(slot as usize) += 1 };
                    any = true;
                }
            }
        }
        Some(any)
    }

    fn match_slots(
        &self,
        col0: &ArrayRef,
        col1: &ArrayRef,
        matched_rows: &mut Vec<u32>,
        matched_groups: &mut Vec<usize>,
    ) -> Option<()> {
        matched_rows.clear();
        matched_groups.clear();
        let s0 = PrimI64Slice::from_array(col0, &self.dt0)?;
        let s1 = PrimI64Slice::from_array(col1, &self.dt1)?;
        let len = col0.len();
        if col0.null_count() == 0 && col1.null_count() == 0 {
            for i in 0..len {
                let k0 = unsafe { s0.get_unchecked(i) };
                let k1 = unsafe { s1.get_unchecked(i) };
                let slot = self.lookup(k0, k1, 0);
                if slot != EMPTY_SLOT {
                    matched_rows.push(i as u32);
                    matched_groups.push(slot as usize);
                }
            }
        } else {
            for i in 0..len {
                let n0 = col0.is_null(i);
                let n1 = col1.is_null(i);
                let nm = u8::from(n0) | (u8::from(n1) << 1);
                let k0 = if n0 {
                    0
                } else {
                    unsafe { s0.get_unchecked(i) }
                };
                let k1 = if n1 {
                    0
                } else {
                    unsafe { s1.get_unchecked(i) }
                };
                let slot = self.lookup(k0, k1, nm);
                if slot != EMPTY_SLOT {
                    matched_rows.push(i as u32);
                    matched_groups.push(slot as usize);
                }
            }
        }
        Some(())
    }
}

pub(super) struct FrozenKeySet {
    key_arrays: Vec<ArrayRef>,
    row_converter: RowConverter,
    key_to_slot: HashMap<Vec<u8>, usize>,
    fast_first_key: Option<FastPrimitiveLookup>,
    fast_single_bytes: Option<FastBytesLookup>,
    fast_two_prim: Option<FastTwoPrimLookup>,
    is_single_col: bool,
    num_groups: usize,
}

impl FrozenKeySet {
    fn try_new(group_schema: &SchemaRef, key_arrays: Vec<ArrayRef>) -> Result<Self> {
        let num_groups = key_arrays.first().map_or(0, |a| a.len());
        let compacted_batch = RecordBatch::try_new(Arc::clone(group_schema), key_arrays)?;
        let indices = UInt32Array::from_iter_values(0..num_groups as u32);
        let compacted = take_record_batch(&compacted_batch, &indices)?;
        let compacted = gc_view_batch(&compacted)?;
        let key_arrays = compacted.columns().to_vec();

        let sort_fields: Vec<SortField> = group_schema
            .fields()
            .iter()
            .map(|f| SortField::new(f.data_type().clone()))
            .collect();
        let row_converter = RowConverter::new(sort_fields)?;
        let rows = row_converter.convert_columns(&key_arrays)?;
        let mut key_to_slot = HashMap::with_capacity(num_groups);
        for (slot, row) in rows.iter().enumerate() {
            key_to_slot.insert(row.as_ref().to_vec(), slot);
        }
        let is_single_col = group_schema.fields().len() == 1;
        let fast_first_key = key_arrays
            .first()
            .and_then(|c0| FastPrimitiveLookup::try_new(c0, num_groups));
        let fast_single_bytes = if is_single_col && fast_first_key.is_none() {
            key_arrays
                .first()
                .and_then(|c0| FastBytesLookup::try_new(c0, num_groups))
        } else {
            None
        };
        let fast_two_prim = if key_arrays.len() == 2 {
            FastTwoPrimLookup::try_new(&key_arrays[0], &key_arrays[1], num_groups)
        } else {
            None
        };
        Ok(Self {
            key_arrays,
            row_converter,
            key_to_slot,
            fast_first_key,
            fast_single_bytes,
            fast_two_prim,
            is_single_col,
            num_groups,
        })
    }

    fn memory_size(&self) -> usize {
        let key_bytes = arrays_memory_size(&self.key_arrays);
        let map_bytes = self
            .key_to_slot
            .iter()
            .map(|(k, _)| k.capacity().saturating_add(size_of::<(Vec<u8>, usize)>()))
            .fold(0usize, usize::saturating_add);
        let fast_bytes = self
            .fast_first_key
            .as_ref()
            .map_or(0, FastPrimitiveLookup::memory_size)
            .saturating_add(
                self.fast_single_bytes
                    .as_ref()
                    .map_or(0, FastBytesLookup::memory_size),
            )
            .saturating_add(
                self.fast_two_prim
                    .as_ref()
                    .map_or(0, FastTwoPrimLookup::memory_size),
            );
        key_bytes
            .saturating_add(map_bytes)
            .saturating_add(fast_bytes)
    }

    fn match_key_columns(
        &self,
        key_cols: &[ArrayRef],
        matched_rows: &mut Vec<u32>,
        matched_groups: &mut Vec<usize>,
    ) -> Result<()> {
        matched_rows.clear();
        matched_groups.clear();
        let num_rows = key_cols.first().map_or(0, |c| c.len());
        if num_rows == 0 {
            return Ok(());
        }
        if self.is_single_col {
            if let Some(fast) = &self.fast_first_key
                && fast
                    .match_slots(&key_cols[0], matched_rows, matched_groups)
                    .is_some()
            {
                return Ok(());
            }
            if let Some(fast) = &self.fast_single_bytes
                && fast
                    .match_slots(&key_cols[0], matched_rows, matched_groups)
                    .is_some()
            {
                return Ok(());
            }
        } else if key_cols.len() == 2
            && let Some(fast) = &self.fast_two_prim
            && fast
                .match_slots(&key_cols[0], &key_cols[1], matched_rows, matched_groups)
                .is_some()
        {
            return Ok(());
        }
        let rows = self.row_converter.convert_columns(key_cols)?;
        for (row_idx, row) in rows.iter().enumerate() {
            if let Some(&slot) = self.key_to_slot.get(row.as_ref()) {
                matched_rows.push(row_idx as u32);
                matched_groups.push(slot);
            }
        }
        Ok(())
    }

    fn has_fast_single_col(&self) -> bool {
        self.is_single_col
            && (self.fast_first_key.is_some() || self.fast_single_bytes.is_some())
    }

    fn count_single_col_into_slots(
        &self,
        col0: &ArrayRef,
        counts: &mut [i64],
    ) -> Option<bool> {
        if !self.is_single_col {
            return None;
        }
        if let Some(fast) = &self.fast_first_key {
            return fast.count_into_slots(col0, counts);
        }
        self.fast_single_bytes
            .as_ref()?
            .count_into_slots(col0, counts)
    }

    fn count_two_col_into_slots(
        &self,
        col0: &ArrayRef,
        col1: &ArrayRef,
        counts: &mut [i64],
    ) -> Option<bool> {
        self.fast_two_prim
            .as_ref()?
            .count_into_slots(col0, col1, counts)
    }

    fn match_batch(
        &self,
        batch: &RecordBatch,
        group_exprs: &mut [ArgEvaluator],
        cand_rows: &mut Vec<u32>,
        matched_rows: &mut Vec<u32>,
        matched_groups: &mut Vec<usize>,
    ) -> Result<()> {
        matched_rows.clear();
        matched_groups.clear();
        if batch.num_rows() == 0 {
            return Ok(());
        }
        if self.is_single_col {
            if let Some(fast) = &self.fast_first_key {
                let col0 = group_exprs[0].evaluate(batch)?;
                if fast
                    .match_slots(&col0, matched_rows, matched_groups)
                    .is_some()
                {
                    return Ok(());
                }
            } else if let Some(fast) = &self.fast_single_bytes {
                let col0 = group_exprs[0].evaluate(batch)?;
                if fast
                    .match_slots(&col0, matched_rows, matched_groups)
                    .is_some()
                {
                    return Ok(());
                }
            }
        } else if group_exprs.len() == 2
            && let Some(fast) = &self.fast_two_prim
        {
            let col0 = group_exprs[0].evaluate(batch)?;
            let col1 = group_exprs[1].evaluate(batch)?;
            if fast
                .match_slots(&col0, &col1, matched_rows, matched_groups)
                .is_some()
            {
                return Ok(());
            }
        }
        if let Some(fast) = &self.fast_first_key {
            let col0 = group_exprs[0].evaluate(batch)?;
            if fast.filter_matching_rows(&col0, cand_rows).is_some() {
                if cand_rows.is_empty() {
                    return Ok(());
                }
                if cand_rows.len().saturating_mul(2) < batch.num_rows() {
                    let take_idx = UInt32Array::from(cand_rows.clone());
                    let taken_col0 = take(col0.as_ref(), &take_idx, None)?;
                    let mut cand_cols = Vec::with_capacity(group_exprs.len());
                    cand_cols.push(taken_col0);
                    if group_exprs.len() > 1 {
                        let sub_batch = take_record_batch(batch, &take_idx)?;
                        for eval in &mut group_exprs[1..] {
                            cand_cols.push(eval.evaluate(&sub_batch)?);
                        }
                    }
                    let rows = self.row_converter.convert_columns(&cand_cols)?;
                    for (j, row) in rows.iter().enumerate() {
                        if let Some(&slot) = self.key_to_slot.get(row.as_ref()) {
                            matched_rows.push(cand_rows[j]);
                            matched_groups.push(slot);
                        }
                    }
                    return Ok(());
                }
            }
        }
        let mut key_cols = Vec::with_capacity(group_exprs.len());
        for eval in group_exprs.iter_mut() {
            key_cols.push(eval.evaluate(batch)?);
        }
        self.match_key_columns(&key_cols, matched_rows, matched_groups)
    }
}

struct SharedCandidateKeys {
    group_values: Box<dyn GroupValues>,
    scratch_ids: Vec<usize>,
    tracked_bytes: usize,
    reservation: MemoryReservation,
}

impl SharedCandidateKeys {
    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self.group_values.size();
        if bytes > self.tracked_bytes {
            self.reservation.try_grow(bytes - self.tracked_bytes)?;
        } else if bytes < self.tracked_bytes {
            self.reservation.shrink(self.tracked_bytes - bytes);
        }
        self.tracked_bytes = bytes;
        Ok(())
    }
}

#[cfg(feature = "parquet")]
struct FrozenDynamicFilterState {
    group_key_idx: usize,
    scan_column: Column,
    scan_schema: SchemaRef,
    expr: Arc<DynamicFilterPhysicalExpr>,
}

pub(super) struct SharedFrozenGroups {
    target: usize,
    group_schema: SchemaRef,
    can_spill: bool,
    frozen: OnceLock<Arc<FrozenKeySet>>,
    frozen_reservation: Mutex<MemoryReservation>,
    candidates: Mutex<Option<SharedCandidateKeys>>,
    #[cfg(feature = "parquet")]
    dynamic_filter: Option<FrozenDynamicFilterState>,
}

impl SharedFrozenGroups {
    #[cfg(feature = "parquet")]
    pub(super) fn dynamic_filter_expr(&self) -> Option<Arc<DynamicFilterPhysicalExpr>> {
        self.dynamic_filter.as_ref().map(|d| Arc::clone(&d.expr))
    }

    fn get_frozen(&self) -> Option<&Arc<FrozenKeySet>> {
        self.frozen.get()
    }

    fn try_install_frozen(
        &self,
        key_arrays: Vec<ArrayRef>,
    ) -> Result<Option<Arc<FrozenKeySet>>> {
        if let Some(existing) = self.frozen.get() {
            return Ok(Some(Arc::clone(existing)));
        }
        let frozen = Arc::new(FrozenKeySet::try_new(&self.group_schema, key_arrays)?);
        let bytes = frozen.memory_size();
        let res = self.frozen_reservation.lock();
        if let Some(existing) = self.frozen.get() {
            return Ok(Some(Arc::clone(existing)));
        }
        // Release candidate keys before reserving the frozen key set so we
        // do not double-charge during the handoff.
        *self.candidates.lock() = None;
        if let Err(err) = res.try_resize(bytes) {
            if self.can_spill && matches!(err, DataFusionError::ResourcesExhausted(_)) {
                res.free();
                return Ok(None);
            }
            return Err(err);
        }
        let _ = self.frozen.set(Arc::clone(&frozen));
        drop(res);
        #[cfg(feature = "parquet")]
        if let Some(df) = &self.dynamic_filter {
            if let Ok(pred) = build_frozen_dynamic_predicate(
                &frozen.key_arrays[df.group_key_idx],
                &df.scan_column,
                &df.scan_schema,
            ) {
                let _ = df.expr.update(pred);
            }
            df.expr.mark_complete();
        }
        Ok(Some(frozen))
    }

    fn report_candidate_keys(
        &self,
        new_key_cols: &[ArrayRef],
    ) -> Result<Option<Arc<FrozenKeySet>>> {
        if let Some(f) = self.frozen.get() {
            return Ok(Some(Arc::clone(f)));
        }
        let mut guard = self.candidates.lock();
        if let Some(f) = self.frozen.get() {
            *guard = None;
            return Ok(Some(Arc::clone(f)));
        }
        let Some(cands) = guard.as_mut() else {
            return Ok(self.frozen.get().cloned());
        };
        cands
            .group_values
            .intern(new_key_cols, &mut cands.scratch_ids)?;
        if let Err(err) = cands.update_reservation() {
            if self.can_spill && matches!(err, DataFusionError::ResourcesExhausted(_)) {
                // Tight memory pool with spilling enabled: release candidate
                // memory and let workers spill/finalize via the unfrozen radix path.
                *guard = None;
                return Ok(None);
            }
            return Err(err);
        }
        if cands.group_values.len() >= self.target {
            let emitted = cands.group_values.emit(EmitTo::First(self.target))?;
            *guard = None;
            drop(guard);
            return self.try_install_frozen(emitted);
        }
        Ok(None)
    }
}

impl Drop for SharedFrozenGroups {
    fn drop(&mut self) {
        #[cfg(feature = "parquet")]
        if let Some(df) = &self.dynamic_filter {
            df.expr.mark_complete();
        }
    }
}

#[cfg(feature = "parquet")]
fn build_frozen_dynamic_predicate(
    key_col: &ArrayRef,
    scan_column: &Column,
    scan_schema: &SchemaRef,
) -> Result<Arc<dyn PhysicalExpr>> {
    let mut non_nulls: Vec<ScalarValue> = Vec::with_capacity(key_col.len());
    let mut has_null = false;
    for i in 0..key_col.len() {
        if key_col.is_null(i) {
            has_null = true;
        } else {
            let sv = ScalarValue::try_from_array(key_col.as_ref(), i)?;
            if !non_nulls.contains(&sv) {
                non_nulls.push(sv);
            }
        }
    }
    let col_expr: Arc<dyn PhysicalExpr> = Arc::new(scan_column.clone());
    if non_nulls.is_empty() {
        return Ok(if has_null {
            Arc::new(IsNullExpr::new(col_expr))
        } else {
            Arc::new(Literal::new(ScalarValue::Boolean(Some(false))))
        });
    }
    let base: Arc<dyn PhysicalExpr> = if non_nulls.len() == 1 {
        Arc::new(BinaryExpr::new(
            Arc::clone(&col_expr),
            ExprOperator::Eq,
            Arc::new(Literal::new(non_nulls.into_iter().next().unwrap())),
        ))
    } else {
        let lits: Vec<Arc<dyn PhysicalExpr>> = non_nulls
            .into_iter()
            .map(|sv| Arc::new(Literal::new(sv)) as Arc<dyn PhysicalExpr>)
            .collect();
        Arc::new(InListExpr::try_new(
            Arc::clone(&col_expr),
            lits,
            false,
            scan_schema.as_ref(),
        )?)
    };
    if has_null {
        Ok(Arc::new(BinaryExpr::new(
            base,
            ExprOperator::Or,
            Arc::new(IsNullExpr::new(col_expr)),
        )))
    } else {
        Ok(base)
    }
}

struct FrozenWorkerState {
    frozen: Arc<FrozenKeySet>,
    accumulators: Vec<FastGroupsAccumulator>,
    count_star_idx: Option<usize>,
    group_exprs: Vec<ArgEvaluator>,
    rebound_group_exprs: Vec<ArgEvaluator>,
    aggr_args: Vec<Vec<ArgEvaluator>>,
    rebound_aggr_args: Vec<Vec<ArgEvaluator>>,
    cand_rows: Vec<u32>,
    matched_rows: Vec<u32>,
    matched_groups: Vec<usize>,
    has_any_update: bool,
    /// Deferred Phase-1 radix/spill store (with its active memory reservation)
    /// if Phase 1 had already flushed before freezing.
    deferred_radix:
        Option<(RadixPartitionStore, Option<SpillContext>, MemoryReservation)>,
    reservation: MemoryReservation,
}

impl FrozenWorkerState {
    fn update_reservation(&mut self) -> Result<()> {
        let bytes = self
            .accumulators
            .iter()
            .map(FastGroupsAccumulator::size)
            .fold(0usize, usize::saturating_add)
            .saturating_add(self.cand_rows.capacity().saturating_mul(size_of::<u32>()))
            .saturating_add(
                self.matched_rows
                    .capacity()
                    .saturating_mul(size_of::<u32>()),
            )
            .saturating_add(
                self.matched_groups
                    .capacity()
                    .saturating_mul(size_of::<usize>()),
            );
        self.reservation.try_resize(bytes)
    }
}

enum LimitedAggPhase {
    Collecting {
        state: Box<GroupedState>,
        new_row_indices: Vec<u32>,
        seen_new_ids: Vec<bool>,
    },
    CollectingIntCount {
        state: Box<GroupCountState>,
        key_col_idx: usize,
    },
    Frozen(Box<FrozenWorkerState>),
}

pub(super) struct LimitedAggregateWorkerState {
    shared: Arc<SharedFrozenGroups>,
    phase: LimitedAggPhase,
    plan: AggregatePlan,
    group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    rebound_group_exprs: Vec<Arc<dyn PhysicalExpr>>,
    needed_columns: Vec<usize>,
    single_key_col_idx: Option<usize>,
    two_key_col_indices: Option<(usize, usize)>,
    all_count_star: bool,
}

#[expect(clippy::too_many_arguments)]
fn merge_key_and_state_arrays_into_frozen(
    frozen: &FrozenKeySet,
    key_arrays: &[ArrayRef],
    state_arrays: &[Vec<ArrayRef>],
    count_star_idx: Option<usize>,
    dst_accs: &mut [FastGroupsAccumulator],
    has_any_update: &mut bool,
    matched_rows: &mut Vec<u32>,
    matched_groups: &mut Vec<usize>,
) -> Result<()> {
    frozen.match_key_columns(key_arrays, matched_rows, matched_groups)?;
    if matched_groups.is_empty() {
        return Ok(());
    }
    let take_idx = UInt32Array::from(matched_rows.clone());
    let taken_states: Vec<Vec<ArrayRef>> = state_arrays
        .iter()
        .map(|states| {
            states
                .iter()
                .map(|arr| Ok(take(arr.as_ref(), &take_idx, None)?))
                .collect::<Result<Vec<_>>>()
        })
        .collect::<Result<Vec<_>>>()?;
    let cs_arr = count_star_idx.map(|cs_idx| Arc::clone(&taken_states[cs_idx][0]));
    let cs_vals = cs_arr.as_ref().map(|a| {
        a.as_any()
            .downcast_ref::<Int64Array>()
            .expect("CountStar partial array must be Int64")
            .values()
            .as_ref()
    });
    for (acc, states) in dst_accs.iter_mut().zip(&taken_states) {
        let same_as_cs = cs_arr
            .as_ref()
            .is_some_and(|cs| states.len() == 1 && Arc::ptr_eq(&states[0], cs));
        acc.merge_state(
            states,
            matched_groups,
            frozen.num_groups,
            frozen.num_groups,
            cs_vals,
            same_as_cs,
        )?;
    }
    *has_any_update = true;
    Ok(())
}

#[expect(clippy::too_many_arguments)]
fn merge_partial_batch_into_frozen(
    frozen: &FrozenKeySet,
    batch: &RecordBatch,
    num_key_cols: usize,
    state_col_counts: &[usize],
    count_star_idx: Option<usize>,
    dst_accs: &mut [FastGroupsAccumulator],
    has_any_update: &mut bool,
    matched_rows: &mut Vec<u32>,
    matched_groups: &mut Vec<usize>,
) -> Result<()> {
    if batch.num_rows() == 0 {
        return Ok(());
    }
    let key_arrays = &batch.columns()[..num_key_cols];
    let mut state_arrays = Vec::with_capacity(state_col_counts.len());
    let mut col_offset = num_key_cols;
    for &cnt in state_col_counts {
        state_arrays.push(batch.columns()[col_offset..col_offset + cnt].to_vec());
        col_offset += cnt;
    }
    merge_key_and_state_arrays_into_frozen(
        frozen,
        key_arrays,
        &state_arrays,
        count_star_idx,
        dst_accs,
        has_any_update,
        matched_rows,
        matched_groups,
    )
}

#[expect(clippy::too_many_arguments)]
async fn merge_radix_into_frozen(
    frozen: &FrozenKeySet,
    radix: RadixPartitionStore,
    spill: Option<&SpillContext>,
    num_key_cols: usize,
    state_col_counts: &[usize],
    count_star_idx: Option<usize>,
    dst_accs: &mut [FastGroupsAccumulator],
    has_any_update: &mut bool,
) -> Result<()> {
    let mut matched_rows = Vec::new();
    let mut matched_groups = Vec::new();
    for chunk in radix.mem_chunks {
        merge_partial_batch_into_frozen(
            frozen,
            &chunk.batch,
            num_key_cols,
            state_col_counts,
            count_star_idx,
            dst_accs,
            has_any_update,
            &mut matched_rows,
            &mut matched_groups,
        )?;
    }
    for part_files in radix.spill_files {
        for spill_file in part_files {
            let spill_ctx = spill.ok_or_else(|| {
                datafusion_common::internal_datafusion_err!(
                    "Spilled Phase-1 LimitedAggregate partition requires SpillContext"
                )
            })?;
            let mut stream = spill_ctx
                .manager
                .read_spill_as_stream_unbuffered(spill_file, None)?;
            while let Some(batch_res) = stream.next().await {
                let batch = batch_res?;
                merge_partial_batch_into_frozen(
                    frozen,
                    &batch,
                    num_key_cols,
                    state_col_counts,
                    count_star_idx,
                    dst_accs,
                    has_any_update,
                    &mut matched_rows,
                    &mut matched_groups,
                )?;
            }
        }
    }
    Ok(())
}

fn build_frozen_worker(
    plan: &AggregatePlan,
    group_exprs: &[Arc<dyn PhysicalExpr>],
    rebound_group_exprs: &[Arc<dyn PhysicalExpr>],
    frozen: Arc<FrozenKeySet>,
    reservation: MemoryReservation,
) -> Result<FrozenWorkerState> {
    let mut accumulators = plan
        .phys_aggrs
        .iter()
        .map(FastGroupsAccumulator::from_spec)
        .collect::<Result<Vec<_>>>()?;
    for acc in &mut accumulators {
        acc.init_sparse_groups(frozen.num_groups);
    }
    let group_exprs = group_exprs.iter().cloned().map(ArgEvaluator::new).collect();
    let rebound_group_exprs = rebound_group_exprs
        .iter()
        .cloned()
        .map(ArgEvaluator::new)
        .collect();
    let aggr_args = plan
        .phys_aggrs
        .iter()
        .map(|spec| spec.args.iter().cloned().map(ArgEvaluator::new).collect())
        .collect();
    let rebound_aggr_args = plan
        .phys_aggrs
        .iter()
        .map(|spec| {
            spec.rebound_args
                .iter()
                .cloned()
                .map(ArgEvaluator::new)
                .collect()
        })
        .collect();
    let mut fw = FrozenWorkerState {
        frozen,
        accumulators,
        count_star_idx: plan.count_star_idx,
        group_exprs,
        rebound_group_exprs,
        aggr_args,
        rebound_aggr_args,
        cand_rows: Vec::new(),
        matched_rows: Vec::new(),
        matched_groups: Vec::new(),
        has_any_update: false,
        deferred_radix: None,
        reservation,
    };
    fw.update_reservation()?;
    Ok(fw)
}

impl LimitedAggregateWorkerState {
    fn build_frozen_worker(
        &self,
        frozen: Arc<FrozenKeySet>,
        reservation: MemoryReservation,
    ) -> Result<FrozenWorkerState> {
        build_frozen_worker(
            &self.plan,
            &self.group_exprs,
            &self.rebound_group_exprs,
            frozen,
            reservation,
        )
    }

    fn transition_to_frozen(
        &mut self,
        frozen: &Arc<FrozenKeySet>,
        mut state: Box<GroupedState>,
    ) -> Result<()> {
        let fw_res = state.reservation.new_empty();
        let mut fw = self.build_frozen_worker(Arc::clone(frozen), fw_res)?;
        if !state.group_values.is_empty() {
            let group_arrays = state.group_values.emit(EmitTo::All)?;
            let state_arrays =
                drain_fast_groups_state(&mut state.accumulators, state.count_star_idx)?;
            merge_key_and_state_arrays_into_frozen(
                frozen,
                &group_arrays,
                &state_arrays,
                state.count_star_idx,
                &mut fw.accumulators,
                &mut fw.has_any_update,
                &mut fw.matched_rows,
                &mut fw.matched_groups,
            )?;
        }
        if let Some(radix) = state.radix.take() {
            let radix_bytes = radix.total_mem_bytes;
            let mut radix_res = state.reservation.new_empty();
            state.reservation.resize(radix_bytes);
            std::mem::swap(&mut radix_res, &mut state.reservation);
            fw.deferred_radix = Some((radix, state.spill.take(), radix_res));
        }
        drop(state);
        fw.update_reservation()?;
        self.phase = LimitedAggPhase::Frozen(Box::new(fw));
        Ok(())
    }

    fn transition_int_count_to_frozen(
        &mut self,
        frozen: &Arc<FrozenKeySet>,
        mut state: Box<GroupCountState>,
    ) -> Result<()> {
        let fw_res = state.reservation_new_empty();
        let mut fw = self.build_frozen_worker(Arc::clone(frozen), fw_res)?;
        if !state.is_empty_in_memory() {
            let (partial, _) = state.drain_to_partial_batch()?;
            merge_partial_batch_into_frozen(
                frozen,
                &partial,
                1,
                &[1],
                fw.count_star_idx,
                &mut fw.accumulators,
                &mut fw.has_any_update,
                &mut fw.matched_rows,
                &mut fw.matched_groups,
            )?;
        }
        if let Some((radix, spill, radix_res)) = state.take_radix_and_reservation() {
            fw.deferred_radix = Some((radix, spill, radix_res));
        }
        drop(state);
        fw.update_reservation()?;
        self.phase = LimitedAggPhase::Frozen(Box::new(fw));
        Ok(())
    }

    pub(super) fn add_view_spillable(
        &mut self,
        view: &BatchView,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<()> {
        if view.is_empty() {
            return Ok(());
        }
        // Transition Collecting / CollectingIntCount -> Frozen as soon as another worker freezes.
        if !matches!(self.phase, LimitedAggPhase::Frozen(_))
            && let Some(frozen) = self.shared.get_frozen().cloned()
        {
            let placeholder_res = match &self.phase {
                LimitedAggPhase::Collecting { state, .. } => {
                    state.reservation.new_empty()
                }
                LimitedAggPhase::CollectingIntCount { state, .. } => {
                    state.reservation_new_empty()
                }
                LimitedAggPhase::Frozen(_) => unreachable!(),
            };
            let placeholder = LimitedAggPhase::Frozen(Box::new(
                self.build_frozen_worker(Arc::clone(&frozen), placeholder_res)?,
            ));
            let old = std::mem::replace(&mut self.phase, placeholder);
            match old {
                LimitedAggPhase::Collecting { state, .. } => {
                    self.transition_to_frozen(&frozen, state)?;
                }
                LimitedAggPhase::CollectingIntCount { state, .. } => {
                    self.transition_int_count_to_frozen(&frozen, state)?;
                }
                LimitedAggPhase::Frozen(_) => unreachable!(),
            }
        }

        match &mut self.phase {
            LimitedAggPhase::Frozen(fw) => {
                // Direct in-place slot counting for single-column (primitive or
                // string/binary) and 2-column primitive `COUNT(*)`: zero
                // RowConverter, zero HashMap<Vec<u8>>, zero matched_rows/take!
                if self.all_count_star && fw.accumulators.len() == 1 {
                    if let Some(key_col_idx) = self.single_key_col_idx
                        && fw.frozen.has_fast_single_col()
                    {
                        let col0 = if view.is_all() {
                            Arc::clone(view.batch().column(key_col_idx))
                        } else {
                            let compact = view.materialize_columns(&[key_col_idx])?;
                            Arc::clone(compact.column(0))
                        };
                        if let FastGroupsAccumulator::CountStar { counts } =
                            &mut fw.accumulators[0]
                            && let Some(any) =
                                fw.frozen.count_single_col_into_slots(&col0, counts)
                        {
                            if any {
                                fw.has_any_update = true;
                            }
                            return Ok(());
                        }
                    } else if let Some((c0, c1)) = self.two_key_col_indices
                        && fw.frozen.fast_two_prim.is_some()
                    {
                        let (col0, col1) = if view.is_all() {
                            (
                                Arc::clone(view.batch().column(c0)),
                                Arc::clone(view.batch().column(c1)),
                            )
                        } else {
                            let compact = view.materialize_columns(&[c0, c1])?;
                            (Arc::clone(compact.column(0)), Arc::clone(compact.column(1)))
                        };
                        if let FastGroupsAccumulator::CountStar { counts } =
                            &mut fw.accumulators[0]
                            && let Some(any) =
                                fw.frozen.count_two_col_into_slots(&col0, &col1, counts)
                        {
                            if any {
                                fw.has_any_update = true;
                            }
                            return Ok(());
                        }
                    }
                }
                let (batch, rebound) = if view.is_all() {
                    (view.batch().clone(), false)
                } else {
                    (view.materialize_columns(&self.needed_columns)?, true)
                };
                if batch.num_rows() == 0 {
                    return Ok(());
                }
                let g_exprs = if rebound {
                    &mut fw.rebound_group_exprs
                } else {
                    &mut fw.group_exprs
                };
                fw.frozen.match_batch(
                    &batch,
                    g_exprs,
                    &mut fw.cand_rows,
                    &mut fw.matched_rows,
                    &mut fw.matched_groups,
                )?;
                if fw.matched_groups.is_empty() {
                    return Ok(());
                }
                fw.has_any_update = true;
                if self.all_count_star {
                    for acc in &mut fw.accumulators {
                        if let FastGroupsAccumulator::CountStar { counts } = acc {
                            for &gid in &fw.matched_groups {
                                let c = unsafe { counts.get_unchecked_mut(gid) };
                                *c = c.checked_add(1).ok_or_else(count_overflow)?;
                            }
                        }
                    }
                    fw.update_reservation()?;
                    return Ok(());
                }
                let args_iter = if rebound {
                    &mut fw.rebound_aggr_args
                } else {
                    &mut fw.aggr_args
                };
                let n = fw.frozen.num_groups;
                let all_rows_matched = fw.matched_rows.len() == batch.num_rows();
                let mut taken_opt: Option<RecordBatch> = None;
                for (acc, args) in fw.accumulators.iter_mut().zip(args_iter.iter_mut()) {
                    if acc.try_update_indexed(
                        &batch,
                        rebound,
                        args,
                        &fw.matched_rows,
                        &fw.matched_groups,
                    )? {
                        continue;
                    }
                    let target_batch = if all_rows_matched {
                        &batch
                    } else {
                        match taken_opt.as_ref() {
                            Some(t) => t,
                            None => {
                                let take_idx = UInt32Array::from(fw.matched_rows.clone());
                                let t = take_record_batch(&batch, &take_idx)?;
                                taken_opt.insert(t)
                            }
                        }
                    };
                    acc.update_dense(
                        target_batch,
                        rebound,
                        args,
                        &fw.matched_groups,
                        n,
                        n,
                    )?;
                }
                fw.update_reservation()?;
                Ok(())
            }
            LimitedAggPhase::CollectingIntCount { state, key_col_idx } => {
                let col_idx = *key_col_idx;
                let prev_len = state.in_memory_len();
                if view.is_all() {
                    state.add_column_spillable(view.batch().column(col_idx), tx)?;
                } else {
                    state.add_view_spillable(view, col_idx, tx)?;
                }
                let new_len = state.in_memory_len();
                let mut newly_frozen: Option<Arc<FrozenKeySet>> = None;
                if self.shared.get_frozen().is_none() {
                    if new_len >= self.shared.target {
                        let (partial, hashes) = state.drain_to_partial_batch()?;
                        let target_keys =
                            vec![partial.column(0).slice(0, self.shared.target)];
                        if let Some(frozen) =
                            self.shared.try_install_frozen(target_keys)?
                        {
                            let fw_res = state.reservation_new_empty();
                            let mut fw = build_frozen_worker(
                                &self.plan,
                                &self.group_exprs,
                                &self.rebound_group_exprs,
                                Arc::clone(&frozen),
                                fw_res,
                            )?;
                            merge_partial_batch_into_frozen(
                                &frozen,
                                &partial,
                                1,
                                &[1],
                                fw.count_star_idx,
                                &mut fw.accumulators,
                                &mut fw.has_any_update,
                                &mut fw.matched_rows,
                                &mut fw.matched_groups,
                            )?;
                            if let Some((radix, spill, radix_res)) =
                                state.take_radix_and_reservation()
                            {
                                fw.deferred_radix = Some((radix, spill, radix_res));
                            }
                            fw.update_reservation()?;
                            self.phase = LimitedAggPhase::Frozen(Box::new(fw));
                            return Ok(());
                        }
                        return state.push_partial_to_radix(partial, &hashes, tx);
                    } else if new_len > prev_len {
                        let keys = state.export_keys();
                        newly_frozen = self.shared.report_candidate_keys(&[keys])?;
                    }
                } else {
                    newly_frozen = self.shared.get_frozen().cloned();
                }

                if let Some(frozen) = newly_frozen {
                    let placeholder_res = state.reservation_new_empty();
                    let placeholder =
                        LimitedAggPhase::Frozen(Box::new(build_frozen_worker(
                            &self.plan,
                            &self.group_exprs,
                            &self.rebound_group_exprs,
                            Arc::clone(&frozen),
                            placeholder_res,
                        )?));
                    let old = std::mem::replace(&mut self.phase, placeholder);
                    if let LimitedAggPhase::CollectingIntCount { state, .. } = old {
                        self.transition_int_count_to_frozen(&frozen, state)?;
                    }
                }
                Ok(())
            }
            LimitedAggPhase::Collecting {
                state,
                new_row_indices,
                seen_new_ids,
            } => {
                let (batch, rebound) = if view.is_all() {
                    (view.batch().clone(), false)
                } else {
                    (view.materialize_columns(&self.needed_columns)?, true)
                };
                if batch.num_rows() == 0 {
                    return Ok(());
                }
                let group_arrays = state.eval_group_exprs(&batch, rebound)?;
                if state.spill.is_some() && !state.group_values.is_empty() {
                    let est = state.estimate_batch_delta(batch.num_rows(), &group_arrays);
                    if !state.check_batch_headroom(est) {
                        state.spill_on_oom(tx)?;
                    }
                }
                let prev_len = state.group_values.len();
                state.ingest_dense_with_group_arrays(&batch, rebound, &group_arrays)?;
                let new_len = state.group_values.len();

                let mut newly_frozen: Option<Arc<FrozenKeySet>> = None;
                if self.shared.get_frozen().is_none() {
                    if new_len >= self.shared.target {
                        // This worker alone reached `target` distinct groups:
                        // drain its in-memory state, freeze the first `target` keys,
                        // and immediately switch to Phase 2.
                        let store_hashes = state.should_store_radix_hashes();
                        let (emitted_keys, has_hashes) = state
                            .group_values
                            .emit_with_hashes(EmitTo::All, &mut state.hash_buf)?;
                        let emitted_states = drain_fast_groups_state(
                            &mut state.accumulators,
                            state.count_star_idx,
                        )?;
                        // Reset Phase-1 table and release its reservation before
                        // charging `FrozenKeySet` so we don't double-charge.
                        state.group_values =
                            FastGroupValues::new(Arc::clone(&state.group_schema))?;
                        let radix_bytes =
                            state.radix.as_ref().map_or(0, |r| r.total_mem_bytes);
                        state.table_tracked_bytes = 0;
                        state.reservation.resize(radix_bytes);
                        let target_keys: Vec<ArrayRef> = emitted_keys
                            .iter()
                            .map(|c| c.slice(0, self.shared.target))
                            .collect();
                        if let Some(frozen) =
                            self.shared.try_install_frozen(target_keys)?
                        {
                            let fw_res = state.reservation.new_empty();
                            let mut fw = build_frozen_worker(
                                &self.plan,
                                &self.group_exprs,
                                &self.rebound_group_exprs,
                                Arc::clone(&frozen),
                                fw_res,
                            )?;
                            merge_key_and_state_arrays_into_frozen(
                                &frozen,
                                &emitted_keys,
                                &emitted_states,
                                state.count_star_idx,
                                &mut fw.accumulators,
                                &mut fw.has_any_update,
                                &mut fw.matched_rows,
                                &mut fw.matched_groups,
                            )?;
                            if let Some(radix) = state.radix.take() {
                                let mut radix_res = state.reservation.new_empty();
                                state.reservation.resize(radix.total_mem_bytes);
                                std::mem::swap(&mut radix_res, &mut state.reservation);
                                fw.deferred_radix =
                                    Some((radix, state.spill.take(), radix_res));
                            }
                            fw.update_reservation()?;
                            self.phase = LimitedAggPhase::Frozen(Box::new(fw));
                            return Ok(());
                        }
                        // Tight spillable pool could not hold the frozen key set:
                        // flush the drained partial batch into `state.radix` and
                        // continue in spillable Collecting mode.
                        if !has_hashes {
                            hash_group_columns(
                                &emitted_keys,
                                state.has_float_keys,
                                &mut state.hash_buf,
                            )?;
                        }
                        let mut cols = emitted_keys;
                        for states in emitted_states {
                            cols.extend(states);
                        }
                        let partial_batch = RecordBatch::try_new(
                            Arc::clone(&state.partial_schema),
                            cols,
                        )?;
                        let radix = state.radix.get_or_insert_with(|| {
                            new_radix_partition_store(store_hashes)
                        });
                        radix.store_hashes = store_hashes;
                        return radix.push_partial_batch(
                            partial_batch,
                            &state.hash_buf,
                            0,
                            &state.reservation,
                            state.spill.as_ref(),
                            tx,
                        );
                    } else if new_len > prev_len {
                        // Report newly discovered keys to cross-worker candidates.
                        collect_new_group_row_indices(
                            &state.group_indices,
                            prev_len,
                            new_len,
                            new_len - prev_len,
                            seen_new_ids,
                            new_row_indices,
                        );
                        if !new_row_indices.is_empty() {
                            let take_idx = UInt32Array::from(new_row_indices.clone());
                            let new_key_cols: Vec<ArrayRef> = group_arrays
                                .iter()
                                .map(|c| Ok(take(c.as_ref(), &take_idx, None)?))
                                .collect::<Result<Vec<_>>>()?;
                            newly_frozen =
                                self.shared.report_candidate_keys(&new_key_cols)?;
                        }
                    }
                } else {
                    newly_frozen = self.shared.get_frozen().cloned();
                }

                if let Some(frozen) = newly_frozen {
                    let placeholder_res = state.reservation.new_empty();
                    let placeholder =
                        LimitedAggPhase::Frozen(Box::new(build_frozen_worker(
                            &self.plan,
                            &self.group_exprs,
                            &self.rebound_group_exprs,
                            Arc::clone(&frozen),
                            placeholder_res,
                        )?));
                    let old = std::mem::replace(&mut self.phase, placeholder);
                    if let LimitedAggPhase::Collecting { state, .. } = old {
                        self.transition_to_frozen(&frozen, state)?;
                    }
                    return Ok(());
                }

                if let Err(err) = state.update_reservation() {
                    if matches!(err, DataFusionError::ResourcesExhausted(_))
                        && state.spill.is_some()
                    {
                        state.spill_on_oom(tx)?;
                        return Ok(());
                    }
                    return Err(err);
                }
                state.maybe_flush_preagg(tx)
            }
        }
    }
}

pub(super) struct LimitedAggregateCombiner {
    schema: SchemaRef,
    group_schema: SchemaRef,
    plan: AggregatePlan,
    state_col_counts: Vec<usize>,
    has_float_keys: bool,
    skip: usize,
    fetch: usize,
    shared: Arc<SharedFrozenGroups>,
    sink_spill: Option<SpillContext>,
    unfrozen: GroupedState,
    unfrozen_int_count: Option<GroupCountState>,
    frozen_accs: Option<Vec<FastGroupsAccumulator>>,
    frozen_reservation: MemoryReservation,
    frozen_has_updates: bool,
}

impl LimitedAggregateCombiner {
    fn update_frozen_reservation(&mut self) -> Result<()> {
        let bytes = self
            .frozen_accs
            .as_ref()
            .map(|accs| {
                accs.iter()
                    .map(FastGroupsAccumulator::size)
                    .fold(0usize, usize::saturating_add)
            })
            .unwrap_or(0);
        self.frozen_reservation.try_resize(bytes)
    }

    fn ensure_frozen_accs(
        &mut self,
        num_groups: usize,
    ) -> Result<&mut Vec<FastGroupsAccumulator>> {
        if self.frozen_accs.is_none() {
            let mut accs = self
                .plan
                .phys_aggrs
                .iter()
                .map(FastGroupsAccumulator::from_spec)
                .collect::<Result<Vec<_>>>()?;
            for acc in &mut accs {
                acc.init_sparse_groups(num_groups);
            }
            self.frozen_accs = Some(accs);
        }
        Ok(self.frozen_accs.as_mut().expect("frozen_accs initialized"))
    }

    pub(super) async fn merge_worker(
        &mut self,
        worker: LimitedAggregateWorkerState,
        tx: &mpsc::Sender<RecordBatch>,
    ) -> Result<bool> {
        match worker.phase {
            LimitedAggPhase::Collecting { state, .. } => {
                if let Some(frozen) = self.shared.get_frozen().cloned() {
                    self.merge_grouped_into_frozen(*state, &frozen).await?;
                    Ok(!tx.is_closed())
                } else {
                    self.unfrozen.merge_from(*state, tx).await
                }
            }
            LimitedAggPhase::CollectingIntCount { state, .. } => {
                if let Some(frozen) = self.shared.get_frozen().cloned() {
                    self.merge_int_count_into_frozen(*state, &frozen).await?;
                    Ok(!tx.is_closed())
                } else if let Some(combined) = self.unfrozen_int_count.as_mut() {
                    combined.merge_from(*state, tx).await
                } else {
                    internal_err!(
                        "LimitedAggregateCombiner missing unfrozen GroupCountState"
                    )
                }
            }
            LimitedAggPhase::Frozen(mut fw) => {
                let frozen = Arc::clone(&fw.frozen);
                if let Some((radix, spill, radix_res)) = fw.deferred_radix.take() {
                    let num_keys = self.group_schema.fields().len();
                    let state_col_counts = self.state_col_counts.clone();
                    let cs_idx = self.plan.count_star_idx;
                    let mut has_upd = self.frozen_has_updates;
                    let accs = self.ensure_frozen_accs(frozen.num_groups)?;
                    merge_radix_into_frozen(
                        &frozen,
                        radix,
                        spill.as_ref(),
                        num_keys,
                        &state_col_counts,
                        cs_idx,
                        accs,
                        &mut has_upd,
                    )
                    .await?;
                    drop(radix_res);
                    self.frozen_has_updates = has_upd;
                    self.update_frozen_reservation()?;
                }
                if fw.has_any_update {
                    let state_arrays =
                        drain_fast_groups_state(&mut fw.accumulators, fw.count_star_idx)?;
                    fw.reservation.free();
                    let n = frozen.num_groups;
                    let all_gids: Vec<usize> = (0..n).collect();
                    let cs_arr =
                        fw.count_star_idx.map(|i| Arc::clone(&state_arrays[i][0]));
                    let cs_vals = cs_arr.as_ref().map(|a| {
                        a.as_any()
                            .downcast_ref::<Int64Array>()
                            .expect("CountStar partial array must be Int64")
                            .values()
                            .as_ref()
                    });
                    let accs = self.ensure_frozen_accs(n)?;
                    for (acc, states) in accs.iter_mut().zip(&state_arrays) {
                        let same_as_cs = cs_arr.as_ref().is_some_and(|cs| {
                            states.len() == 1 && Arc::ptr_eq(&states[0], cs)
                        });
                        acc.merge_state(states, &all_gids, n, n, cs_vals, same_as_cs)?;
                    }
                    self.frozen_has_updates = true;
                    self.update_frozen_reservation()?;
                }
                Ok(!tx.is_closed())
            }
        }
    }

    async fn merge_grouped_into_frozen(
        &mut self,
        mut state: GroupedState,
        frozen: &FrozenKeySet,
    ) -> Result<()> {
        let num_keys = self.group_schema.fields().len();
        let state_col_counts = self.state_col_counts.clone();
        let cs_idx = self.plan.count_star_idx;
        let mut has_upd = self.frozen_has_updates;
        let accs = self.ensure_frozen_accs(frozen.num_groups)?;
        if !state.group_values.is_empty() {
            let group_arrays = state.group_values.emit(EmitTo::All)?;
            let state_arrays =
                drain_fast_groups_state(&mut state.accumulators, state.count_star_idx)?;
            let mut matched_rows = Vec::new();
            let mut matched_groups = Vec::new();
            merge_key_and_state_arrays_into_frozen(
                frozen,
                &group_arrays,
                &state_arrays,
                cs_idx,
                accs,
                &mut has_upd,
                &mut matched_rows,
                &mut matched_groups,
            )?;
        }
        if let Some(radix) = state.radix.take() {
            merge_radix_into_frozen(
                frozen,
                radix,
                state.spill.as_ref(),
                num_keys,
                &state_col_counts,
                cs_idx,
                accs,
                &mut has_upd,
            )
            .await?;
        }
        self.frozen_has_updates = has_upd;
        self.update_frozen_reservation()?;
        Ok(())
    }

    async fn merge_int_count_into_frozen(
        &mut self,
        mut state: GroupCountState,
        frozen: &FrozenKeySet,
    ) -> Result<()> {
        let cs_idx = self.plan.count_star_idx;
        let mut has_upd = self.frozen_has_updates;
        let accs = self.ensure_frozen_accs(frozen.num_groups)?;
        if !state.is_empty_in_memory() {
            let (partial, _) = state.drain_to_partial_batch()?;
            let mut matched_rows = Vec::new();
            let mut matched_groups = Vec::new();
            merge_partial_batch_into_frozen(
                frozen,
                &partial,
                1,
                &[1],
                cs_idx,
                accs,
                &mut has_upd,
                &mut matched_rows,
                &mut matched_groups,
            )?;
        }
        if let Some((radix, spill, radix_res)) = state.take_radix_and_reservation() {
            merge_radix_into_frozen(
                frozen,
                radix,
                spill.as_ref(),
                1,
                &[1],
                cs_idx,
                accs,
                &mut has_upd,
            )
            .await?;
            drop(radix_res);
        }
        self.frozen_has_updates = has_upd;
        self.update_frozen_reservation()?;
        Ok(())
    }

    pub(super) async fn finalize_and_emit(
        mut self,
        result_operators: ResultOpsRef,
        workers: usize,
        batch_size: usize,
        memory_pool: &Arc<dyn MemoryPool>,
        tx: mpsc::Sender<RecordBatch>,
        measurement: Option<Arc<RunMetrics>>,
    ) -> Result<bool> {
        if self.fetch == 0 || tx.is_closed() {
            return Ok(false);
        }
        if let Some(frozen) = self.shared.get_frozen().cloned() {
            // Merge any early-finishing worker state that arrived before `frozen` was set.
            if let Some(int_state) = self.unfrozen_int_count.take()
                && (!int_state.is_empty_in_memory() || int_state.has_radix())
            {
                self.merge_int_count_into_frozen(int_state, &frozen).await?;
            }
            let unfrozen_empty =
                self.unfrozen.group_values.is_empty() && self.unfrozen.radix.is_none();
            if !unfrozen_empty {
                let dummy_res = self.unfrozen.reservation.new_empty();
                let dummy = GroupedState {
                    group_values: FastGroupValues::new(Arc::clone(&self.group_schema))?,
                    group_schema: Arc::clone(&self.group_schema),
                    grouping_sets: None,
                    group_exprs: Vec::new(),
                    rebound_group_exprs: Vec::new(),
                    accumulators: Vec::new(),
                    count_star_idx: self.plan.count_star_idx,
                    aggr_args: Vec::new(),
                    rebound_aggr_args: Vec::new(),
                    needed_columns: Vec::new(),
                    group_indices: Vec::new(),
                    partial_schema: Arc::clone(&self.unfrozen.partial_schema),
                    has_float_keys: self.has_float_keys,
                    table_tracked_bytes: 0,
                    radix: None,
                    radix_ticket: None,
                    shared_radix: None,
                    worker_id: 0,
                    spill: None,
                    can_raw_bypass: false,
                    rows_since_flush: 0,
                    direct_scatter: false,
                    direct_scatter_rows: 0,
                    total_direct_scatter_rows: 0,
                    preagg_reused_flushes: 0,
                    hash_buf: Vec::new(),
                    reservation: dummy_res,
                };
                let prev_unfrozen = std::mem::replace(&mut self.unfrozen, dummy);
                self.merge_grouped_into_frozen(prev_unfrozen, &frozen)
                    .await?;
            }
            // Replay any Phase-1 partial states spilled to the shared
            // SpillContext partition writers before freezing.
            if let Some(spill_ctx) = self.sink_spill.take()
                && let Some(finished) = spill_ctx.finish_partition_writers()?
            {
                let num_keys = self.group_schema.fields().len();
                let state_col_counts = self.state_col_counts.clone();
                let cs_idx = self.plan.count_star_idx;
                let mut has_upd = self.frozen_has_updates;
                let accs = self.ensure_frozen_accs(frozen.num_groups)?;
                let mut matched_rows = Vec::new();
                let mut matched_groups = Vec::new();
                for spill_file in finished.into_iter().flatten() {
                    if tx.is_closed() {
                        return Ok(true);
                    }
                    let mut stream = spill_ctx
                        .manager
                        .read_spill_as_stream_unbuffered(spill_file, None)?;
                    while let Some(batch_res) = stream.next().await {
                        if tx.is_closed() {
                            return Ok(true);
                        }
                        let batch = batch_res?;
                        merge_partial_batch_into_frozen(
                            &frozen,
                            &batch,
                            num_keys,
                            &state_col_counts,
                            cs_idx,
                            accs,
                            &mut has_upd,
                            &mut matched_rows,
                            &mut matched_groups,
                        )?;
                    }
                }
                self.frozen_has_updates = has_upd;
                self.update_frozen_reservation()?;
            }
            if !self.frozen_has_updates {
                return Ok(true);
            }
            let mut accs = self.frozen_accs.take().expect("frozen accumulators");
            let mut columns = frozen.key_arrays.clone();
            columns.extend(evaluate_fast_groups(
                &mut accs,
                self.plan.count_star_idx,
                &self.plan.output_plan,
            )?);
            let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
            let total = batch.num_rows();
            if self.skip >= total {
                return Ok(true);
            }
            let take_len = (total - self.skip).min(self.fetch);
            if take_len == 0 {
                return Ok(true);
            }
            let mut out = batch.slice(self.skip, take_len);
            if out.num_columns() > 0
                && take_len.saturating_mul(2) < total
                && u32::try_from(take_len).is_ok()
            {
                let indices = UInt32Array::from_iter_values(0..take_len as u32);
                let compacted = take_record_batch(&out, &indices)?;
                out = gc_view_batch(&compacted)?;
            }
            emit_finalized_batch(
                out,
                result_operators.ops(),
                batch_size,
                &tx,
                measurement.as_deref(),
            )
            .await?;
            return Ok(true);
        }

        // Fewer than `skip + fetch` distinct groups existed in the entire input:
        // finalize via normal `GroupCountState` / `GroupedState` and apply `skip` / `fetch`.
        if let Some(int_state) = self.unfrozen_int_count.take() {
            int_state
                .emit_limited(
                    &self.schema,
                    self.skip,
                    self.fetch,
                    result_operators,
                    workers,
                    batch_size,
                    memory_pool,
                    tx,
                    measurement,
                )
                .await?;
            return Ok(false);
        }
        if self.unfrozen.radix.is_some() {
            let (lim_tx, mut lim_rx) = mpsc::channel(4);
            let schema = Arc::clone(&self.schema);
            let group_schema = Arc::clone(&self.group_schema);
            let partial_schema = Arc::clone(&self.unfrozen.partial_schema);
            let plan = self.plan;
            let state_col_counts = self.state_col_counts;
            let has_float_keys = self.has_float_keys;
            self.unfrozen.flush_to_radix(&lim_tx)?;
            self.unfrozen.release_preagg_reservation();
            let store = self.unfrozen.radix.take().expect("radix store");
            let spill = self.unfrozen.spill.take();
            let input_res = self.unfrozen.reservation;
            let merger = Arc::new(GroupedRadixMerger {
                schema,
                group_schema,
                partial_schema,
                plan,
                state_col_counts,
                has_float_keys,
            });
            let pool = Arc::clone(memory_pool);
            let skip = self.skip;
            let fetch = self.fetch;
            let meas_clone = measurement.clone();
            let emit_task = SpawnedTask::spawn(async move {
                finalize_and_emit_radix(
                    merger,
                    store,
                    input_res,
                    RadixFinalizeConfig {
                        workers,
                        batch_size,
                        memory_pool: &pool,
                        spill,
                        consumer_name: "MorselLimitedAggregateFinalize",
                        result_operators: ResultOpsRef::Empty,
                        measurement: meas_clone,
                        presized_partitions: None,
                        presized_groups: None,
                    },
                    lim_tx,
                )
                .await
            });
            let mut remaining_skip = skip;
            let mut remaining_fetch = fetch;
            while let Some(mut batch) = lim_rx.recv().await {
                let n = batch.num_rows();
                if n == 0 {
                    continue;
                }
                if remaining_skip >= n {
                    remaining_skip -= n;
                    continue;
                }
                if remaining_skip > 0 {
                    batch = batch.slice(remaining_skip, n - remaining_skip);
                    remaining_skip = 0;
                }
                if batch.num_rows() > remaining_fetch {
                    batch = batch.slice(0, remaining_fetch);
                }
                remaining_fetch -= batch.num_rows();
                emit_finalized_batch(
                    batch,
                    result_operators.ops(),
                    batch_size,
                    &tx,
                    measurement.as_deref(),
                )
                .await?;
                if remaining_fetch == 0 {
                    break;
                }
            }
            drop(lim_rx);
            emit_task.join().await.map_err(|e| {
                datafusion_common::exec_datafusion_err!(
                    "LimitedAggregate radix task failed: {e}"
                )
            })??;
            return Ok(false);
        }

        if self.unfrozen.group_values.is_empty() {
            return Ok(false);
        }
        let mut columns = self.unfrozen.group_values.emit(EmitTo::All)?;
        columns.extend(evaluate_fast_groups(
            &mut self.unfrozen.accumulators,
            self.plan.count_star_idx,
            &self.plan.output_plan,
        )?);
        let batch = RecordBatch::try_new(Arc::clone(&self.schema), columns)?;
        let total = batch.num_rows();
        if self.skip >= total {
            return Ok(false);
        }
        let take_len = (total - self.skip).min(self.fetch);
        if take_len == 0 {
            return Ok(false);
        }
        let out = batch.slice(self.skip, take_len);
        emit_finalized_batch(
            out,
            result_operators.ops(),
            batch_size,
            &tx,
            measurement.as_deref(),
        )
        .await?;
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Int64Array, StringArray};
    use arrow::datatypes::{DataType, Field};
    use datafusion_common_runtime::SpawnedTask;
    use datafusion_execution::memory_pool::{
        GreedyMemoryPool, MemoryConsumer, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion_expr::{LogicalPlan, col};
    use datafusion_functions_aggregate::expr_fn::{avg, count, max, min, sum};

    fn test_reservation(pool: &Arc<dyn MemoryPool>) -> MemoryReservation {
        MemoryConsumer::new("test_morsel_aggregate").register(pool)
    }

    #[tokio::test]
    async fn grouped_memory_reservation_tracks_growth_merge_peak_and_cleans_up()
    -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Utf8, true),
            Field::new("v", DataType::Int64, true),
        ]));
        let ctx = crate::prelude::SessionContext::new();
        let mem = Arc::new(crate::datasource::MemTable::try_new(
            Arc::clone(&input_schema),
            vec![vec![]],
        )?);
        ctx.register_table("t", mem)?;
        let logical = ctx
            .table("t")
            .await?
            .aggregate(
                vec![col("k")],
                vec![
                    sum(col("v")),
                    min(col("v")),
                    max(col("v")),
                    avg(datafusion_expr::cast(col("v"), DataType::Float64)),
                    count(col("v")),
                ],
            )?
            .into_unoptimized_plan();
        let LogicalPlan::Aggregate(aggregate) = logical else {
            unreachable!();
        };
        let sink = AggregateSink::try_new(&aggregate, &input_schema, &ctx.state())?
            .expect("valid aggregate sink");

        let make_batch = |start: usize, count: usize| -> Result<RecordBatch> {
            let keys: Vec<String> = (start..start + count)
                .map(|i| format!("key-{i:08}-padding-bytes"))
                .collect();
            let vals: Vec<i64> = (start..start + count).map(|i| i as i64).collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&input_schema),
                vec![
                    Arc::new(StringArray::from(keys)),
                    Arc::new(Int64Array::from(vals)),
                ],
            )?)
        };

        // Measure exact tracked bytes of one 1024-group worker state.
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut probe = sink.new_state(test_reservation(&unbounded))?;
        probe.add_batch(&make_batch(0, 1024)?)?;
        let one_worker_bytes = unbounded.reserved();
        assert!(one_worker_bytes > 0);
        drop(probe);
        assert_eq!(unbounded.reserved(), 0);

        // 1. Worker accumulation fails cleanly under a tight memory budget.
        let tight: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(one_worker_bytes / 2));
        {
            let mut state = sink.new_state(test_reservation(&tight))?;
            let err = state.add_batch(&make_batch(0, 1024)?).unwrap_err();
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted, got: {err}"
            );
        }
        assert_eq!(tight.reserved(), 0);

        // 2. Merge peak fails cleanly when two disjoint worker tables fit individually,
        //    but growing the merged table while holding emitted state exceeds the budget.
        let merge_budget = one_worker_bytes * 2 + one_worker_bytes / 4;
        let merge_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(merge_budget));
        let (tx, _rx) = mpsc::channel(2);
        {
            let mut a = sink.new_state(test_reservation(&merge_pool))?;
            let mut b = sink.new_state(test_reservation(&merge_pool))?;
            a.add_batch(&make_batch(0, 1024)?)?;
            b.add_batch(&make_batch(1024, 1024)?)?;
            assert_eq!(merge_pool.reserved(), 2 * one_worker_bytes);
            let err = a.merge_from(b, &tx).await.unwrap_err();
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "expected ResourcesExhausted at merge peak, got: {err}"
            );
        }
        assert_eq!(merge_pool.reserved(), 0);

        // 3. Full accumulate + merge + bounded emit releases all memory.
        let ample: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(one_worker_bytes * 16));
        let (tx, mut rx) = mpsc::channel(4);
        let mut a = sink.new_state(test_reservation(&ample))?;
        let mut b = sink.new_state(test_reservation(&ample))?;
        a.add_batch(&make_batch(0, 200)?)?;
        b.add_batch(&make_batch(100, 200)?)?;
        assert!(a.merge_from(b, &tx).await?);
        assert!(ample.reserved() > 0);
        let finalized = sink.finalize(a);
        let emit_pool = Arc::clone(&ample);
        let emit = SpawnedTask::spawn(async move {
            finalized
                .emit(ResultOpsRef::Empty, 1, 64, &emit_pool, tx, None)
                .await
        });
        let mut total_rows = 0;
        while let Some(batch) = rx.recv().await {
            assert!(batch.num_rows() <= 64);
            total_rows += batch.num_rows();
        }
        emit.join_unwind().await.unwrap()?;
        assert_eq!(total_rows, 300);
        assert_eq!(ample.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn direct_grouped_selection_views_and_memory_limits() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("v", DataType::Int64, true),
            Field::new("f", DataType::Float64, true),
        ]));
        let ctx = crate::prelude::SessionContext::new();
        let mem = Arc::new(crate::datasource::MemTable::try_new(
            Arc::clone(&input_schema),
            vec![vec![]],
        )?);
        ctx.register_table("t", mem)?;
        let logical = ctx
            .table("t")
            .await?
            .aggregate(
                vec![col("k")],
                vec![
                    count(datafusion_expr::lit(1i64)),
                    count(col("v")),
                    sum(col("v")),
                    min(col("v")),
                    max(col("v")),
                    avg(col("f")),
                ],
            )?
            .into_unoptimized_plan();
        let LogicalPlan::Aggregate(aggregate) = logical else {
            unreachable!();
        };
        let sink = AggregateSink::try_new(&aggregate, &input_schema, &ctx.state())?
            .expect("valid aggregate sink");
        assert!(sink.direct_grouped.is_some());

        let base = RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![
                Arc::new(Int32Array::from(vec![
                    Some(99),
                    Some(1),
                    None,
                    Some(1),
                    Some(2),
                    None,
                    Some(2),
                    Some(88),
                ])),
                Arc::new(Int64Array::from(vec![
                    Some(999),
                    Some(10),
                    None,
                    Some(20),
                    None,
                    Some(5),
                    Some(30),
                    Some(888),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(99.0),
                    Some(1.0),
                    Some(2.0),
                    Some(3.0),
                    None,
                    Some(4.0),
                    Some(6.0),
                    Some(88.0),
                ])),
            ],
        )?;
        // Slice offset=1, len=6 -> keys: [1, NULL, 1, 2, NULL, 2]
        let sliced = base.slice(1, 6);
        let mask = arrow::array::BooleanArray::from(vec![
            Some(true),  // idx 0: k=1, v=10, f=1.0
            Some(true),  // idx 1: k=NULL, v=NULL, f=2.0
            None,        // idx 2: rejected (NULL predicate)
            Some(true),  // idx 3: k=2, v=NULL, f=NULL
            Some(true),  // idx 4: k=NULL, v=5, f=4.0
            Some(false), // idx 5: rejected
        ]);
        let view_mask = BatchView::from_boolean_array(sliced.clone(), &mask)?;
        let view_idx = view_mask.clone().with_indices_selection();

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let mut s_mask = sink.new_state(test_reservation(&pool))?;
        let mut s_idx = sink.new_state(test_reservation(&pool))?;
        s_mask.add_view(&view_mask)?;
        s_idx.add_view(&view_idx)?;

        // Merge both workers -> doubles counts/sums while preserving min/max/avg.
        let (tx, mut rx) = mpsc::channel(4);
        assert!(s_mask.merge_from(s_idx, &tx).await?);
        let finalized = sink.finalize(s_mask);
        let emit_pool = Arc::clone(&pool);
        let emit = SpawnedTask::spawn(async move {
            finalized
                .emit(ResultOpsRef::Empty, 1, 2, &emit_pool, tx, None)
                .await
        });
        let mut results = std::collections::BTreeMap::new();
        while let Some(batch) = rx.recv().await {
            let ks = batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap();
            let c_star = batch
                .column(1)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let c_val = batch
                .column(2)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let sums = batch
                .column(3)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let mins = batch
                .column(4)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let maxs = batch
                .column(5)
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap();
            let avgs = batch
                .column(6)
                .as_any()
                .downcast_ref::<Float64Array>()
                .unwrap();
            for i in 0..batch.num_rows() {
                let k = ks.is_valid(i).then(|| ks.value(i));
                results.insert(
                    k,
                    (
                        c_star.value(i),
                        c_val.value(i),
                        sums.is_valid(i).then(|| sums.value(i)),
                        mins.is_valid(i).then(|| mins.value(i)),
                        maxs.is_valid(i).then(|| maxs.value(i)),
                        avgs.is_valid(i).then(|| avgs.value(i)),
                    ),
                );
            }
        }
        emit.join_unwind().await.unwrap()?;
        assert_eq!(pool.reserved(), 0);
        assert_eq!(results.len(), 3);
        assert_eq!(
            results[&Some(1)],
            (2, 2, Some(20), Some(10), Some(10), Some(1.0))
        );
        assert_eq!(results[&Some(2)], (2, 0, None, None, None, None));
        assert_eq!(
            results[&None],
            (4, 2, Some(10), Some(5), Some(5), Some(3.0))
        );

        // Tight memory pool fails cleanly and releases all memory on drop.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
        {
            let big = RecordBatch::try_new(
                Arc::clone(&input_schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(0..1024)),
                    Arc::new(Int64Array::from_iter_values(0..1024)),
                    Arc::new(Float64Array::from_iter_values((0..1024).map(|i| i as f64))),
                ],
            )?;
            let mut state = sink.new_state(test_reservation(&tight))?;
            let err = state.add_view(&BatchView::all(big)).unwrap_err();
            assert!(
                matches!(err, DataFusionError::ResourcesExhausted(_)),
                "{err}"
            );
        }
        assert_eq!(tight.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn direct_grouped_count_col_handles_null_type_and_dict_logical_nulls_across_selections()
    -> Result<()> {
        let dict_type =
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8));
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, true),
            Field::new("n", DataType::Null, true),
            Field::new("d", dict_type, true),
        ]));
        let ctx = crate::prelude::SessionContext::new();
        let mem = Arc::new(crate::datasource::MemTable::try_new(
            Arc::clone(&input_schema),
            vec![vec![]],
        )?);
        ctx.register_table("t", mem)?;
        let logical = ctx
            .table("t")
            .await?
            .aggregate(vec![col("k")], vec![count(col("n")), count(col("d"))])?
            .into_unoptimized_plan();
        let LogicalPlan::Aggregate(aggregate) = logical else {
            unreachable!();
        };
        let sink = AggregateSink::try_new(&aggregate, &input_schema, &ctx.state())?
            .expect("valid aggregate sink");
        assert!(sink.direct_grouped.is_some());

        let dict_values = Arc::new(StringArray::from(vec![Some("a"), None, Some("b")]));
        let dict_keys = Int32Array::from(vec![
            Some(0), // k=1, "a" -> counted
            Some(1), // k=1, NULL in dict -> NOT counted
            None,    // k=1, NULL key -> NOT counted
            Some(2), // k=2, "b" -> counted
            Some(1), // k=2, NULL in dict -> NOT counted
        ]);
        let dict_arr =
            arrow::array::DictionaryArray::<Int32Type>::try_new(dict_keys, dict_values)?;
        let batch = RecordBatch::try_new(
            Arc::clone(&input_schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 1, 1, 2, 2])),
                Arc::new(arrow::array::NullArray::new(5)),
                Arc::new(dict_arr),
            ],
        )?;

        let mask = arrow::array::BooleanArray::from(vec![true, true, false, true, true]);
        let view_all = BatchView::all(batch.clone());
        let view_mask = BatchView::from_boolean_array(batch, &mask)?;
        let view_idx = view_mask.clone().with_indices_selection();

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        for (label, view) in [
            ("all", view_all),
            ("mask", view_mask),
            ("indices", view_idx),
        ] {
            let mut state = sink.new_state(test_reservation(&pool))?;
            state.add_view(&view)?;
            let (tx, mut rx) = mpsc::channel(4);
            let finalized = sink.finalize(state);
            let emit_pool = Arc::clone(&pool);
            let emit = SpawnedTask::spawn(async move {
                finalized
                    .emit(ResultOpsRef::Empty, 1, 16, &emit_pool, tx, None)
                    .await
            });
            let mut map = std::collections::BTreeMap::new();
            while let Some(b) = rx.recv().await {
                let ks = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
                let cn = b.column(1).as_any().downcast_ref::<Int64Array>().unwrap();
                let cd = b.column(2).as_any().downcast_ref::<Int64Array>().unwrap();
                for i in 0..b.num_rows() {
                    map.insert(ks.value(i), (cn.value(i), cd.value(i)));
                }
            }
            emit.join_unwind().await.unwrap()?;
            assert_eq!(map[&1], (0, 1), "{label}");
            assert_eq!(map[&2], (0, 1), "{label}");
        }
        assert_eq!(pool.reserved(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn cse_and_avg_sharing_reduces_physical_accumulators() -> Result<()> {
        // TPC-H Q1 non-nullable schema: 4 SUM + 3 AVG + COUNT(*) = 8 output aggs,
        // should collapse to 6 physical accumulators (5 SUMs + 1 COUNT(*)).
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("rf", DataType::Utf8View, false),
            Field::new("ls", DataType::Utf8View, false),
            Field::new("qty", DataType::Decimal128(15, 2), false),
            Field::new("price", DataType::Decimal128(15, 2), false),
            Field::new("disc", DataType::Decimal128(15, 2), false),
            Field::new("tax", DataType::Decimal128(15, 2), false),
        ]));
        let ctx = crate::prelude::SessionContext::new();
        let mem = Arc::new(crate::datasource::MemTable::try_new(
            Arc::clone(&input_schema),
            vec![vec![]],
        )?);
        ctx.register_table("t", mem)?;
        let logical = ctx
            .table("t")
            .await?
            .aggregate(
                vec![col("rf"), col("ls")],
                vec![
                    sum(col("qty")).alias("s_qty"),
                    sum(col("qty")).alias("s_qty_dup"),
                    sum(col("price")).alias("s_price"),
                    avg(col("qty")).alias("a_qty"),
                    avg(col("qty")).alias("a_qty_dup"),
                    avg(col("price")).alias("a_price"),
                    avg(col("disc")).alias("a_disc"),
                    count(datafusion_expr::lit(1i64)).alias("c1"),
                    count(datafusion_expr::lit(2i64)).alias("c2"),
                ],
            )?
            .into_unoptimized_plan();
        let LogicalPlan::Aggregate(aggregate) = logical else {
            unreachable!();
        };
        let sink = AggregateSink::try_new(&aggregate, &input_schema, &ctx.state())?
            .expect("valid aggregate sink");
        // 9 outputs -> 4 physical accumulators:
        // sum(qty), sum(price), sum(disc), count(*)!
        assert_eq!(sink.aggr_exprs.len(), 9);
        assert_eq!(sink.physical_accumulator_count(), 4);
        Ok(())
    }

    #[tokio::test]
    async fn tpch_q1_q6_q15_fast_paths_fire() -> Result<()> {
        let input_schema = Arc::new(Schema::new(vec![
            Field::new("l_suppkey", DataType::Int64, true),
            Field::new("l_quantity", DataType::Decimal128(15, 2), true),
            Field::new("l_extendedprice", DataType::Decimal128(15, 2), true),
            Field::new("l_discount", DataType::Decimal128(15, 2), true),
            Field::new("l_tax", DataType::Decimal128(15, 2), true),
            Field::new("l_returnflag", DataType::Utf8View, true),
            Field::new("l_linestatus", DataType::Utf8View, true),
        ]));
        let ctx = crate::prelude::SessionContext::new();
        let mem = Arc::new(crate::datasource::MemTable::try_new(
            Arc::clone(&input_schema),
            vec![vec![]],
        )?);
        ctx.register_table("lineitem", mem)?;

        // Q1: check AggregateSink plan after DataFusion logical optimizer
        let q1_plan = ctx
            .sql(
                "SELECT l_returnflag, l_linestatus,
                    SUM(l_quantity), SUM(l_extendedprice),
                    SUM(l_extendedprice * (1 - l_discount)),
                    SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)),
                    AVG(l_quantity), AVG(l_extendedprice), AVG(l_discount),
                    COUNT(*)
                 FROM lineitem GROUP BY l_returnflag, l_linestatus",
            )
            .await?
            .into_optimized_plan()?;
        let mut q1_agg = None;
        let _ = datafusion_common::tree_node::TreeNode::apply(&q1_plan, |node| {
            if let LogicalPlan::Aggregate(agg) = node {
                q1_agg = Some(agg.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let q1_agg = q1_agg.expect("q1 agg");
        let q1_in_schema: SchemaRef = Arc::new(q1_agg.input.schema().as_arrow().clone());
        let q1_sink = AggregateSink::try_new(&q1_agg, &q1_in_schema, &ctx.state())?
            .expect("q1 sink");
        for (i, phys) in q1_sink.plan.phys_aggrs.iter().enumerate() {
            if let PhysAggKind::SumDecimal128 { fast_input, .. } = &phys.kind {
                assert!(
                    fast_input.is_some(),
                    "Q1 SumDecimal128[{i}] did not match fast_input! arg={:?}",
                    phys.args[0]
                );
            }
        }
        // Check Q15 uses DirectGroupedSpec with fused Decimal128Input
        let q15_plan = ctx
            .sql(
                "SELECT l_suppkey, SUM(l_extendedprice * (1 - l_discount))
                 FROM lineitem GROUP BY l_suppkey",
            )
            .await?
            .into_optimized_plan()?;
        let mut q15_agg = None;
        let _ = datafusion_common::tree_node::TreeNode::apply(&q15_plan, |node| {
            if let LogicalPlan::Aggregate(agg) = node {
                q15_agg = Some(agg.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let q15_agg = q15_agg.expect("q15 agg");
        let q15_in_schema: SchemaRef =
            Arc::new(q15_agg.input.schema().as_arrow().clone());
        let q15_sink = AggregateSink::try_new(&q15_agg, &q15_in_schema, &ctx.state())?
            .expect("q15 sink");
        assert!(
            q15_sink.direct_grouped.is_some(),
            "Q15 should use DirectGroupedSpec; phys={:?}",
            q15_sink.plan.phys_aggrs
        );

        // Decimal128(26, 2) must NOT share AVG's Decimal256 sum with SUM's i128 sum.
        let wide_schema = Arc::new(Schema::new(vec![
            Field::new("d25", DataType::Decimal128(25, 2), false),
            Field::new("d26", DataType::Decimal128(26, 2), false),
        ]));
        let wide_ctx = crate::prelude::SessionContext::new();
        wide_ctx.register_table(
            "w",
            Arc::new(crate::datasource::MemTable::try_new(
                Arc::clone(&wide_schema),
                vec![vec![]],
            )?),
        )?;
        let wide_plan = wide_ctx
            .sql("SELECT SUM(d25), AVG(d25), SUM(d26), AVG(d26), COUNT(*) FROM w")
            .await?
            .into_optimized_plan()?;
        let mut wide_agg = None;
        let _ = datafusion_common::tree_node::TreeNode::apply(&wide_plan, |node| {
            if let LogicalPlan::Aggregate(agg) = node {
                wide_agg = Some(agg.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let wide_agg = wide_agg.expect("wide agg");
        let wide_in_schema: SchemaRef =
            Arc::new(wide_agg.input.schema().as_arrow().clone());
        let wide_sink =
            AggregateSink::try_new(&wide_agg, &wide_in_schema, &wide_ctx.state())?
                .expect("wide sink");
        // d25 shares SUM + COUNT(*) -> 1 sum + 1 count(*)
        // d26 keeps separate SUM + Generic AVG -> 1 sum + 1 generic avg
        // Total: 4 physical accumulators for 5 outputs!
        assert_eq!(wide_sink.physical_accumulator_count(), 4);
        assert!(matches!(
            wide_sink.plan.output_plan[1],
            OutputAggPlan::AvgFromSumCount { .. }
        ));
        assert!(matches!(
            wide_sink.plan.output_plan[3],
            OutputAggPlan::Direct { .. }
        ));

        // InlineTwoUtf8ViewGroupValues seamlessly promotes on >12-byte strings while
        // preserving group IDs and NULL handling.
        let gv_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Utf8View, true),
            Field::new("b", DataType::Utf8View, true),
        ]));
        let mut gv = FastGroupValues::new(gv_schema)?;
        assert!(matches!(gv, FastGroupValues::TwoUtf8View(_)));
        let b1: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from(vec![
                Some("A"),
                None,
                Some("A"),
                Some("N"),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("F"),
                Some("O"),
                Some("F"),
                None,
            ])),
        ];
        let mut gids = Vec::new();
        gv.intern(&b1, &mut gids)?;
        assert_eq!(gids, vec![0, 1, 0, 2]);
        assert!(matches!(gv, FastGroupValues::TwoUtf8View(_)));

        let b2: Vec<ArrayRef> = vec![
            Arc::new(StringViewArray::from(vec![
                Some("A"),
                Some("this-is-a-non-inlined-long-string"),
                None,
            ])),
            Arc::new(StringViewArray::from(vec![Some("F"), Some("O"), Some("O")])),
        ];
        gv.intern(&b2, &mut gids)?;
        assert!(matches!(gv, FastGroupValues::Generic(_)));
        assert_eq!(gids, vec![0, 3, 1]);
        assert_eq!(gv.len(), 4);

        // Int32/Int64 AVG must accumulate in Float64 (never sharing integer SUM) so
        // values or sums above 2^53 match stock DataFusion bit-for-bit, while COUNT
        // and duplicate AVG expressions are still shared.
        let int_schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int64, true),
        ]));
        let int_ctx = crate::prelude::SessionContext::new();
        int_ctx.register_table(
            "ints",
            Arc::new(crate::datasource::MemTable::try_new(
                Arc::clone(&int_schema),
                vec![vec![]],
            )?),
        )?;
        let int_plan = int_ctx
            .sql(
                "SELECT SUM(a) AS sa, AVG(a) AS aa, SUM(b) AS sb, AVG(b) AS ab, COUNT(b) AS cb, COUNT(*) AS cs FROM ints",
            )
            .await?
            .into_optimized_plan()?;
        let mut int_agg = None;
        let _ = datafusion_common::tree_node::TreeNode::apply(&int_plan, |node| {
            if let LogicalPlan::Aggregate(agg) = node {
                int_agg = Some(agg.clone());
            }
            Ok(TreeNodeRecursion::Continue)
        });
        let int_agg = int_agg.expect("int agg");
        let int_in_schema: SchemaRef =
            Arc::new(int_agg.input.schema().as_arrow().clone());
        let int_sink =
            AggregateSink::try_new(&int_agg, &int_in_schema, &int_ctx.state())?
                .expect("int sink");
        for plan in &int_sink.plan.output_plan {
            if let OutputAggPlan::AvgFromSumCount {
                sum_phys_idx, kind, ..
            } = plan
            {
                assert!(matches!(kind, SharedAvgKind::Float64));
                assert!(matches!(
                    int_sink.plan.phys_aggrs[*sum_phys_idx].kind,
                    PhysAggKind::SumFloat64 { .. }
                ));
            }
        }
        // AVG(b) shares COUNT(b)'s physical accumulator while keeping its sum in Float64.
        match (&int_sink.plan.output_plan[3], &int_sink.plan.output_plan[4]) {
            (
                OutputAggPlan::AvgFromSumCount {
                    count_phys_idx: avg_cnt,
                    ..
                },
                OutputAggPlan::Direct {
                    phys_idx: explicit_cnt,
                },
            ) => assert_eq!(avg_cnt, explicit_cnt),
            other => panic!("expected AVG(b) to share COUNT(b), got {other:?}"),
        }
        Ok(())
    }

    #[test]
    fn collect_new_group_row_indices_handles_out_of_order_group_ids() {
        // Simulate `GroupValuesColumn::scalarized_intern_remaining` assigning
        // new group IDs out of row order (e.g. row 0 gets prev_len+2, row 2
        // gets prev_len+0, row 3 repeats prev_len+2, row 4 gets prev_len+1).
        let prev_len = 10usize;
        let new_len = 13usize;
        let group_indices = [12, 3, 10, 12, 11, 10, 0];
        let mut seen = Vec::new();
        let mut out = Vec::new();
        collect_new_group_row_indices(
            &group_indices,
            prev_len,
            new_len,
            10,
            &mut seen,
            &mut out,
        );
        assert_eq!(out, vec![0, 2, 4]);

        // Also verify `max_count` caps the collected rows cleanly.
        collect_new_group_row_indices(
            &group_indices,
            prev_len,
            new_len,
            2,
            &mut seen,
            &mut out,
        );
        assert_eq!(out, vec![0, 2]);
    }

    #[tokio::test]
    async fn radix_chunks_skip_hashes_for_packed_multi_int_and_boolean_store_for_utf8view()
    -> Result<()> {
        let non_null_multi_int = Schema::new(vec![
            Field::new("a", DataType::Int64, false),
            Field::new("b", DataType::Int32, false),
        ]);
        let nullable_multi_int = Schema::new(vec![
            Field::new("a", DataType::Int64, true),
            Field::new("b", DataType::Int32, true),
        ]);
        let single_bool = Schema::new(vec![Field::new("b", DataType::Boolean, true)]);
        let single_utf8view =
            Schema::new(vec![Field::new("s", DataType::Utf8View, true)]);
        let two_utf8view = Schema::new(vec![
            Field::new("s1", DataType::Utf8View, true),
            Field::new("s2", DataType::Utf8View, true),
        ]);

        assert!(!group_schema_consumes_hashes(&non_null_multi_int));
        assert!(!group_schema_consumes_hashes(&nullable_multi_int));
        assert!(!group_schema_consumes_hashes(&single_bool));
        assert!(group_schema_consumes_hashes(&single_utf8view));
        assert!(group_schema_consumes_hashes(&two_utf8view));

        assert!(!distinct_schema_consumes_hashes(&non_null_multi_int));
        assert!(distinct_schema_consumes_hashes(&nullable_multi_int));
        assert!(!distinct_schema_consumes_hashes(&single_bool));
        assert!(distinct_schema_consumes_hashes(&single_utf8view));

        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let (tx, _rx) = mpsc::channel(4);

        // 1. Non-null (Int64, Int32) GROUP BY flush -> RadixChunk.hashes == None
        {
            let schema = Arc::new(Schema::new(vec![
                Field::new("a", DataType::Int64, false),
                Field::new("b", DataType::Int32, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(0..64i64)),
                    Arc::new(Int32Array::from_iter_values(0..64i32)),
                    Arc::new(Int64Array::from_iter_values(0..64i64)),
                ],
            )?;
            let ctx = crate::prelude::SessionContext::new();
            ctx.register_table(
                "t",
                Arc::new(crate::datasource::MemTable::try_new(
                    Arc::clone(&schema),
                    vec![vec![batch.clone()]],
                )?),
            )?;
            let logical = ctx
                .table("t")
                .await?
                .aggregate(vec![col("a"), col("b")], vec![sum(col("v"))])?
                .into_unoptimized_plan();
            let LogicalPlan::Aggregate(agg) = logical else {
                unreachable!();
            };
            let sink = AggregateSink::try_new(&agg, &schema, &ctx.state())?
                .expect("multi-int grouped sink");
            let res = MemoryConsumer::new("test").register(&pool);
            let mut state = sink.new_state(res)?;
            let AggregateState::Grouped(ref mut gs) = state else {
                panic!("expected GroupedState");
            };
            gs.add_view(&BatchView::all(batch), &tx)?;
            gs.flush_to_radix(&tx)?;
            let radix = gs.radix.as_ref().expect("radix store populated");
            assert!(!radix.mem_chunks.is_empty());
            assert!(radix.mem_chunks.iter().all(|c| c.hashes.is_none()));
        }

        // 2. Single Utf8View GROUP BY flush -> RadixChunk.hashes == Some(..)
        {
            let schema = Arc::new(Schema::new(vec![
                Field::new("url", DataType::Utf8View, true),
                Field::new("v", DataType::Int64, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(
                        (0..64)
                            .map(|i| {
                                Some(format!(
                                    "https://clickbench.example.org/events/{i:06}"
                                ))
                            })
                            .collect::<Vec<_>>(),
                    )),
                    Arc::new(Int64Array::from_iter_values(0..64i64)),
                ],
            )?;
            let ctx = crate::prelude::SessionContext::new();
            ctx.register_table(
                "t",
                Arc::new(crate::datasource::MemTable::try_new(
                    Arc::clone(&schema),
                    vec![vec![batch.clone()]],
                )?),
            )?;
            let logical = ctx
                .table("t")
                .await?
                .aggregate(vec![col("url")], vec![sum(col("v"))])?
                .into_unoptimized_plan();
            let LogicalPlan::Aggregate(agg) = logical else {
                unreachable!();
            };
            let sink = AggregateSink::try_new(&agg, &schema, &ctx.state())?
                .expect("utf8view grouped sink");
            let res = MemoryConsumer::new("test").register(&pool);
            let mut state = sink.new_state(res)?;
            let AggregateState::Grouped(ref mut gs) = state else {
                panic!("expected GroupedState");
            };
            gs.add_view(&BatchView::all(batch), &tx)?;
            gs.flush_to_radix(&tx)?;
            let radix = gs.radix.as_ref().expect("radix store populated");
            assert!(!radix.mem_chunks.is_empty());
            for chunk in &radix.mem_chunks {
                assert!(chunk.hashes.is_some());
                for p in 0..radix.num_partitions() {
                    if let Some(slice) = chunk.part_slice(p) {
                        let mut expected = Vec::new();
                        hash_group_columns(
                            &[Arc::clone(slice.column(0))],
                            false,
                            &mut expected,
                        )?;
                        assert_eq!(chunk.part_hashes(p), Some(expected.as_slice()));
                    }
                }
            }
        }

        // 3. Inline TwoUtf8View GROUP BY flush -> RadixChunk.hashes == None
        {
            let schema = Arc::new(Schema::new(vec![
                Field::new("s1", DataType::Utf8View, false),
                Field::new("s2", DataType::Utf8View, false),
                Field::new("v", DataType::Int64, false),
            ]));
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(
                        (0..64).map(|i| format!("a{i:03}")).collect::<Vec<_>>(),
                    )),
                    Arc::new(StringViewArray::from(
                        (0..64).map(|i| format!("b{i:03}")).collect::<Vec<_>>(),
                    )),
                    Arc::new(Int64Array::from_iter_values(0..64i64)),
                ],
            )?;
            let ctx = crate::prelude::SessionContext::new();
            ctx.register_table(
                "t",
                Arc::new(crate::datasource::MemTable::try_new(
                    Arc::clone(&schema),
                    vec![vec![batch.clone()]],
                )?),
            )?;
            let logical = ctx
                .table("t")
                .await?
                .aggregate(vec![col("s1"), col("s2")], vec![sum(col("v"))])?
                .into_unoptimized_plan();
            let LogicalPlan::Aggregate(agg) = logical else {
                unreachable!();
            };
            let sink = AggregateSink::try_new(&agg, &schema, &ctx.state())?
                .expect("two utf8view grouped sink");
            let res = MemoryConsumer::new("test").register(&pool);
            let mut state = sink.new_state(res)?;
            let AggregateState::Grouped(ref mut gs) = state else {
                panic!("expected GroupedState");
            };
            gs.add_view(&BatchView::all(batch), &tx)?;
            gs.flush_to_radix(&tx)?;
            let radix = gs.radix.as_ref().expect("radix store populated");
            assert!(!radix.mem_chunks.is_empty());
            assert!(radix.mem_chunks.iter().all(|c| c.hashes.is_none()));
        }

        Ok(())
    }
}
