// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Utilities to push down of DataFusion filter predicates (any DataFusion
//! `PhysicalExpr` that evaluates to a [`BooleanArray`]) to the parquet decoder
//! level in `arrow-rs`.
//!
//! DataFusion will use a `ParquetRecordBatchStream` to read data from parquet
//! into [`RecordBatch`]es.
//!
//! The `ParquetRecordBatchStream` takes an optional `RowFilter` which is itself
//! a Vec of `Box<dyn ArrowPredicate>`. During decoding, the predicates are
//! evaluated in order, to generate a mask which is used to avoid decoding rows
//! in projected columns which do not pass the filter which can significantly
//! reduce the amount of compute required for decoding and thus improve query
//! performance.
//!
//! Since the predicates are applied serially in the order defined in the
//! `RowFilter`, the optimal ordering depends on the exact filters. The best
//! filters to execute first have two properties:
//!
//! 1. They are relatively inexpensive to evaluate (e.g. they read
//!    column chunks which are relatively small)
//!
//! 2. They filter many (contiguous) rows, reducing the amount of decoding
//!    required for subsequent filters and projected columns
//!
//! If requested, this code will reorder the filters based on heuristics try and
//! reduce the evaluation cost.
//!
//! The basic algorithm for constructing the `RowFilter` is as follows
//!
//! 1. Break conjunctions into separate predicates. An expression
//!    like `a = 1 AND (b = 2 AND c = 3)` would be
//!    separated into the expressions `a = 1`, `b = 2`, and `c = 3`.
//! 2. Determine whether each predicate can be evaluated as an `ArrowPredicate`.
//! 3. Determine, for each predicate, the total compressed size of all
//!    columns required to evaluate the predicate.
//! 4. Re-order predicates by total size (from step 3).
//! 5. "Compile" each predicate `Expr` to a `DatafusionArrowPredicate`.
//! 6. Build the `RowFilter` from the ordered predicates.
//!
//! List-aware predicates (for example, `array_has`, `array_has_all`, and
//! `array_has_any`) can be evaluated directly during Parquet decoding.
//! Struct field access via `get_field` is also supported when the accessed
//! leaf is a primitive type. Filters that reference entire struct columns
//! rather than individual fields cannot be pushed down and are instead
//! evaluated after the full batches are materialized.
//!
//! For example, given a struct column `s {name: Utf8, value: Int32}`:
//! - `WHERE s['value'] > 5` — pushed down (accesses a primitive leaf)
//! - `WHERE s IS NOT NULL`  — not pushed down (references the whole struct)

use std::sync::Arc;

use arrow::array::{Array, BooleanArray, BooleanBufferBuilder};
use arrow::compute::filter_record_batch;
use arrow::datatypes::{DataType, Schema, SchemaRef};
use arrow::error::{ArrowError, Result as ArrowResult};
use arrow::record_batch::RecordBatch;
use parquet::arrow::ProjectionMask;
use parquet::arrow::arrow_reader::{ArrowPredicate, RowFilter};
use parquet::file::metadata::ParquetMetaData;

use datafusion_common::Result;
use datafusion_common::cast::as_boolean_array;
use datafusion_common::tree_node::TreeNode;
use datafusion_expr::Operator;
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterTracking, InListExpr, IsNotNullExpr, IsNullExpr,
    LikeExpr, Literal, NotExpr,
};
use datafusion_physical_expr::utils::{collect_columns, reassign_expr_columns};
use datafusion_physical_expr::{PhysicalExpr, conjunction, split_conjunction};

use datafusion_physical_plan::metrics;
use datafusion_pruning::PruningPredicateBuilder;

use super::ParquetFileMetrics;
use super::pruning::build_inverted_predicate;
use super::row_group_filter::RowGroupPruningStatistics;
use super::supported_predicates::supports_list_predicates;
use crate::projection_read_plan::{
    ParquetReadPlan, PushdownChecker, PushdownColumns, assemble_read_plan,
    build_read_plan_with_cast_clipping,
};

/// A "compiled" predicate passed to `ParquetRecordBatchStream` to perform
/// row-level filtering during parquet decoding.
///
/// See the module level documentation for more information.
///
/// Implements the `ArrowPredicate` trait used by the parquet decoder
///
/// An expression can be evaluated as a `DatafusionArrowPredicate` if it:
/// * Does not reference any projected columns
/// * References either primitive columns or list columns used by
///   supported predicates (such as `array_has_all` or NULL checks).
/// * References struct fields via `get_field` where the accessed leaf
///   is a primitive type (e.g. `get_field(struct_col, 'field') > 5`).
///   Direct references to whole struct columns are still evaluated after
///   decoding.
#[derive(Debug)]
pub(crate) struct DatafusionArrowPredicate {
    /// Ordered filter expressions over `projection_mask`. In the common case
    /// (ungrouped, or grouped infallible conjuncts) this holds a single
    /// expression. When a potentially-fallible conjunct (e.g. `CAST`, division)
    /// follows a guard on the same column (`s <> '' AND CAST(s AS INT) > 5`),
    /// stages run sequentially on only the surviving rows so earlier guards
    /// prevent errors while still decoding the column once.
    physical_exprs: Vec<Arc<dyn PhysicalExpr>>,
    /// Path to the leaf columns in the parquet schema required to evaluate the
    /// expression
    projection_mask: ProjectionMask,
    /// how many rows were filtered out by this predicate
    rows_pruned: metrics::Count,
    /// how many rows passed this predicate
    rows_matched: metrics::Count,
    /// how long was spent evaluating this predicate
    time: metrics::Time,
}

impl DatafusionArrowPredicate {
    /// Create a new `DatafusionArrowPredicate` from a `FilterCandidate`.
    ///
    /// Production code goes through [`prebuild_row_filter_candidates`] +
    /// [`row_filter_from_prebuilt`]; this constructor remains as a test
    /// convenience for exercising a single candidate.
    #[cfg(test)]
    pub fn try_new(
        candidate: FilterCandidate,
        rows_pruned: metrics::Count,
        rows_matched: metrics::Count,
        time: metrics::Time,
    ) -> Result<Self> {
        let physical_exprs = candidate
            .exprs
            .into_iter()
            .map(|expr| {
                reassign_expr_columns(expr, &candidate.read_plan.projected_schema)
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            physical_exprs,
            projection_mask: candidate.read_plan.projection_mask,
            rows_pruned,
            rows_matched,
            time,
        })
    }

    fn eval_single_mask(
        expr: &Arc<dyn PhysicalExpr>,
        batch: &RecordBatch,
    ) -> Result<BooleanArray> {
        let array = expr.evaluate(batch)?.into_array(batch.num_rows())?;
        Ok(as_boolean_array(&array)?.clone())
    }

    fn eval_staged(&self, batch: &RecordBatch) -> Result<BooleanArray> {
        let mut mask = Self::eval_single_mask(&self.physical_exprs[0], batch)?;
        if self.physical_exprs.len() == 1 {
            return Ok(mask);
        }
        let num_rows = batch.num_rows();
        for expr in &self.physical_exprs[1..] {
            let surviving = mask.true_count();
            if surviving == 0 {
                break;
            }
            if surviving == num_rows {
                mask = Self::eval_single_mask(expr, batch)?;
                continue;
            }
            let sub_batch = filter_record_batch(batch, &mask)?;
            let sub_mask = Self::eval_single_mask(expr, &sub_batch)?;
            let mut builder = BooleanBufferBuilder::new(num_rows);
            builder.append_n(num_rows, false);
            let mut sub_idx = 0usize;
            for row_idx in 0..num_rows {
                if mask.is_valid(row_idx) && mask.value(row_idx) {
                    if sub_mask.is_valid(sub_idx) && sub_mask.value(sub_idx) {
                        builder.set_bit(row_idx, true);
                    }
                    sub_idx += 1;
                }
            }
            debug_assert_eq!(sub_idx, sub_mask.len());
            mask = BooleanArray::new(builder.finish(), None);
        }
        Ok(mask)
    }
}

impl ArrowPredicate for DatafusionArrowPredicate {
    fn projection(&self) -> &ProjectionMask {
        &self.projection_mask
    }

    fn evaluate(&mut self, batch: RecordBatch) -> ArrowResult<BooleanArray> {
        // scoped timer updates on drop
        let mut timer = self.time.timer();

        self.eval_staged(&batch)
            .inspect(|bool_arr| {
                let num_matched = bool_arr.true_count();
                let num_pruned = bool_arr.len() - num_matched;
                self.rows_pruned.add(num_pruned);
                self.rows_matched.add(num_matched);
                timer.stop();
            })
            // `ExternalError` is the only `ArrowError` variant that keeps a
            // source, and therefore the only one that leaves the original error
            // recoverable (see `DataFusionError::find_root`)
            .map_err(|e| {
                ArrowError::ExternalError(Box::new(
                    e.context("Error evaluating filter predicate"),
                ))
            })
    }
}

/// A candidate expression for creating a `RowFilter`.
///
/// Each candidate contains the expression as well as data to estimate the cost
/// of evaluating the resulting expression.
///
/// See the module level documentation for more information.
pub(crate) struct FilterCandidate {
    exprs: Vec<Arc<dyn PhysicalExpr>>,
    last_is_infallible: bool,
    /// Estimate for the total number of bytes that will need to be processed
    /// to evaluate this filter. This is used to estimate the cost of evaluating
    /// the filter and to order the filters when `reorder_predicates` is true.
    /// This is generated by summing the compressed size of all columns that the filter references.
    required_bytes: usize,
    /// The resolved Parquet read plan (leaf indices + projected schema).
    read_plan: ParquetReadPlan,
    /// Sorted, deduplicated Parquet leaf column indices required to evaluate
    /// `exprs`. Used to merge conjuncts that read the exact same column set.
    leaf_indices: Vec<usize>,
}

/// Returns `true` when `expr` is a simple column/literal predicate that cannot
/// error on valid Arrow input values, so consecutive infallible conjuncts on
/// the same column can be fused directly into a single `BinaryExpr(And)`
/// without staging.
fn is_infallible_expr(expr: &Arc<dyn PhysicalExpr>) -> bool {
    if expr.is::<Column>() || expr.is::<Literal>() {
        return true;
    }
    if let Some(e) = expr.downcast_ref::<IsNullExpr>() {
        return is_infallible_expr(e.arg());
    }
    if let Some(e) = expr.downcast_ref::<IsNotNullExpr>() {
        return is_infallible_expr(e.arg());
    }
    if let Some(e) = expr.downcast_ref::<NotExpr>() {
        return is_infallible_expr(e.arg());
    }
    if let Some(e) = expr.downcast_ref::<InListExpr>() {
        return is_infallible_expr(e.expr()) && e.list().iter().all(is_infallible_expr);
    }
    if let Some(e) = expr.downcast_ref::<LikeExpr>() {
        return is_infallible_expr(e.expr()) && is_infallible_expr(e.pattern());
    }
    if let Some(e) = expr.downcast_ref::<BinaryExpr>() {
        return matches!(
            e.op(),
            Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq
                | Operator::IsDistinctFrom
                | Operator::IsNotDistinctFrom
                | Operator::And
                | Operator::Or
        ) && is_infallible_expr(e.left())
            && is_infallible_expr(e.right());
    }
    false
}

/// Helper to build a `FilterCandidate`.
///
/// This will do several things:
/// 1. Determine the columns required to evaluate the expression
/// 2. Calculate data required to estimate the cost of evaluating the filter
///
/// Note: This does *not* handle any adaptation of the expression to the file schema.
/// The expression must already be adapted before being passed in here, generally using
/// [`PhysicalExprAdapter`](datafusion_physical_expr_adapter::PhysicalExprAdapter).
struct FilterCandidateBuilder {
    expr: Arc<dyn PhysicalExpr>,
    /// The Arrow schema of this parquet file (the result of converting the
    /// parquet schema to Arrow, potentially with type coercions applied).
    file_schema: SchemaRef,
}

impl FilterCandidateBuilder {
    pub fn new(expr: Arc<dyn PhysicalExpr>, file_schema: Arc<Schema>) -> Self {
        Self { expr, file_schema }
    }

    /// Attempt to build a `FilterCandidate` from the expression
    ///
    /// # Return values
    ///
    /// * `Ok(Some(candidate))` if the expression can be used as an ArrowFilter
    /// * `Ok(None)` if the expression cannot be used as an ArrowFilter
    /// * `Err(e)` if an error occurs while building the candidate
    pub fn build_with_infallible(
        self,
        metadata: &ParquetMetaData,
        infallible_check: impl Fn(&Arc<dyn PhysicalExpr>, &Schema) -> bool,
    ) -> Result<Option<FilterCandidate>> {
        Ok(
            build_parquet_read_plan(&self.expr, &self.file_schema, metadata)?.map(
                |(read_plan, leaf_indices, required_bytes)| {
                    let last_is_infallible =
                        infallible_check(&self.expr, &self.file_schema);
                    FilterCandidate {
                        exprs: vec![self.expr],
                        last_is_infallible,
                        required_bytes,
                        read_plan,
                        leaf_indices,
                    }
                },
            ),
        )
    }

    #[cfg(test)]
    pub fn build(self, metadata: &ParquetMetaData) -> Result<Option<FilterCandidate>> {
        self.build_with_infallible(metadata, |e, _| is_infallible_expr(e))
    }
}

/// Checks if a given expression can be pushed down to the parquet decoder.
///
/// Returns `Some(PushdownColumns)` if the expression can be pushed down,
/// where the struct contains the indices into the file schema of all columns
/// required to evaluate the expression.
///
/// Returns `None` if the expression cannot be pushed down (e.g., references
/// unsupported nested types or columns not in the file).
/// Struct casts are accepted only after schema adaptation, not while planning
/// against the table schema: adaptation may insert another cast underneath an
/// explicit cast, leaving an expression the runtime checker cannot handle.
fn pushdown_columns(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
    allow_struct_casts: bool,
) -> Result<Option<PushdownColumns>> {
    let allow_list_columns = supports_list_predicates(expr);
    let mut checker =
        PushdownChecker::new(file_schema, allow_list_columns, allow_struct_casts);
    expr.visit(&mut checker)?;
    Ok((!checker.prevents_pushdown()).then(|| checker.into_sorted_columns()))
}

/// Resolves which Parquet leaf columns and Arrow schema fields are needed
/// to evaluate `expr` against a Parquet file
///
/// Returns `Ok(Some((plan, required_bytes)))` when the expression can be
/// evaluated using only pushdown-compatible columns. `Ok(None)` when it
/// cannot (it references whole struct columns or columns missing from disk).
///
/// The `required_bytes` is the total compressed size of all referenced columns
/// across all row groups, used to estimate filter evaluation cost.
///
/// Note: this is a shared entry point used by both row filter construction and
/// the opener's projection logic
pub(crate) fn build_parquet_read_plan(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
    metadata: &ParquetMetaData,
) -> Result<Option<(ParquetReadPlan, Vec<usize>, usize)>> {
    let schema_descr = metadata.file_metadata().schema_descr();

    let Some(required_columns) = pushdown_columns(expr, file_schema, true)? else {
        return Ok(None);
    };

    // A retained Struct cast names the fields its conversion touches, so the
    // read is clipped to those leaves rather than decoding the whole root.
    // A cast whose target covers every leaf, or that cannot be clipped safely,
    // falls back to a full read of that root inside the helper.
    let (read_plan, mut leaf_indices) = if required_columns.cast_accesses.is_empty() {
        assemble_read_plan(
            &required_columns.required_columns,
            &required_columns.struct_field_accesses,
            file_schema,
            schema_descr,
        )
    } else {
        build_read_plan_with_cast_clipping(
            file_schema,
            schema_descr,
            &required_columns.required_columns,
            &required_columns.struct_field_accesses,
            &required_columns.cast_accesses,
        )
    };
    leaf_indices.sort_unstable();
    leaf_indices.dedup();

    let required_bytes = size_of_columns(&leaf_indices, metadata)?;

    Ok(Some((read_plan, leaf_indices, required_bytes)))
}

/// Checks if a predicate expression can be pushed down to the parquet decoder.
///
/// Returns `true` if all columns referenced by the expression:
/// - Exist in the provided schema
/// - Are primitive types OR list columns with supported predicates
///   (e.g., `array_has`, `array_has_all`, `array_has_any`, IS NULL, IS NOT NULL)
/// - Are struct columns accessed via `get_field` where the leaf type is primitive
/// - Direct references to whole struct columns will prevent pushdown
///
/// # Arguments
/// * `expr` - The filter expression to check
/// * `file_schema` - The Arrow schema of the parquet file (or table schema when
///   the file schema is not yet available during planning)
///
/// # Examples
///
/// Primitive column filters can be pushed down:
/// ```ignore
/// use datafusion_expr::{col, Expr};
/// use datafusion_common::ScalarValue;
/// use arrow::datatypes::{DataType, Field, Schema};
/// use std::sync::Arc;
///
/// let schema = Arc::new(Schema::new(vec![
///     Field::new("age", DataType::Int32, false),
/// ]));
///
/// // Primitive filter: can be pushed down
/// let expr = col("age").gt(Expr::Literal(ScalarValue::Int32(Some(30)), None));
/// let expr = logical2physical(&expr, &schema);
/// assert!(can_expr_be_pushed_down_with_schemas(&expr, &schema));
/// ```
///
/// Struct column filters cannot be pushed down:
/// ```ignore
/// use arrow::datatypes::Fields;
///
/// let schema = Arc::new(Schema::new(vec![
///     Field::new("person", DataType::Struct(
///         Fields::from(vec![Field::new("name", DataType::Utf8, true)])
///     ), true),
/// ]));
///
/// // Struct filter: cannot be pushed down
/// let expr = col("person").is_not_null();
/// let expr = logical2physical(&expr, &schema);
/// assert!(!can_expr_be_pushed_down_with_schemas(&expr, &schema));
/// ```
///
/// List column filters with supported predicates can be pushed down:
/// ```ignore
/// use datafusion_functions_nested::expr_fn::{array_has_all, make_array};
///
/// let schema = Arc::new(Schema::new(vec![
///     Field::new("tags", DataType::List(
///         Arc::new(Field::new("item", DataType::Utf8, true))
///     ), true),
/// ]));
///
/// // Array filter with supported predicate: can be pushed down
/// let expr = array_has_all(col("tags"), make_array(vec![
///     Expr::Literal(ScalarValue::Utf8(Some("rust".to_string())), None)
/// ]));
/// let expr = logical2physical(&expr, &schema);
/// assert!(can_expr_be_pushed_down_with_schemas(&expr, &schema));
/// ```
pub fn can_expr_be_pushed_down_with_schemas(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &Schema,
) -> bool {
    match pushdown_columns(expr, file_schema, false) {
        Ok(Some(_)) => true,
        Ok(None) | Err(_) => false,
    }
}

/// Calculate the total compressed size of all leaf columns required for
/// predicate `Expr`.
///
/// This value represents the total amount of IO required to evaluate the
/// predicate.
fn size_of_columns(columns: &[usize], metadata: &ParquetMetaData) -> Result<usize> {
    let mut total_size = 0;
    let row_groups = metadata.row_groups();
    for idx in columns {
        for rg in row_groups.iter() {
            total_size += rg.column(*idx).compressed_size() as usize;
        }
    }

    Ok(total_size)
}

/// Build a [`RowFilter`] from the given predicate expression if possible.
///
/// # Arguments
/// * `expr` - The filter predicate, already adapted to reference columns in `file_schema`
/// * `file_schema` - The Arrow schema of the parquet file (the result of converting
///   the parquet schema to Arrow, potentially with type coercions applied)
/// * `metadata` - Parquet file metadata used for cost estimation
/// * `reorder_predicates` - If true, reorder predicates to minimize I/O
/// * `file_metrics` - Metrics for tracking filter performance
///
/// # Returns
/// * `Ok(Some(row_filter))` if the expression can be used as a RowFilter
/// * `Ok(None)` if the expression cannot be used as a RowFilter
/// * `Err(e)` if an error occurs while building the filter
///
/// Note: The returned `RowFilter` may not contain all conjuncts from the original
/// expression. Conjuncts that cannot be evaluated as an `ArrowPredicate` are ignored.
///
/// For example, if the expression is `a = 1 AND b = 2 AND c = 3` and `b = 2`
/// cannot be evaluated for some reason, the returned `RowFilter` will contain
/// only `a = 1` and `c = 3`.
pub fn build_row_filter(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &SchemaRef,
    metadata: &ParquetMetaData,
    reorder_predicates: bool,
    file_metrics: &ParquetFileMetrics,
) -> Result<Option<RowFilter>> {
    // Implemented on top of the prebuild split so there is a single place
    // that splits conjuncts, orders candidates, and wires metrics — callers
    // that build once per file go through the same code as the per-row-group
    // rebuild path in `RowFilterContext`.
    let Some(prebuilt) = prebuild_row_filter_candidates(expr, file_schema, metadata)?
    else {
        return Ok(None);
    };
    Ok(Some(row_filter_from_prebuilt(
        &prebuilt,
        reorder_predicates,
        file_metrics,
    )))
}

/// A precomputed [`FilterCandidate`] with its expression column-reassigned to
/// the projected schema, ready to be wrapped into a [`DatafusionArrowPredicate`]
/// on demand.
///
/// Extracting this from [`build_row_filter`] lets callers pay the tree-walk +
/// column-resolution + `reassign_expr_columns` cost **once per file** instead
/// of once per row group, which is the hot path for
/// [`RowFilterContext::build_row_filter`](crate::push_decoder::RowFilterContext) rebuilds
/// on `fully_matched → not-fully-matched` boundaries.
#[derive(Clone, Debug)]
pub(crate) struct PrebuiltRowFilterCandidate {
    /// Ordered predicate expressions with all `Column` indices rewritten to
    /// point into `projected_schema`.
    physical_exprs: Vec<Arc<dyn PhysicalExpr>>,
    /// Projected file schema matching `physical_exprs` column indices.
    projected_schema: SchemaRef,
    /// Projection mask over the parquet leaf columns needed to evaluate this
    /// predicate.
    projection_mask: ProjectionMask,
    /// Precomputed sum-of-compressed-bytes for the referenced columns across
    /// all row groups in the file. Used to sort predicates when
    /// `reorder_predicates` is enabled. Stable across row groups within a
    /// file, so we cache it once.
    required_bytes: usize,
    /// True (on the grouped morsel path) when any stage in `physical_exprs`
    /// may fail on unfiltered rows (e.g. `CAST`, division, UDF, or dynamic
    /// expression key). Used so `reorder_predicates` never moves a fallible
    /// candidate ahead of preceding infallible guards.
    has_fallible: bool,
}

impl PrebuiltRowFilterCandidate {
    pub(crate) fn reads_leaf(&self, leaf_idx: usize) -> bool {
        self.projection_mask.leaf_included(leaf_idx)
    }

    pub(crate) fn physical_exprs(&self) -> &[Arc<dyn PhysicalExpr>] {
        &self.physical_exprs
    }

    pub(crate) fn projected_schema(&self) -> &SchemaRef {
        &self.projected_schema
    }

    pub(crate) fn required_bytes(&self) -> usize {
        self.required_bytes
    }

    pub(crate) fn has_fallible(&self) -> bool {
        self.has_fallible
    }
}

/// Precompute the list of [`PrebuiltRowFilterCandidate`]s for a predicate.
///
/// This is the expensive part of [`build_row_filter`]: split into conjuncts,
/// resolve columns for each conjunct against the file schema, reassign
/// `Column` indices, and compute the sort-order metadata. Doing it once per
/// file (and reusing across row groups) avoids repeated `TreeNode::transform`
/// walks and `Arc<PhysicalExpr>` allocations that showed up as top hot spots
/// in TPCH profiles.
///
/// Returns `Ok(None)` when the predicate has no push-downable conjuncts, in
/// which case callers should skip installing a `RowFilter` entirely.
pub(crate) fn prebuild_row_filter_candidates(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &SchemaRef,
    metadata: &ParquetMetaData,
) -> Result<Option<Vec<PrebuiltRowFilterCandidate>>> {
    prebuild_row_filter_candidates_with_grouping(
        expr,
        file_schema,
        metadata,
        false,
        None,
        None,
        None,
    )
}

fn contains_float_type(dt: &DataType) -> bool {
    match dt {
        DataType::Float16 | DataType::Float32 | DataType::Float64 => true,
        DataType::List(f)
        | DataType::LargeList(f)
        | DataType::ListView(f)
        | DataType::LargeListView(f)
        | DataType::FixedSizeList(f, _)
        | DataType::Map(f, _) => contains_float_type(f.data_type()),
        DataType::Struct(fields) => {
            fields.iter().any(|f| contains_float_type(f.data_type()))
        }
        DataType::Dictionary(_, v) => contains_float_type(v),
        _ => false,
    }
}

/// Returns `true` when Parquet row-group statistics prove `expr` evaluates to
/// `TRUE` for every row in every surviving row group of the file (accounting
/// for NULLs via [`build_inverted_predicate`]).
fn conjunct_is_always_true(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &SchemaRef,
    pruning_stats: &RowGroupPruningStatistics<'_>,
) -> bool {
    // A conjunct containing a not-yet-complete dynamic filter (e.g. a live TopN
    // threshold starting as `lit(true)`) can tighten mid-file and must never be
    // elided from the file's RowFilter based on its file-open snapshot.
    if matches!(
        DynamicFilterTracking::classify(expr),
        DynamicFilterTracking::Watching(_)
    ) {
        return false;
    }
    // Parquet min/max statistics omit IEEE-754 NaN values, so a row group
    // whose stats satisfy e.g. `f <= 10.0` may still contain NaN rows that
    // fail the predicate. Never elide conjuncts referencing floating-point
    // columns based on min/max statistics.
    if collect_columns(expr).iter().any(|c| {
        file_schema
            .fields()
            .get(c.index())
            .is_none_or(|f| contains_float_type(f.data_type()))
    }) {
        return false;
    }
    let Ok(pp) = PruningPredicateBuilder::new()
        .with_file_schema(Arc::clone(file_schema))
        .try_build(Arc::clone(expr))
    else {
        return false;
    };
    let Some(inverted) = build_inverted_predicate(&pp, file_schema.as_ref()) else {
        return false;
    };
    let Ok(could_fail) = inverted.prune(pruning_stats) else {
        return false;
    };
    !could_fail.is_empty() && could_fail.iter().all(|&c| !c)
}

/// Like [`prebuild_row_filter_candidates`], optionally eliminating conjuncts
/// already proven always-true by surviving row-group statistics and merging
/// remaining pushable conjuncts that read the exact same Parquet leaf set and
/// projected schema into a single `ArrowPredicate` so each predicate column is
/// decoded once.
pub(crate) fn prebuild_row_filter_candidates_with_grouping(
    expr: &Arc<dyn PhysicalExpr>,
    file_schema: &SchemaRef,
    metadata: &ParquetMetaData,
    group_same_column: bool,
    surviving_row_groups: Option<&[usize]>,
    conjunct_analyzer: Option<&crate::opener::ConjunctAnalyzer>,
    skip_redundant_conjunct: Option<&crate::opener::RowFilterSkipPredicate>,
) -> Result<Option<Vec<PrebuiltRowFilterCandidate>>> {
    let expr_is_infallible = |e: &Arc<dyn PhysicalExpr>, schema: &Schema| {
        is_infallible_expr(e) || conjunct_analyzer.is_some_and(|a| a(e, schema).0)
    };
    // Split into conjuncts:
    // `a = 1 AND b = 2 AND c = 3` -> [`a = 1`, `b = 2`, `c = 3`]
    let predicates = split_conjunction(expr);
    let pruning_stats = group_same_column
        .then_some(surviving_row_groups)
        .flatten()
        .filter(|rgs| !rgs.is_empty())
        .map(|rgs| {
            let file_meta = metadata.file_metadata();
            let row_group_metadatas =
                rgs.iter().map(|&idx| metadata.row_group(idx)).collect();
            RowGroupPruningStatistics {
                parquet_schema: file_meta.schema_descr(),
                column_orders: file_meta.column_orders().map(Vec::as_slice),
                row_group_metadatas,
                arrow_schema: file_schema.as_ref(),
            }
        });
    let mut candidates: Vec<FilterCandidate> = predicates
        .into_iter()
        .filter(|pred| {
            pruning_stats
                .as_ref()
                .is_none_or(|stats| !conjunct_is_always_true(pred, file_schema, stats))
        })
        .map(|expr| {
            FilterCandidateBuilder::new(Arc::clone(expr), Arc::clone(file_schema))
                .build_with_infallible(metadata, expr_is_infallible)
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .flatten()
        .collect();

    if candidates.is_empty() {
        return Ok(None);
    }

    // Drop redundant dynamic range conjuncts only when a non-skipped conjunct
    // (such as an accompanying single-column Bloom filter) actually survived
    // on the exact same leaf column set and projected schema.
    if group_same_column && let Some(should_skip) = skip_redundant_conjunct {
        let skipped_flags: Vec<bool> = candidates
            .iter()
            .map(|c| c.exprs.len() == 1 && should_skip(&c.exprs[0]))
            .collect();
        if skipped_flags.iter().any(|&s| s) {
            let keep_mask: Vec<bool> = candidates
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    if !skipped_flags[i] || c.leaf_indices.is_empty() {
                        return true;
                    }
                    let has_companion =
                        candidates.iter().enumerate().any(|(j, other)| {
                            j != i
                                && !skipped_flags[j]
                                && other.leaf_indices == c.leaf_indices
                                && other.read_plan.projected_schema
                                    == c.read_plan.projected_schema
                        });
                    !has_companion
                })
                .collect();
            let mut idx = 0;
            candidates.retain(|_| {
                let keep = keep_mask[idx];
                idx += 1;
                keep
            });
        }
    }

    let candidates = if group_same_column && candidates.len() > 1 {
        let mut grouped: Vec<FilterCandidate> = Vec::with_capacity(candidates.len());
        let mut last_fallible_idx: Option<usize> = None;
        for mut cand in candidates {
            let cand_infallible = cand.last_is_infallible;
            let same_leaves = |g: &FilterCandidate, c: &FilterCandidate| {
                !c.leaf_indices.is_empty()
                    && g.leaf_indices == c.leaf_indices
                    && g.read_plan.projected_schema == c.read_plan.projected_schema
            };
            // Never cross a fallible barrier in either direction:
            // - A potentially-fallible conjunct only merges into the immediately
            //   preceding group (never jumps ahead of an intervening guard).
            // - A later infallible conjunct only searches groups *after* the
            //   most recent fallible candidate so Mode A (RowFilter) and Mode B
            //   (BulkDecode) evaluate the exact same conjuncts before every
            //   fallible expression.
            let target = if cand_infallible {
                let start = last_fallible_idx.map_or(0, |i| i + 1);
                grouped[start..].iter_mut().find(|g| same_leaves(g, &cand))
            } else {
                grouped.last_mut().filter(|g| same_leaves(g, &cand))
            };
            if let Some(existing) = target {
                let next_expr = cand.exprs.pop().expect("non-empty candidate exprs");
                if existing.last_is_infallible && cand_infallible {
                    let tail =
                        existing.exprs.last_mut().expect("non-empty grouped exprs");
                    *tail = conjunction([Arc::clone(tail), next_expr]);
                } else {
                    existing.exprs.push(next_expr);
                    existing.last_is_infallible = cand_infallible;
                }
            } else {
                grouped.push(cand);
            }
            if !cand_infallible {
                last_fallible_idx = Some(grouped.len() - 1);
            }
        }
        grouped
    } else {
        candidates
    };

    let prebuilt: Vec<PrebuiltRowFilterCandidate> = candidates
        .into_iter()
        .map(|candidate| {
            let has_fallible = group_same_column
                && !candidate
                    .exprs
                    .iter()
                    .all(|e| expr_is_infallible(e, file_schema.as_ref()));
            let physical_exprs = candidate
                .exprs
                .into_iter()
                .map(|expr| {
                    reassign_expr_columns(expr, &candidate.read_plan.projected_schema)
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(PrebuiltRowFilterCandidate {
                physical_exprs,
                projected_schema: candidate.read_plan.projected_schema,
                projection_mask: candidate.read_plan.projection_mask.clone(),
                required_bytes: candidate.required_bytes,
                has_fallible,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(Some(prebuilt))
}

/// Wrap a list of prebuilt candidates into a fresh [`RowFilter`], assigning
/// per-predicate metric counters and (optionally) reordering by
/// `required_bytes`. This is the cheap per-row-group rebuild path — no tree
/// walks, no column resolution, only counter allocation.
pub(crate) fn row_filter_from_prebuilt(
    prebuilt: &[PrebuiltRowFilterCandidate],
    reorder_predicates: bool,
    file_metrics: &ParquetFileMetrics,
) -> RowFilter {
    // Clone (cheap: Arc bumps + ProjectionMask clone) into a working list we
    // can sort without disturbing the shared cache.
    let mut ordered: Vec<&PrebuiltRowFilterCandidate> = prebuilt.iter().collect();
    if reorder_predicates {
        if ordered.iter().any(|c| c.has_fallible) {
            // Keep infallible guards ahead of potentially-fallible candidates
            // and preserve the original order among fallible candidates.
            ordered.sort_by_key(|c| {
                (
                    c.has_fallible,
                    if c.has_fallible { 0 } else { c.required_bytes },
                )
            });
        } else {
            ordered.sort_unstable_by_key(|c| c.required_bytes);
        }
    }

    row_filter_from_ordered(ordered, file_metrics)
}

/// Wrap prebuilt candidates into a fresh [`RowFilter`] in an explicit caller-provided
/// `permutation` order (used by the native buffered morsel adaptive filter path).
pub(crate) fn row_filter_from_prebuilt_with_order(
    prebuilt: &[PrebuiltRowFilterCandidate],
    permutation: &[usize],
    file_metrics: &ParquetFileMetrics,
) -> RowFilter {
    let ordered: Vec<&PrebuiltRowFilterCandidate> =
        permutation.iter().map(|&idx| &prebuilt[idx]).collect();
    row_filter_from_ordered(ordered, file_metrics)
}

fn row_filter_from_ordered(
    ordered: Vec<&PrebuiltRowFilterCandidate>,
    file_metrics: &ParquetFileMetrics,
) -> RowFilter {
    let rows_pruned = &file_metrics.pushdown_rows_pruned;
    let rows_matched = &file_metrics.pushdown_rows_matched;
    let time = &file_metrics.row_pushdown_eval_time;
    let total = ordered.len();
    let filters: Vec<Box<dyn ArrowPredicate>> = ordered
        .into_iter()
        .enumerate()
        .map(|(idx, candidate)| {
            let is_last = idx == total - 1;
            let predicate_rows_pruned = rows_pruned.clone();
            let predicate_rows_matched = if is_last {
                rows_matched.clone()
            } else {
                metrics::Count::new()
            };
            Box::new(DatafusionArrowPredicate {
                physical_exprs: candidate.physical_exprs.clone(),
                projection_mask: candidate.projection_mask.clone(),
                rows_pruned: predicate_rows_pruned,
                rows_matched: predicate_rows_matched,
                time: time.clone(),
            }) as Box<dyn ArrowPredicate>
        })
        .collect();
    RowFilter::new(filters)
}

#[cfg(test)]
mod test {
    use super::*;
    use arrow::datatypes::{DataType, Fields};
    use datafusion_common::{DataFusionError, ScalarValue};

    use arrow::array::{
        Int32Array, ListBuilder, StringArray, StringBuilder, StructArray,
    };
    use arrow::datatypes::{Field, TimeUnit::Nanosecond};
    use datafusion_expr::{Cast, Expr, col, lit};
    use datafusion_functions::core::get_field;
    use datafusion_functions_nested::array_has::{
        array_has_all_udf, array_has_any_udf, array_has_udf,
    };
    use datafusion_functions_nested::expr_fn::{
        array_has, array_has_all, array_has_any, make_array,
    };
    use datafusion_physical_expr::expressions::Column;
    use datafusion_physical_expr::planner::logical2physical;
    use datafusion_physical_expr_adapter::{
        DefaultPhysicalExprAdapterFactory, PhysicalExprAdapterFactory,
    };
    use datafusion_physical_plan::metrics::{Count, ExecutionPlanMetricsSet, Time};

    use parquet::arrow::ArrowWriter;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use parquet::arrow::parquet_to_arrow_schema;
    use parquet::file::reader::{FileReader, SerializedFileReader};
    use tempfile::NamedTempFile;

    // List predicates used by the decoder should be accepted for pushdown
    #[test]
    fn test_filter_candidate_builder_supports_list_types() {
        let testdata = datafusion_common::test_util::parquet_test_data();
        let file = std::fs::File::open(format!("{testdata}/list_columns.parquet"))
            .expect("opening file");

        let reader = SerializedFileReader::new(file).expect("creating reader");

        let metadata = reader.metadata();

        let table_schema =
            parquet_to_arrow_schema(metadata.file_metadata().schema_descr(), None)
                .expect("parsing schema");

        let expr = col("int64_list").is_not_null();
        let expr = logical2physical(&expr, &table_schema);

        let table_schema = Arc::new(table_schema.clone());

        let list_index = table_schema
            .index_of("int64_list")
            .expect("list column should exist");

        let candidate = FilterCandidateBuilder::new(expr, table_schema)
            .build(metadata)
            .expect("building candidate")
            .expect("list pushdown should be supported");

        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [list_index]);
        assert_eq!(candidate.read_plan.projection_mask, expected_mask);
    }

    #[test]
    fn test_filter_type_coercion() {
        let testdata = datafusion_common::test_util::parquet_test_data();
        let file = std::fs::File::open(format!("{testdata}/alltypes_plain.parquet"))
            .expect("opening file");

        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file).expect("creating reader");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        // This is the schema we would like to coerce to,
        // which is different from the physical schema of the file.
        let table_schema = Schema::new(vec![Field::new(
            "timestamp_col",
            DataType::Timestamp(Nanosecond, Some(Arc::from("UTC"))),
            false,
        )]);

        // Test all should fail
        let expr = col("timestamp_col").lt(Expr::Literal(
            ScalarValue::TimestampNanosecond(Some(1), Some(Arc::from("UTC"))),
            None,
        ));
        let expr = logical2physical(&expr, &table_schema);
        let expr = DefaultPhysicalExprAdapterFactory {}
            .create(Arc::new(table_schema.clone()), Arc::clone(&file_schema))
            .expect("creating expr adapter")
            .rewrite(expr)
            .expect("rewriting expression");
        let candidate = FilterCandidateBuilder::new(expr, file_schema.clone())
            .build(&metadata)
            .expect("building candidate")
            .expect("candidate expected");

        let mut row_filter = DatafusionArrowPredicate::try_new(
            candidate,
            Count::new(),
            Count::new(),
            Time::new(),
        )
        .expect("creating filter predicate");

        let mut parquet_reader = parquet_reader_builder
            .with_projection(row_filter.projection().clone())
            .build()
            .expect("building reader");

        // Parquet file is small, we only need 1 record batch
        let first_rb = parquet_reader
            .next()
            .expect("expected record batch")
            .expect("expected error free record batch");

        let filtered = row_filter.evaluate(first_rb.clone());
        assert!(matches!(filtered, Ok(a) if a == BooleanArray::from(vec![false; 8])));

        // Test all should pass
        let expr = col("timestamp_col").gt(Expr::Literal(
            ScalarValue::TimestampNanosecond(Some(0), Some(Arc::from("UTC"))),
            None,
        ));
        let expr = logical2physical(&expr, &table_schema);
        // Rewrite the expression to add CastExpr for type coercion
        let expr = DefaultPhysicalExprAdapterFactory {}
            .create(Arc::new(table_schema), Arc::clone(&file_schema))
            .expect("creating expr adapter")
            .rewrite(expr)
            .expect("rewriting expression");
        let candidate = FilterCandidateBuilder::new(expr, file_schema)
            .build(&metadata)
            .expect("building candidate")
            .expect("candidate expected");

        let mut row_filter = DatafusionArrowPredicate::try_new(
            candidate,
            Count::new(),
            Count::new(),
            Time::new(),
        )
        .expect("creating filter predicate");

        let filtered = row_filter.evaluate(first_rb);
        assert!(matches!(filtered, Ok(a) if a == BooleanArray::from(vec![true; 8])));
    }

    /// A predicate that fails while it is being evaluated must report the
    /// original error, not an opaque string, so that callers can still tell a
    /// user error apart from an internal one.
    #[test]
    fn evaluate_reports_the_original_error() {
        let schema = Arc::new(Schema::new(vec![Field::new("s", DataType::Utf8, false)]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StringArray::from(vec!["not_an_int"]))],
        )
        .expect("record batch");

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().expect("reopen file"))
                .expect("reader builder");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        // Casting the column in the file to `Int32` fails on this data
        let expr = Expr::Cast(Cast::new(Box::new(col("s")), DataType::Int32)).eq(lit(1));
        let expr = logical2physical(&expr, &file_schema);
        let candidate = FilterCandidateBuilder::new(expr, Arc::clone(&file_schema))
            .build(&metadata)
            .expect("building candidate")
            .expect("candidate expected");

        let mut predicate = DatafusionArrowPredicate::try_new(
            candidate,
            Count::new(),
            Count::new(),
            Time::new(),
        )
        .expect("creating filter predicate");

        let mut parquet_reader = parquet_reader_builder
            .with_projection(predicate.projection().clone())
            .build()
            .expect("building reader");
        let first_rb = parquet_reader
            .next()
            .expect("expected record batch")
            .expect("expected error free record batch");

        let err = predicate
            .evaluate(first_rb)
            .expect_err("evaluating the predicate should fail");

        // The cast failure is still reachable, rather than being flattened into
        // an untyped `ArrowError::ComputeError`
        let err = DataFusionError::from(err);
        let root = err.find_root();
        assert!(
            matches!(
                root,
                DataFusionError::ArrowError(inner, _)
                    if matches!(inner.as_ref(), ArrowError::CastError(_))
            ),
            "expected the original cast error, got {root:?}"
        );

        // and the message still says where the failure happened
        let message = err.to_string();
        assert!(
            message.contains("Error evaluating filter predicate"),
            "{message}"
        );
        assert!(message.contains("Cannot cast string"), "{message}");
    }

    #[test]
    fn struct_data_structures_prevent_pushdown() {
        let table_schema = Arc::new(Schema::new(vec![Field::new(
            "struct_col",
            DataType::Struct(
                vec![Arc::new(Field::new("a", DataType::Int32, true))].into(),
            ),
            true,
        )]));

        let expr = col("struct_col").is_not_null();
        let expr = logical2physical(&expr, &table_schema);

        assert!(!can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    #[test]
    fn mixed_primitive_and_struct_prevents_pushdown() {
        // Even when a predicate contains both primitive and unsupported nested columns,
        // the entire predicate should not be pushed down because the struct column
        // cannot be evaluated during Parquet decoding.
        let table_schema = Arc::new(Schema::new(vec![
            Field::new(
                "struct_col",
                DataType::Struct(
                    vec![Arc::new(Field::new("a", DataType::Int32, true))].into(),
                ),
                true,
            ),
            Field::new("int_col", DataType::Int32, false),
        ]));

        // Expression: (struct_col IS NOT NULL) AND (int_col = 5)
        // Even though int_col is primitive, the presence of struct_col in the
        // conjunction should prevent pushdown of the entire expression.
        let expr = col("struct_col")
            .is_not_null()
            .and(col("int_col").eq(Expr::Literal(ScalarValue::Int32(Some(5)), None)));
        let expr = logical2physical(&expr, &table_schema);

        // The entire expression should not be pushed down
        assert!(!can_expr_be_pushed_down_with_schemas(&expr, &table_schema));

        // However, just the int_col predicate alone should be pushable
        let expr_int_only =
            col("int_col").eq(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let expr_int_only = logical2physical(&expr_int_only, &table_schema);
        assert!(can_expr_be_pushed_down_with_schemas(
            &expr_int_only,
            &table_schema
        ));
    }

    #[test]
    fn nested_lists_allow_pushdown_checks() {
        let table_schema = Arc::new(get_lists_table_schema());

        let expr = col("utf8_list").is_not_null();
        let expr = logical2physical(&expr, &table_schema);
        check_expression_can_evaluate_against_schema(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    #[test]
    fn array_has_all_pushdown_filters_rows() {
        // Test array_has_all: checks if array contains all of ["c"]
        // Rows with "c": row 1 and row 2
        let expr = array_has_all(
            col("letters"),
            make_array(vec![Expr::Literal(
                ScalarValue::Utf8(Some("c".to_string())),
                None,
            )]),
        );
        test_array_predicate_pushdown("array_has_all", expr, 1, 2, true);
    }

    /// Helper function to test array predicate pushdown functionality.
    ///
    /// Creates a Parquet file with a list column, applies the given predicate,
    /// and verifies that rows are correctly filtered during decoding.
    fn test_array_predicate_pushdown(
        func_name: &str,
        predicate_expr: Expr,
        expected_pruned: usize,
        expected_matched: usize,
        expect_list_support: bool,
    ) {
        let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
        let schema = Arc::new(Schema::new(vec![Field::new(
            "letters",
            DataType::List(item_field),
            true,
        )]));

        let mut builder = ListBuilder::new(StringBuilder::new());
        // Row 0: ["a", "b"]
        builder.values().append_value("a");
        builder.values().append_value("b");
        builder.append(true);

        // Row 1: ["c"]
        builder.values().append_value("c");
        builder.append(true);

        // Row 2: ["c", "d"]
        builder.values().append_value("c");
        builder.values().append_value("d");
        builder.append(true);

        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(builder.finish())])
                .expect("record batch");

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), schema, None).expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(reader_file)
                .expect("reader builder");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        let expr = logical2physical(&predicate_expr, &file_schema);
        if expect_list_support {
            assert!(supports_list_predicates(&expr));
        }

        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics =
            ParquetFileMetrics::new(0, &format!("{func_name}.parquet"), &metrics);

        let row_filter =
            build_row_filter(&expr, &file_schema, &metadata, false, &file_metrics)
                .expect("building row filter")
                .expect("row filter should exist");

        let reader = parquet_reader_builder
            .with_row_filter(row_filter)
            .build()
            .expect("build reader");

        let mut total_rows = 0;
        for batch in reader {
            let batch = batch.expect("record batch");
            total_rows += batch.num_rows();
        }

        assert_eq!(
            file_metrics.pushdown_rows_pruned.value(),
            expected_pruned,
            "{func_name}: expected {expected_pruned} pruned rows"
        );
        assert_eq!(
            file_metrics.pushdown_rows_matched.value(),
            expected_matched,
            "{func_name}: expected {expected_matched} matched rows"
        );
        assert_eq!(
            total_rows, expected_matched,
            "{func_name}: expected {expected_matched} total rows"
        );
    }

    #[test]
    fn array_has_pushdown_filters_rows() {
        // Test array_has: checks if "c" is in the array
        // Rows with "c": row 1 and row 2
        let expr = array_has(
            col("letters"),
            Expr::Literal(ScalarValue::Utf8(Some("c".to_string())), None),
        );
        test_array_predicate_pushdown("array_has", expr, 1, 2, true);
    }

    #[test]
    fn array_has_any_pushdown_filters_rows() {
        // Test array_has_any: checks if array contains any of ["a", "d"]
        // Row 0 has "a", row 2 has "d" - both should match
        let expr = array_has_any(
            col("letters"),
            make_array(vec![
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("d".to_string())), None),
            ]),
        );
        test_array_predicate_pushdown("array_has_any", expr, 1, 2, true);
    }

    #[test]
    fn array_has_udf_pushdown_filters_rows() {
        let expr = array_has_udf().call(vec![
            col("letters"),
            Expr::Literal(ScalarValue::Utf8(Some("c".to_string())), None),
        ]);

        test_array_predicate_pushdown("array_has_udf", expr, 1, 2, true);
    }

    #[test]
    fn array_has_all_udf_pushdown_filters_rows() {
        let expr = array_has_all_udf().call(vec![
            col("letters"),
            make_array(vec![Expr::Literal(
                ScalarValue::Utf8(Some("c".to_string())),
                None,
            )]),
        ]);

        test_array_predicate_pushdown("array_has_all_udf", expr, 1, 2, true);
    }

    #[test]
    fn array_has_any_udf_pushdown_filters_rows() {
        let expr = array_has_any_udf().call(vec![
            col("letters"),
            make_array(vec![
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("d".to_string())), None),
            ]),
        ]);

        test_array_predicate_pushdown("array_has_any_udf", expr, 1, 2, true);
    }

    #[test]
    fn projected_columns_prevent_pushdown() {
        let table_schema = get_basic_table_schema();

        let expr =
            Arc::new(Column::new("nonexistent_column", 0)) as Arc<dyn PhysicalExpr>;

        assert!(!can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    #[test]
    fn basic_expr_doesnt_prevent_pushdown() {
        let table_schema = get_basic_table_schema();

        let expr = col("string_col").is_null();
        let expr = logical2physical(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    #[test]
    fn complex_expr_doesnt_prevent_pushdown() {
        let table_schema = get_basic_table_schema();

        let expr = col("string_col")
            .is_not_null()
            .or(col("bigint_col").gt(Expr::Literal(ScalarValue::Int64(Some(5)), None)));
        let expr = logical2physical(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    fn get_basic_table_schema() -> Schema {
        let testdata = datafusion_common::test_util::parquet_test_data();
        let file = std::fs::File::open(format!("{testdata}/alltypes_plain.parquet"))
            .expect("opening file");

        let reader = SerializedFileReader::new(file).expect("creating reader");

        let metadata = reader.metadata();

        parquet_to_arrow_schema(metadata.file_metadata().schema_descr(), None)
            .expect("parsing schema")
    }

    fn get_lists_table_schema() -> Schema {
        let testdata = datafusion_common::test_util::parquet_test_data();
        let file = std::fs::File::open(format!("{testdata}/list_columns.parquet"))
            .expect("opening file");

        let reader = SerializedFileReader::new(file).expect("creating reader");

        let metadata = reader.metadata();

        parquet_to_arrow_schema(metadata.file_metadata().schema_descr(), None)
            .expect("parsing schema")
    }

    /// Regression test: when a schema has Struct columns, Arrow field indices diverge
    /// from Parquet leaf indices (Struct children become separate leaves). The
    /// `PrimitiveOnly` fast-path in `leaf_indices_for_roots` assumes they are equal,
    /// so a filter on a primitive column *after* a Struct gets the wrong leaf index.
    ///
    /// Schema:
    ///   Arrow indices:   col_a=0  struct_col=1  col_b=2
    ///   Parquet leaves:  col_a=0  struct_col.x=1  struct_col.y=2  col_b=3
    ///
    /// A filter on col_b should project Parquet leaf 3, but the bug causes it to
    /// project leaf 2 (struct_col.y).
    #[test]
    fn test_filter_pushdown_leaf_index_with_struct_in_schema() {
        use arrow::array::{Int32Array, StringArray, StructArray};

        let schema = Arc::new(Schema::new(vec![
            Field::new("col_a", DataType::Int32, false),
            Field::new(
                "struct_col",
                DataType::Struct(
                    vec![
                        Arc::new(Field::new("x", DataType::Int32, true)),
                        Arc::new(Field::new("y", DataType::Int32, true)),
                    ]
                    .into(),
                ),
                true,
            ),
            Field::new("col_b", DataType::Utf8, false),
        ]));

        let col_a = Arc::new(Int32Array::from(vec![1, 2, 3]));
        let struct_col = Arc::new(StructArray::from(vec![
            (
                Arc::new(Field::new("x", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![10, 20, 30])) as _,
            ),
            (
                Arc::new(Field::new("y", DataType::Int32, true)),
                Arc::new(Int32Array::from(vec![100, 200, 300])) as _,
            ),
        ]));
        let col_b = Arc::new(StringArray::from(vec!["aaa", "target", "zzz"]));

        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![col_a, struct_col, col_b])
                .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // sanity check: 4 Parquet leaves, 3 Arrow fields
        assert_eq!(metadata.file_metadata().schema_descr().num_columns(), 4);
        assert_eq!(file_schema.fields().len(), 3);

        // build a filter candidate for `col_b = 'target'` through the public API
        let expr = col("col_b").eq(Expr::Literal(
            ScalarValue::Utf8(Some("target".to_string())),
            None,
        ));
        let expr = logical2physical(&expr, &file_schema);

        let candidate = FilterCandidateBuilder::new(expr, file_schema)
            .build(&metadata)
            .expect("building candidate")
            .expect("filter on primitive col_b should be pushable");

        // col_b is Parquet leaf 3 (shifted by struct_col's two children).
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [3]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should select only leaf 3 for col_b"
        );
    }

    /// get_field(struct_col, 'a') on a struct with a primitive leaf should allow pushdown.
    #[test]
    fn get_field_on_struct_allows_pushdown() {
        let table_schema = Arc::new(Schema::new(vec![Field::new(
            "struct_col",
            DataType::Struct(
                vec![Arc::new(Field::new("a", DataType::Int32, true))].into(),
            ),
            true,
        )]));

        // get_field(struct_col, 'a') > 5
        let get_field_expr = get_field().call(vec![
            col("struct_col"),
            Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
        ]);
        let expr = get_field_expr.gt(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let expr = logical2physical(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    /// get_field on a struct field that resolves to a nested type should still block pushdown.
    #[test]
    fn get_field_on_nested_leaf_prevents_pushdown() {
        let inner_struct = DataType::Struct(
            vec![Arc::new(Field::new("x", DataType::Int32, true))].into(),
        );
        let table_schema = Arc::new(Schema::new(vec![Field::new(
            "struct_col",
            DataType::Struct(
                vec![Arc::new(Field::new("nested", inner_struct, true))].into(),
            ),
            true,
        )]));

        // get_field(struct_col, 'nested') IS NOT NULL — the leaf is still a struct
        let get_field_expr = get_field().call(vec![
            col("struct_col"),
            Expr::Literal(ScalarValue::Utf8(Some("nested".to_string())), None),
        ]);
        let expr = get_field_expr.is_not_null();
        let expr = logical2physical(&expr, &table_schema);

        assert!(!can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    /// get_field returning a list inside a struct should allow pushdown when
    /// wrapped in a supported list predicate like `array_has_any`.
    /// e.g. `array_has_any(get_field(s, 'items'), make_array('x'))`
    #[test]
    fn get_field_list_leaf_with_array_predicate_allows_pushdown() {
        let item_field = Arc::new(Field::new("item", DataType::Utf8, true));
        let table_schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(
                vec![
                    Arc::new(Field::new("id", DataType::Int32, true)),
                    Arc::new(Field::new("items", DataType::List(item_field), true)),
                ]
                .into(),
            ),
            true,
        )]));

        // array_has_any(get_field(s, 'items'), make_array('x'))
        let get_field_expr = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("items".to_string())), None),
        ]);
        let expr = array_has_any(
            get_field_expr,
            make_array(vec![Expr::Literal(
                ScalarValue::Utf8(Some("x".to_string())),
                None,
            )]),
        );
        let expr = logical2physical(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    /// get_field on a struct produces correct Parquet leaf indices.
    #[test]
    fn get_field_filter_candidate_has_correct_leaf_indices() {
        use arrow::array::{Int32Array, StringArray, StructArray};

        // Schema: id (Int32), s (Struct{value: Int32, label: Utf8, unused: Utf8})
        // Parquet leaves: id=0, s.value=1, s.label=2, s.unused=3
        let struct_fields: Fields = vec![
            Arc::new(Field::new("value", DataType::Int32, false)),
            Arc::new(Field::new("label", DataType::Utf8, false)),
            Arc::new(Field::new("unused", DataType::Utf8, false)),
        ]
        .into();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(struct_fields.clone()), false),
        ]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StructArray::new(
                    struct_fields,
                    vec![
                        Arc::new(Int32Array::from(vec![10, 20, 30])) as _,
                        Arc::new(StringArray::from(vec!["a", "b", "c"])) as _,
                        Arc::new(StringArray::from(vec![
                            "unused-a", "unused-b", "unused-c",
                        ])) as _,
                    ],
                    None,
                )),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // get_field(s, 'value') > 5
        let get_field_expr = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("value".to_string())), None),
        ]);
        let expr = get_field_expr.gt(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let expr = logical2physical(&expr, &file_schema);

        let candidate =
            FilterCandidateBuilder::new(Arc::clone(&expr), Arc::clone(&file_schema))
                .build(&metadata)
                .expect("building candidate")
                .expect("get_field filter on struct should be pushable");

        // The filter accesses only s.value, so only Parquet leaf 1 is needed.
        // Neither sibling is read, reducing unnecessary I/O.
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [1]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should select only the accessed struct field leaf"
        );

        // Schema adaptation retains Struct ancestors for some decimal conversions
        // so an all-null parent can skip child conversion. Runtime filters must
        // preserve every conversion named by the retained cast target.
        // This target includes `label`, so its conversion must still run even
        // though get_field selects only `value`. Planning keeps a residual filter
        // for explicit Struct casts.
        let cast_type = DataType::Struct(
            vec![
                Field::new("value", DataType::Int32, false),
                Field::new("label", DataType::Int32, true),
            ]
            .into(),
        );
        let cast_field = get_field().call(vec![
            datafusion_expr::cast(col("s"), cast_type),
            lit("value"),
        ]);
        let projection = logical2physical(&cast_field, &file_schema);
        let cast_predicate = logical2physical(&cast_field.gt(lit(5)), &file_schema);
        assert!(!can_expr_be_pushed_down_with_schemas(
            &cast_predicate,
            &file_schema
        ));
        let candidate =
            FilterCandidateBuilder::new(cast_predicate, Arc::clone(&file_schema))
                .build(&metadata)
                .expect("building cast candidate")
                .expect("an adapted struct cast must remain evaluable");
        // Clip the unused sibling, but preserve the failing `label` conversion.
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [1, 2]);
        assert_eq!(candidate.read_plan.projection_mask, expected_mask);
        let DataType::Struct(physical_fields) = file_schema.field(1).data_type() else {
            unreachable!("s is a struct")
        };
        let clipped_field =
            file_schema
                .field(1)
                .clone()
                .with_data_type(DataType::Struct(
                    physical_fields.iter().take(2).cloned().collect(),
                ));
        assert_eq!(
            candidate.read_plan.projected_schema.as_ref(),
            &Schema::new(vec![clipped_field])
        );
        assert_eq!(
            candidate.required_bytes,
            (metadata.row_group(0).column(1).compressed_size()
                + metadata.row_group(0).column(2).compressed_size()) as usize,
            "filter cost must count only the leaves the cast target reads"
        );

        // A simultaneous direct access must not prune siblings that the cast
        // needs in the output projection either.
        let projection_plan = crate::projection_read_plan::build_projection_read_plan(
            [expr, projection],
            &file_schema,
            metadata.file_metadata().schema_descr(),
        );
        assert_eq!(projection_plan.projection_mask, expected_mask);
        assert_eq!(
            projection_plan.projected_schema,
            candidate.read_plan.projected_schema
        );

        let mut row_filter = DatafusionArrowPredicate::try_new(
            candidate,
            Count::new(),
            Count::new(),
            Time::new(),
        )
        .unwrap();
        let batch = builder
            .with_projection(row_filter.projection().clone())
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        let error = row_filter.evaluate(batch).unwrap_err().to_string();
        datafusion_common::assert_contains!(error, "While casting struct field 'label'");

        // A retained cast whose target names only the selected field — the
        // shape `retain_field_path` produces for an evolved decimal — clips the
        // read to that field's leaf instead of decoding the whole root.
        let narrow_cast_type =
            DataType::Struct(vec![Field::new("value", DataType::Int32, false)].into());
        let narrow_field = get_field().call(vec![
            datafusion_expr::cast(col("s"), narrow_cast_type.clone()),
            lit("value"),
        ]);
        let narrow_predicate = logical2physical(&narrow_field.gt(lit(5)), &file_schema);
        let candidate =
            FilterCandidateBuilder::new(narrow_predicate, Arc::clone(&file_schema))
                .build(&metadata)
                .expect("building narrow cast candidate")
                .expect("a clipped struct cast must remain evaluable");
        assert_eq!(
            candidate.read_plan.projection_mask,
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [1]),
            "the read must be clipped to the leaf the cast target names"
        );
        assert_eq!(candidate.read_plan.projected_schema.fields().len(), 1);
        assert_eq!(
            candidate.read_plan.projected_schema.field(0).data_type(),
            &narrow_cast_type,
            "sibling leaves must be pruned from the filter schema"
        );

        // The clipped schema must still evaluate: every row has value > 5.
        let mut row_filter = DatafusionArrowPredicate::try_new(
            candidate,
            Count::new(),
            Count::new(),
            Time::new(),
        )
        .unwrap();
        let batch = ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
            .unwrap()
            .with_projection(row_filter.projection().clone())
            .build()
            .unwrap()
            .next()
            .unwrap()
            .unwrap();
        assert_eq!(
            row_filter.evaluate(batch).unwrap(),
            BooleanArray::from(vec![true, true, true])
        );
    }

    /// Deeply nested get_field: get_field(struct_col, 'outer', 'inner') where the
    /// leaf is primitive should allow pushdown. The logical simplifier flattens
    /// nested get_field(get_field(col, 'a'), 'b') into get_field(col, 'a', 'b').
    #[test]
    fn get_field_deeply_nested_allows_pushdown() {
        let table_schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(
                vec![Arc::new(Field::new(
                    "outer",
                    DataType::Struct(
                        vec![Arc::new(Field::new("inner", DataType::Int32, true))].into(),
                    ),
                    true,
                ))]
                .into(),
            ),
            true,
        )]));

        // s['outer']['inner'] > 5
        let get_field_expr = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
            Expr::Literal(ScalarValue::Utf8(Some("inner".to_string())), None),
        ]);
        let expr = get_field_expr.gt(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let expr = logical2physical(&expr, &table_schema);

        assert!(can_expr_be_pushed_down_with_schemas(&expr, &table_schema));
    }

    /// End-to-end: deeply nested get_field filter produces correct leaf indices
    /// and the filter actually works against a Parquet file.
    #[test]
    fn get_field_deeply_nested_filter_candidate() {
        use arrow::array::{Int32Array, StringArray, StructArray};

        // Schema: id (Int32), s (Struct{outer: Struct{extra: Int32, inner: Int32}, tag: Utf8})
        // Parquet leaves: id=0, s.outer.extra=1, s.outer.inner=2, s.tag=3
        let inner_fields: Fields = vec![
            Arc::new(Field::new("extra", DataType::Int32, false)),
            Arc::new(Field::new("inner", DataType::Int32, false)),
        ]
        .into();
        let outer_fields: Fields = vec![
            Arc::new(Field::new(
                "outer",
                DataType::Struct(inner_fields.clone()),
                false,
            )),
            Arc::new(Field::new("tag", DataType::Utf8, false)),
        ]
        .into();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(outer_fields.clone()), false),
        ]));

        let inner_struct = StructArray::new(
            inner_fields,
            vec![
                Arc::new(Int32Array::from(vec![100, 200, 300])) as _,
                Arc::new(Int32Array::from(vec![10, 20, 30])) as _,
            ],
            None,
        );
        let outer_struct = StructArray::new(
            outer_fields,
            vec![
                Arc::new(inner_struct) as _,
                Arc::new(StringArray::from(vec!["x", "y", "z"])) as _,
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(outer_struct),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // Parquet should have 4 leaves: id=0, s.outer.extra=1, s.outer.inner=2, s.tag=3
        assert_eq!(metadata.file_metadata().schema_descr().num_columns(), 4);

        // get_field(s, 'outer', 'inner') > 15
        // Should only need leaf 2 (s.outer.inner), not leaf 1 (s.outer.extra) or leaf 3 (s.tag).
        let get_field_expr = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
            Expr::Literal(ScalarValue::Utf8(Some("inner".to_string())), None),
        ]);
        let expr = get_field_expr.gt(Expr::Literal(ScalarValue::Int32(Some(15)), None));
        let expr = logical2physical(&expr, &file_schema);

        let candidate = FilterCandidateBuilder::new(expr, file_schema)
            .build(&metadata)
            .expect("building candidate")
            .expect("deeply nested get_field filter should be pushable");

        // Only s.outer.inner (leaf 2) should be projected,
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [2]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should select only leaf 2 for s.outer.inner, skipping sibling and cousin leaves"
        );
    }

    /// End-to-end: get_field filter on a struct column with multiple fields
    /// reads only the needed leaf and correctly filters rows during Parquet decoding.
    #[test]
    fn get_field_end_to_end_filters_rows() {
        // Schema: id (Int32), s (Struct{value: Int32, label: Utf8})
        // Parquet leaves: id=0, s.value=1, s.label=2
        let struct_fields: Fields = vec![
            Arc::new(Field::new("value", DataType::Int32, false)),
            Arc::new(Field::new("label", DataType::Utf8, false)),
        ]
        .into();

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(struct_fields.clone()), false),
        ]));

        // +----+--------------------------+
        // | id | s                        |
        // +----+--------------------------+
        // |  1 | {value: 10, label: "a"}  |
        // |  2 | {value: 20, label: "b"}  |
        // |  3 | {value: 30, label: "c"}  |
        // +----+--------------------------+
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3])),
                Arc::new(StructArray::new(
                    struct_fields,
                    vec![
                        Arc::new(Int32Array::from(vec![10, 20, 30])) as _,
                        Arc::new(StringArray::from(vec!["a", "b", "c"])) as _,
                    ],
                    None,
                )),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(reader_file)
                .expect("reader builder");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        // get_field(s, 'value') > 15  — should match rows with value=20 and value=30
        let get_field_expr = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("value".to_string())), None),
        ]);
        let predicate_expr =
            get_field_expr.gt(Expr::Literal(ScalarValue::Int32(Some(15)), None));
        let expr = logical2physical(&predicate_expr, &file_schema);

        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetFileMetrics::new(0, "struct_e2e.parquet", &metrics);

        let row_filter =
            build_row_filter(&expr, &file_schema, &metadata, false, &file_metrics)
                .expect("building row filter")
                .expect("row filter should exist");

        let reader = parquet_reader_builder
            .with_row_filter(row_filter)
            .build()
            .expect("build reader");

        let mut total_rows = 0;
        for batch in reader {
            let batch = batch.expect("record batch");
            total_rows += batch.num_rows();
        }

        assert_eq!(total_rows, 2, "expected 2 rows matching value > 15");
        assert_eq!(file_metrics.pushdown_rows_pruned.value(), 1);
        assert_eq!(file_metrics.pushdown_rows_matched.value(), 2);
    }

    /// Sanity check that the given expression could be evaluated against the given schema without any errors.
    /// This will fail if the expression references columns that are not in the schema or if the types of the columns are incompatible, etc.
    fn check_expression_can_evaluate_against_schema(
        expr: &Arc<dyn PhysicalExpr>,
        table_schema: &Arc<Schema>,
    ) -> bool {
        let batch = RecordBatch::new_empty(Arc::clone(table_schema));
        expr.evaluate(&batch).is_ok()
    }

    /// Multiple sibling fields under one struct root: `s['value'] AND s['label']`.
    /// The projection mask should include exactly those two leaves (not the third
    /// sibling), and the projected schema should be pruned to those siblings.
    #[test]
    fn get_field_multiple_fields_under_same_root_uses_only_those_leaves() {
        // Schema: s (Struct{value: Int32, label: Utf8, extra: Int32})
        // Parquet leaves: s.value=0, s.label=1, s.extra=2
        let struct_fields: Fields = vec![
            Arc::new(Field::new("value", DataType::Int32, false)),
            Arc::new(Field::new("label", DataType::Utf8, false)),
            Arc::new(Field::new("extra", DataType::Int32, false)),
        ]
        .into();

        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(struct_fields.clone()),
            false,
        )]));

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![Arc::new(StructArray::new(
                struct_fields.clone(),
                vec![
                    Arc::new(Int32Array::from(vec![10, 20, 30])) as _,
                    Arc::new(StringArray::from(vec!["a", "b", "c"])) as _,
                    Arc::new(Int32Array::from(vec![100, 200, 300])) as _,
                ],
                None,
            ))],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // s['value'] > 5 AND s['label'] = 'b'
        let value_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("value".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let label_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("label".to_string())), None),
            ])
            .eq(Expr::Literal(
                ScalarValue::Utf8(Some("b".to_string())),
                None,
            ));
        let expr = logical2physical(&value_expr.and(label_expr), &file_schema);

        let candidate = FilterCandidateBuilder::new(expr, Arc::clone(&file_schema))
            .build(&metadata)
            .expect("building candidate")
            .expect("conjunction of two get_field predicates should be pushable");

        // Only s.value (leaf 0) and s.label (leaf 1) should be projected; s.extra (leaf 2) skipped.
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [0, 1]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should include only the two accessed sibling leaves"
        );

        let s_field = candidate
            .read_plan
            .projected_schema
            .field_with_name("s")
            .unwrap();
        let expected_pruned: Fields = vec![
            Arc::new(Field::new("value", DataType::Int32, false)),
            Arc::new(Field::new("label", DataType::Utf8, false)),
        ]
        .into();
        assert_eq!(
            s_field.data_type(),
            &DataType::Struct(expected_pruned),
            "projected struct schema should drop the un-accessed `extra` sibling"
        );
    }

    /// Two predicates share a nested prefix: `s['outer']['a'] AND s['outer']['b']`.
    /// The projection mask should include exactly those two leaves and exclude
    /// the cousin under `s['other']` plus `s['outer']['c']`. The projected
    /// schema must mirror that shape.
    #[test]
    fn get_field_nested_shared_prefix_uses_only_prefix_leaves() {
        // Schema: s (Struct{outer: Struct{a, b, c}, other: Struct{x}})
        // Parquet leaves: s.outer.a=0, s.outer.b=1, s.outer.c=2, s.other.x=3
        let outer_fields: Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, false)),
            Arc::new(Field::new("b", DataType::Int32, false)),
            Arc::new(Field::new("c", DataType::Int32, false)),
        ]
        .into();
        let other_fields: Fields =
            vec![Arc::new(Field::new("x", DataType::Int32, false))].into();
        let s_fields: Fields = vec![
            Arc::new(Field::new(
                "outer",
                DataType::Struct(outer_fields.clone()),
                false,
            )),
            Arc::new(Field::new(
                "other",
                DataType::Struct(other_fields.clone()),
                false,
            )),
        ]
        .into();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(s_fields.clone()),
            false,
        )]));

        let outer_arr = StructArray::new(
            outer_fields,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as _,
                Arc::new(Int32Array::from(vec![10, 20])) as _,
                Arc::new(Int32Array::from(vec![100, 200])) as _,
            ],
            None,
        );
        let other_arr = StructArray::new(
            other_fields,
            vec![Arc::new(Int32Array::from(vec![7, 8])) as _],
            None,
        );
        let s_arr = StructArray::new(
            s_fields,
            vec![Arc::new(outer_arr) as _, Arc::new(other_arr) as _],
            None,
        );
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s_arr)]).unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // s['outer']['a'] > 0 AND s['outer']['b'] > 0
        let a_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(0)), None));
        let b_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("b".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(0)), None));
        let expr = logical2physical(&a_expr.and(b_expr), &file_schema);

        let candidate = FilterCandidateBuilder::new(expr, Arc::clone(&file_schema))
            .build(&metadata)
            .expect("building candidate")
            .expect("shared-prefix nested predicates should be pushable");

        // Only s.outer.a (0) and s.outer.b (1) — not s.outer.c (2), not s.other.x (3).
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [0, 1]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should drop cousin and un-accessed sibling leaves"
        );

        let s_field = candidate
            .read_plan
            .projected_schema
            .field_with_name("s")
            .unwrap();
        let expected_inner: Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, false)),
            Arc::new(Field::new("b", DataType::Int32, false)),
        ]
        .into();
        let expected_outer: Fields = vec![Arc::new(Field::new(
            "outer",
            DataType::Struct(expected_inner),
            false,
        ))]
        .into();
        assert_eq!(
            s_field.data_type(),
            &DataType::Struct(expected_outer),
            "projected schema should keep only the shared-prefix subtree"
        );
    }

    /// Two predicates touch disjoint subtrees of the same struct root:
    /// `s['outer']['a'] AND s['other']['x']`. Both subtrees must be retained
    /// in the projection mask and in the projected schema.
    #[test]
    fn get_field_disjoint_subtrees_keep_both() {
        // Schema: s (Struct{outer: Struct{a, b}, other: Struct{x, y}})
        // Parquet leaves: s.outer.a=0, s.outer.b=1, s.other.x=2, s.other.y=3
        let outer_fields: Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, false)),
            Arc::new(Field::new("b", DataType::Int32, false)),
        ]
        .into();
        let other_fields: Fields = vec![
            Arc::new(Field::new("x", DataType::Int32, false)),
            Arc::new(Field::new("y", DataType::Int32, false)),
        ]
        .into();
        let s_fields: Fields = vec![
            Arc::new(Field::new(
                "outer",
                DataType::Struct(outer_fields.clone()),
                false,
            )),
            Arc::new(Field::new(
                "other",
                DataType::Struct(other_fields.clone()),
                false,
            )),
        ]
        .into();
        let schema = Arc::new(Schema::new(vec![Field::new(
            "s",
            DataType::Struct(s_fields.clone()),
            false,
        )]));

        let outer_arr = StructArray::new(
            outer_fields,
            vec![
                Arc::new(Int32Array::from(vec![1, 2])) as _,
                Arc::new(Int32Array::from(vec![3, 4])) as _,
            ],
            None,
        );
        let other_arr = StructArray::new(
            other_fields,
            vec![
                Arc::new(Int32Array::from(vec![5, 6])) as _,
                Arc::new(Int32Array::from(vec![7, 8])) as _,
            ],
            None,
        );
        let s_arr = StructArray::new(
            s_fields,
            vec![Arc::new(outer_arr) as _, Arc::new(other_arr) as _],
            None,
        );
        let batch =
            RecordBatch::try_new(Arc::clone(&schema), vec![Arc::new(s_arr)]).unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let builder = ParquetRecordBatchReaderBuilder::try_new(reader_file)
            .expect("reader builder");
        let metadata = builder.metadata().clone();
        let file_schema = builder.schema().clone();

        // s['outer']['a'] > 0 AND s['other']['x'] > 0
        let a_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(0)), None));
        let x_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("other".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("x".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(0)), None));
        let expr = logical2physical(&a_expr.and(x_expr), &file_schema);

        let candidate = FilterCandidateBuilder::new(expr, Arc::clone(&file_schema))
            .build(&metadata)
            .expect("building candidate")
            .expect("disjoint nested predicates should be pushable");

        // s.outer.a (0) and s.other.x (2); not s.outer.b (1), not s.other.y (3).
        let expected_mask =
            ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [0, 2]);
        assert_eq!(
            candidate.read_plan.projection_mask, expected_mask,
            "projection_mask should keep one leaf from each disjoint subtree"
        );

        let s_field = candidate
            .read_plan
            .projected_schema
            .field_with_name("s")
            .unwrap();
        let expected_outer: Fields =
            vec![Arc::new(Field::new("a", DataType::Int32, false))].into();
        let expected_other: Fields =
            vec![Arc::new(Field::new("x", DataType::Int32, false))].into();
        let expected_s: Fields = vec![
            Arc::new(Field::new("outer", DataType::Struct(expected_outer), false)),
            Arc::new(Field::new("other", DataType::Struct(expected_other), false)),
        ]
        .into();
        assert_eq!(
            s_field.data_type(),
            &DataType::Struct(expected_s),
            "projected schema should keep one pruned field from each disjoint subtree"
        );
    }

    /// End-to-end: shared-prefix nested predicates filter rows correctly during
    /// Parquet decoding and report the expected pushdown metrics.
    #[test]
    fn get_field_end_to_end_shared_prefix_filters_rows() {
        // Schema: id (Int32), s (Struct{outer: Struct{a, b}})
        // Parquet leaves: id=0, s.outer.a=1, s.outer.b=2
        let outer_fields: Fields = vec![
            Arc::new(Field::new("a", DataType::Int32, false)),
            Arc::new(Field::new("b", DataType::Int32, false)),
        ]
        .into();
        let s_fields: Fields = vec![Arc::new(Field::new(
            "outer",
            DataType::Struct(outer_fields.clone()),
            false,
        ))]
        .into();
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int32, false),
            Field::new("s", DataType::Struct(s_fields.clone()), false),
        ]));

        // +----+--------------------------+
        // | id | s                        |
        // +----+--------------------------+
        // |  1 | {outer: {a: 10, b: 50}}  |  <- a>5 and b<100 → match
        // |  2 | {outer: {a:  0, b: 60}}  |  <- a>5 fails    → drop
        // |  3 | {outer: {a: 20, b: 80}}  |  <- a>5 and b<100 → match
        // |  4 | {outer: {a: 30, b: 200}} |  <- b<100 fails  → drop
        // +----+--------------------------+
        let outer_arr = StructArray::new(
            outer_fields,
            vec![
                Arc::new(Int32Array::from(vec![10, 0, 20, 30])) as _,
                Arc::new(Int32Array::from(vec![50, 60, 80, 200])) as _,
            ],
            None,
        );
        let s_arr = StructArray::new(s_fields, vec![Arc::new(outer_arr) as _], None);
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
                Arc::new(s_arr),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_file = file.reopen().expect("reopen file");
        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(reader_file)
                .expect("reader builder");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        // s['outer']['a'] > 5 AND s['outer']['b'] < 100
        let a_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
            ])
            .gt(Expr::Literal(ScalarValue::Int32(Some(5)), None));
        let b_expr = get_field()
            .call(vec![
                col("s"),
                Expr::Literal(ScalarValue::Utf8(Some("outer".to_string())), None),
                Expr::Literal(ScalarValue::Utf8(Some("b".to_string())), None),
            ])
            .lt(Expr::Literal(ScalarValue::Int32(Some(100)), None));
        let expr = logical2physical(&a_expr.and(b_expr), &file_schema);

        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics =
            ParquetFileMetrics::new(0, "shared_prefix_e2e.parquet", &metrics);

        let row_filter =
            build_row_filter(&expr, &file_schema, &metadata, false, &file_metrics)
                .expect("building row filter")
                .expect("row filter should exist");

        let reader = parquet_reader_builder
            .with_row_filter(row_filter)
            .build()
            .expect("build reader");

        let mut total_rows = 0;
        for batch in reader {
            let batch = batch.expect("record batch");
            total_rows += batch.num_rows();
        }

        assert_eq!(
            total_rows, 2,
            "expected 2 rows matching s.outer.a > 5 AND s.outer.b < 100"
        );
        assert_eq!(file_metrics.pushdown_rows_pruned.value(), 2);
        assert_eq!(file_metrics.pushdown_rows_matched.value(), 2);
    }

    #[test]
    fn test_group_same_column_conjuncts_merges_and_preserves_distinct_struct_leaves() {
        let s_fields = Fields::from(vec![
            Field::new("a", DataType::Int32, true),
            Field::new("b", DataType::Int32, true),
        ]);
        let schema = Arc::new(Schema::new(vec![
            Field::new("x", DataType::Int32, true),
            Field::new("y", DataType::Int32, true),
            Field::new("s", DataType::Struct(s_fields.clone()), true),
        ]));
        let s_arr = StructArray::new(
            s_fields,
            vec![
                Arc::new(Int32Array::from(vec![Some(10), Some(20), None, Some(30)])) as _,
                Arc::new(Int32Array::from(vec![Some(5), Some(15), Some(25), None])) as _,
            ],
            None,
        );
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![Some(1), Some(5), None, Some(10)])),
                Arc::new(Int32Array::from(vec![
                    Some(100),
                    Some(200),
                    Some(300),
                    None,
                ])),
                Arc::new(s_arr),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let parquet_reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
                .expect("reader builder");
        let metadata = parquet_reader_builder.metadata().clone();
        let file_schema = parquet_reader_builder.schema().clone();

        // 6 conjuncts: 2 on `x`, 2 on `y`, 2 on `s.a`, 1 on `s.b` -> 7 total.
        let s_a = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("a".to_string())), None),
        ]);
        let s_b = get_field().call(vec![
            col("s"),
            Expr::Literal(ScalarValue::Utf8(Some("b".to_string())), None),
        ]);
        let expr = col("x")
            .gt_eq(lit(2i32))
            .and(col("x").lt_eq(lit(10i32)))
            .and(col("y").gt_eq(lit(100i32)))
            .and(col("y").lt_eq(lit(250i32)))
            .and(s_a.clone().gt(lit(5i32)))
            .and(s_a.lt(lit(25i32)))
            .and(s_b.gt(lit(10i32)));
        let phys = logical2physical(&expr, &file_schema);

        // Ungrouped (stock default) keeps all 7 conjuncts separate.
        let ungrouped = prebuild_row_filter_candidates_with_grouping(
            &phys,
            &file_schema,
            &metadata,
            false,
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(ungrouped.len(), 7);

        // Grouped merges same-leaf conjuncts into 4 predicates: x, y, s.a, s.b
        // (crucially NOT merging s.a with s.b!).
        let grouped = prebuild_row_filter_candidates_with_grouping(
            &phys,
            &file_schema,
            &metadata,
            true,
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(grouped.len(), 4);
        // Each leaf (0=x, 1=y, 2=s.a, 3=s.b) is read by exactly 1 candidate.
        for leaf in 0..4 {
            let readers = grouped.iter().filter(|c| c.reads_leaf(leaf)).count();
            assert_eq!(readers, 1, "leaf {leaf} should be read by 1 candidate");
        }

        // Verify exact row evaluation matches on the Parquet reader.
        let metrics = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetFileMetrics::new(0, "grouped.parquet", &metrics);
        let row_filter = row_filter_from_prebuilt(&grouped, false, &file_metrics);
        let reader = parquet_reader_builder
            .with_row_filter(row_filter)
            .build()
            .unwrap();
        let total_rows: usize = reader.map(|b| b.unwrap().num_rows()).sum();
        // Only row 1 (x=5, y=200, s.a=20, s.b=15) satisfies all 7 conjuncts.
        assert_eq!(total_rows, 1);
        assert_eq!(file_metrics.pushdown_rows_pruned.value(), 3);
        assert_eq!(file_metrics.pushdown_rows_matched.value(), 1);
    }

    #[test]
    fn test_group_same_column_elides_always_true_conjuncts_safely() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("non_null_k", DataType::Int32, false),
            Field::new("nullable_k", DataType::Int32, true),
            Field::new("selective", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
                Arc::new(Int32Array::from(vec![Some(10), None, Some(30), Some(40)])),
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
                .expect("reader builder");
        let metadata = reader_builder.metadata().clone();
        let file_schema = reader_builder.schema().clone();

        // `non_null_k >= 1 AND non_null_k <= 100` is strictly contained in RG stats
        // (10..=40, 0 nulls) -> elided! `nullable_k >= 1` has a NULL -> MUST be kept!
        // `selective > 2` is not contained -> kept!
        let expr = col("non_null_k")
            .gt_eq(lit(1i32))
            .and(col("non_null_k").lt_eq(lit(100i32)))
            .and(col("nullable_k").gt_eq(lit(1i32)))
            .and(col("selective").gt(lit(2i32)));
        let phys = logical2physical(&expr, &file_schema);

        let grouped = prebuild_row_filter_candidates_with_grouping(
            &phys,
            &file_schema,
            &metadata,
            true,
            Some(&[0]),
            None,
            None,
        )
        .unwrap()
        .unwrap();
        // Only `nullable_k >= 1` (leaf 1) and `selective > 2` (leaf 2) remain;
        // leaf 0 (`non_null_k`) is completely elided!
        assert_eq!(grouped.len(), 2);
        assert!(grouped.iter().all(|c| !c.reads_leaf(0)));
        assert_eq!(grouped.iter().filter(|c| c.reads_leaf(1)).count(), 1);
        assert_eq!(grouped.iter().filter(|c| c.reads_leaf(2)).count(), 1);
    }

    #[test]
    fn test_group_same_column_keeps_float_nan_and_does_not_reorder_fallible_past_guard() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("f", DataType::Float64, false),
            Field::new("s", DataType::Utf8, false),
            Field::new("kind", DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow::array::Float64Array::from(vec![
                    1.0,
                    f64::NAN,
                    2.0,
                    3.0,
                ])),
                Arc::new(StringArray::from(vec!["", "abc", "4", "10"])),
                Arc::new(StringArray::from(vec!["num", "txt", "num", "num"])),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
                .expect("reader builder");
        let metadata = reader_builder.metadata().clone();
        let file_schema = reader_builder.schema().clone();

        // 1. Float column with NaN: `f <= 10.0` MUST NOT be elided even though
        // Parquet min/max stats are [1.0, 3.0] with 0 nulls!
        let float_expr = col("f").lt_eq(lit(10.0f64)).and(col("kind").eq(lit("num")));
        let float_phys = logical2physical(&float_expr, &file_schema);
        let float_grouped = prebuild_row_filter_candidates_with_grouping(
            &float_phys,
            &file_schema,
            &metadata,
            true,
            Some(&[0]),
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            float_grouped.len(),
            2,
            "f <= 10.0 must not be elided on Float64"
        );
        assert_eq!(float_grouped.iter().filter(|c| c.reads_leaf(0)).count(), 1);

        // 2. Fallible conjunct `CAST(s AS INT) > 5` after intervening `kind = 'num'`
        // MUST NOT be merged into the earlier `s <> ''` group ahead of `kind = 'num'`.
        let guard_expr = col("s")
            .not_eq(lit(""))
            .and(col("kind").eq(lit("num")))
            .and(
                Expr::Cast(Cast::new(Box::new(col("s")), DataType::Int32)).gt(lit(5i32)),
            );
        let guard_phys = logical2physical(&guard_expr, &file_schema);
        let guard_grouped = prebuild_row_filter_candidates_with_grouping(
            &guard_phys,
            &file_schema,
            &metadata,
            true,
            Some(&[0]),
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            guard_grouped.len(),
            3,
            "fallible CAST(s AS INT) must stay after intervening `kind = 'num'` guard"
        );
        assert!(!guard_grouped[0].has_fallible);
        assert!(!guard_grouped[1].has_fallible);
        assert!(guard_grouped[2].has_fallible);
    }

    #[test]
    fn test_group_same_column_does_not_move_trailing_infallible_ahead_of_fallible() {
        let schema = Arc::new(Schema::new(vec![
            Field::new("a", DataType::Int32, false),
            Field::new("b", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![0, 5, 12, 3])),
                Arc::new(Int32Array::from(vec![5, 5, 0, 5])),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
                .expect("reader builder");
        let metadata = reader_builder.metadata().clone();
        let file_schema = reader_builder.schema().clone();

        // `a > 1 AND 100 / b > 3 AND a < 10`: the trailing infallible `a < 10`
        // shares leaf 0 with `a > 1` but MUST NOT be merged ahead of the
        // intervening fallible `100 / b > 3`.
        let expr = col("a")
            .gt(lit(1i32))
            .and((lit(100i32) / col("b")).gt(lit(3i32)))
            .and(col("a").lt(lit(10i32)));
        let phys = logical2physical(&expr, &file_schema);
        let grouped = prebuild_row_filter_candidates_with_grouping(
            &phys,
            &file_schema,
            &metadata,
            true,
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            grouped.len(),
            3,
            "trailing `a < 10` must stay after fallible `100 / b > 3`"
        );
        assert!(grouped[0].reads_leaf(0));
        assert!(!grouped[0].has_fallible);
        assert!(grouped[1].reads_leaf(1));
        assert!(grouped[1].has_fallible);
        assert!(grouped[2].reads_leaf(0));
        assert!(!grouped[2].has_fallible);
    }

    #[test]
    fn test_group_same_column_uses_conjunct_analyzer_and_skips_redundant_bounds() {
        use datafusion_expr::ColumnarValue;
        use std::fmt::{Display, Formatter};
        use std::hash::{Hash, Hasher};

        #[derive(Debug)]
        struct MockBloomExpr {
            col: Arc<dyn PhysicalExpr>,
        }

        impl PartialEq for MockBloomExpr {
            fn eq(&self, other: &Self) -> bool {
                self.col.as_ref() == other.col.as_ref()
            }
        }

        impl Eq for MockBloomExpr {}

        impl Hash for MockBloomExpr {
            fn hash<H: Hasher>(&self, state: &mut H) {
                "mock_bloom".hash(state);
                self.col.hash(state);
            }
        }

        impl Display for MockBloomExpr {
            fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                write!(f, "mock_bloom({})", self.col)
            }
        }

        impl PhysicalExpr for MockBloomExpr {
            fn data_type(&self, _schema: &Schema) -> Result<DataType> {
                Ok(DataType::Boolean)
            }

            fn nullable(&self, _schema: &Schema) -> Result<bool> {
                Ok(false)
            }

            fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
                let arr = self.col.evaluate(batch)?.into_array(batch.num_rows())?;
                let ints = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                let out: BooleanArray =
                    ints.iter().map(|v| Some(v == Some(20))).collect();
                Ok(ColumnarValue::Array(Arc::new(out)))
            }

            fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
                vec![&self.col]
            }

            fn with_new_children(
                self: Arc<Self>,
                mut children: Vec<Arc<dyn PhysicalExpr>>,
            ) -> Result<Arc<dyn PhysicalExpr>> {
                Ok(Arc::new(Self {
                    col: children.remove(0),
                }))
            }

            fn fmt_sql(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
                write!(f, "{self}")
            }
        }

        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int32, false),
            Field::new("v", DataType::Int32, false),
        ]));
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(vec![10, 20, 30, 40])),
                Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            ],
        )
        .unwrap();

        let file = NamedTempFile::new().expect("temp file");
        let mut writer =
            ArrowWriter::try_new(file.reopen().unwrap(), Arc::clone(&schema), None)
                .expect("writer");
        writer.write(&batch).expect("write batch");
        writer.close().expect("close writer");

        let reader_builder =
            ParquetRecordBatchReaderBuilder::try_new(file.reopen().unwrap())
                .expect("reader builder");
        let metadata = reader_builder.metadata().clone();
        let file_schema = reader_builder.schema().clone();

        let k_col: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
        let ge_10: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&k_col),
            Operator::GtEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        ));
        let le_40: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&k_col),
            Operator::LtEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(40)))),
        ));
        let static_ge_15: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
            Arc::clone(&k_col),
            Operator::GtEq,
            Arc::new(Literal::new(ScalarValue::Int32(Some(15)))),
        ));
        let bloom: Arc<dyn PhysicalExpr> = Arc::new(MockBloomExpr { col: k_col });
        let combined = conjunction([
            Arc::clone(&static_ge_15),
            Arc::clone(&ge_10),
            Arc::clone(&le_40),
            Arc::clone(&bloom),
        ]);

        // Without analyzer, custom MockBloomExpr is treated as fallible -> staged into 2 exprs.
        let without_analyzer = prebuild_row_filter_candidates_with_grouping(
            &combined,
            &file_schema,
            &metadata,
            true,
            None,
            None,
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(without_analyzer.len(), 1);
        assert!(without_analyzer[0].has_fallible);
        assert_eq!(without_analyzer[0].physical_exprs().len(), 2);

        // With analyzer recognizing MockBloomExpr as infallible -> fused into 1 expr, not fallible.
        let analyzer: crate::opener::ConjunctAnalyzer = Arc::new(|expr, _| {
            let inf = is_infallible_expr(expr)
                || expr.is::<MockBloomExpr>()
                || expr.downcast_ref::<BinaryExpr>().is_some_and(|b| {
                    *b.op() == Operator::And
                        && (is_infallible_expr(b.left())
                            || b.left().is::<MockBloomExpr>())
                        && (is_infallible_expr(b.right())
                            || b.right().is::<MockBloomExpr>())
                });
            (inf, 5)
        });
        let with_analyzer = prebuild_row_filter_candidates_with_grouping(
            &combined,
            &file_schema,
            &metadata,
            true,
            None,
            Some(&analyzer),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(with_analyzer.len(), 1);
        assert!(!with_analyzer[0].has_fallible);
        assert_eq!(with_analyzer[0].physical_exprs().len(), 1);

        // With skip predicate targeting only dynamic bounds (10, 40), static `k >= 15`
        // and `mock_bloom(k)` both survive and fuse into 1 infallible expr.
        let skip: crate::opener::RowFilterSkipPredicate = Arc::new(|expr| {
            expr.downcast_ref::<BinaryExpr>().is_some_and(|b| {
                matches!(b.op(), Operator::GtEq | Operator::LtEq)
                    && b.right().downcast_ref::<Literal>().is_some_and(|l| {
                        *l.value() == ScalarValue::Int32(Some(10))
                            || *l.value() == ScalarValue::Int32(Some(40))
                    })
            })
        });
        let skipped = prebuild_row_filter_candidates_with_grouping(
            &combined,
            &file_schema,
            &metadata,
            true,
            None,
            Some(&analyzer),
            Some(&skip),
        )
        .unwrap()
        .unwrap();
        assert_eq!(skipped.len(), 1);
        assert!(!skipped[0].has_fallible);
        assert_eq!(skipped[0].physical_exprs().len(), 1);
        let rendered = format!("{}", skipped[0].physical_exprs()[0]);
        assert!(rendered.contains("mock_bloom("), "got: {rendered}");
        assert!(rendered.contains("15"), "static bound lost: {rendered}");
        assert!(
            !rendered.contains("10"),
            "dynamic lo not skipped: {rendered}"
        );
        assert!(
            !rendered.contains("40"),
            "dynamic hi not skipped: {rendered}"
        );

        // If no companion survives (only dynamic bounds, no bloom), skip MUST NOT
        // drop the bounds and empty the filter.
        let bounds_only = conjunction([Arc::clone(&ge_10), Arc::clone(&le_40)]);
        let preserved = prebuild_row_filter_candidates_with_grouping(
            &bounds_only,
            &file_schema,
            &metadata,
            true,
            None,
            Some(&analyzer),
            Some(&skip),
        )
        .unwrap()
        .unwrap();
        assert_eq!(preserved.len(), 1);
        let rendered_only = format!("{}", preserved[0].physical_exprs()[0]);
        assert!(rendered_only.contains("10") && rendered_only.contains("40"));
    }
}
