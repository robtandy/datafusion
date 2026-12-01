// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use arrow::array::{Array, Int32Array, Int64Array};
use arrow::datatypes::SchemaRef;
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion_catalog::{ScanArgs, TableProvider};
use datafusion_common::stats::Precision;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{
    ColumnStatistics, DFSchema, NullEquality, Result, ScalarValue, Statistics,
    internal_datafusion_err, internal_err,
};
use datafusion_common_runtime::JoinSet;
use datafusion_datasource::PartitionedFile;
use datafusion_datasource::file::FileSource;
use datafusion_datasource::file_compression_type::FileCompressionType;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::{FileScanConfig, FileScanConfigBuilder};
use datafusion_datasource::morsel::Morselizer;
use datafusion_datasource::source::{DataSource, DataSourceExec};
use datafusion_datasource_parquet::{
    AdaptiveRowFilterConfig, AdaptiveRowFilterContext, AdaptiveRowFilterMode,
    CachedParquetFileReaderFactory, DefaultParquetFileReaderFactory, ParquetAccessPlan,
    ParquetFileMetrics, ParquetSplitConfig, RowFilterSkipPredicate,
    RowGroupAccessPlanFilter, file_format::ParquetFormat, metadata::DFParquetMetadata,
    source::ParquetSource,
};
use datafusion_execution::TaskContext;
use datafusion_expr::expr_rewriter::unnormalize_cols;
use datafusion_expr::interval_arithmetic::Interval;
use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
use datafusion_expr::{Expr, Operator as ExprOperator, TableScan};
use datafusion_physical_expr::expressions::{
    BinaryExpr, Column, DynamicFilterPhysicalExpr, InListExpr, Literal,
};
use datafusion_physical_expr::projection::ProjectionExprs;
use datafusion_physical_expr::scalar_subquery::ScalarSubqueryExpr;
use datafusion_physical_expr::utils::{
    collect_columns, reassign_expr_columns, split_conjunction,
};
use datafusion_physical_expr::{
    LexOrdering, PhysicalExpr, PhysicalSortExpr, conjunction, create_physical_expr,
};
use datafusion_physical_expr_common::physical_expr::is_volatile;
use datafusion_physical_optimizer::pruning::{PruningPredicate, PruningPredicateBuilder};
use datafusion_physical_plan::ExecutionPlan;
use datafusion_physical_plan::empty::EmptyExec;
use datafusion_physical_plan::filter_pushdown::PushedDown;
use datafusion_physical_plan::metrics::{ExecutionPlanMetricsSet, MetricBuilder};
use datafusion_physical_plan::sort_pushdown::SortOrderPushdownResult;
use datafusion_session::Session;
use futures::StreamExt;

use crate::datasource::listing::ListingTable;

use super::adaptive_filter::{self, CompiledFilter};
use super::aggregate::SharedLimitedDistinct;
use super::dag::{ScalarSubqueryState, StageSpec, count_dag_stage_refs};
use super::hash_join::{JoinOutputCol, KeyKind, ProbeJoinKind};
use super::join_filter::{
    BoundJoinPredicates, DynamicJoinFilterConfig, DynamicJoinFilterData,
    JoinBloomFilterExpr, JoinFilterBinding, JoinMembershipFilter,
    MAX_REGISTER_BLOOM_ROWS,
};
use super::metrics::RunMetrics;
use super::planner::{
    EstimatedCardinality, estimate_conjuncts_selectivity, estimate_field_bytes,
    extract_const_equality_col_name, pipeline_has_non_stage_filter,
};
use super::radix_join::RADIX_JOIN_THRESHOLD_ROWS;
use super::sort::{SharedTopNThreshold, TopNFilterBinding, TopNKeyBinding};
use super::{Operator, Pipeline, PostSort, Sink, Source, WorkerState, supported_expr};

mod ready;
#[cfg(test)]
mod tests;

pub(super) use ready::{ClaimedWork, ReadyReaders, ReadyTryClaim};
use ready::{Phase2Queue, Phase2Task, Publisher};

const MAX_READ_AHEAD: usize = 16;
const WIDE_NON_PRED_COL_THRESHOLD: usize = 8;

#[derive(Debug, Clone)]
struct BulkScanPlan {
    /// Wider file projection decoding both output columns and static predicate
    /// columns when `pushdown_operators` narrowed the scan schema (`None` when
    /// the output schema already contains all predicate columns).
    bulk_projection: Option<ProjectionExprs>,
    bulk_schema: SchemaRef,
    /// Mapping from `bulk_schema` column indices to `ParquetScan.schema`
    /// (`None` when identity).
    bulk_to_output: Option<Vec<usize>>,
    /// Exact static conjuncts pushed down (`PushedDown::Yes`), in
    /// `bulk_schema` coordinates.
    pushed_static_preds: Vec<Arc<dyn PhysicalExpr>>,
}

/// Worker-side execution plan for Mode B (`BulkDecode + BatchView`) row groups.
#[derive(Debug)]
pub(in crate::morsel) struct BulkFilterPlan {
    pub(in crate::morsel) compiled_filter: Option<CompiledFilter>,
    pub(in crate::morsel) bulk_to_output: Option<Vec<usize>>,
    pub(in crate::morsel) output_schema: SchemaRef,
}

#[derive(Debug, Clone)]
pub(in crate::morsel) struct FrozenGroupFilterBinding {
    pub(in crate::morsel) group_key_idx: usize,
    pub(in crate::morsel) scan_column: Column,
    pub(in crate::morsel) scan_schema: SchemaRef,
}

fn flatten_physical_or(
    expr: &Arc<dyn PhysicalExpr>,
    out: &mut Vec<Arc<dyn PhysicalExpr>>,
) {
    if let Some(bin) = expr.downcast_ref::<BinaryExpr>()
        && *bin.op() == ExprOperator::Or
    {
        flatten_physical_or(bin.left(), out);
        flatten_physical_or(bin.right(), out);
    } else {
        out.push(Arc::clone(expr));
    }
}

pub(super) struct ParquetFilterAnalysis {
    pub(super) selectivity: f64,
    pub(super) tightened_domains: Vec<(usize, usize)>,
    pub(super) used_heuristic: bool,
    pub(super) has_scalar_subquery: bool,
}

#[derive(Debug)]
pub(super) struct ParquetScan {
    pub(super) table: String,
    pub(super) schema: SchemaRef,
    // An admitted listing scan may have no files, without losing its projected schema.
    config: Option<Box<FileScanConfig>>,
    files: Arc<[PartitionedFile]>,
    pushdown_filters: bool,
    bulk_scan_plan: Option<BulkScanPlan>,
    dynamic_join_filters: Vec<JoinFilterBinding>,
    /// Dynamic join filter IDs proven universally valid across ALL consumers
    /// of an enclosing shared CSE stage.
    universal_shared_filter_ids: Vec<usize>,
    dynamic_topn_filter: Option<Box<TopNFilterBinding>>,
    dynamic_frozen_group_filter: Option<Box<FrozenGroupFilterBinding>>,
    pub(super) metrics: ExecutionPlanMetricsSet,
}

impl ParquetScan {
    pub(super) async fn lower(
        table: &ListingTable,
        scan: &TableScan,
        session: &dyn Session,
    ) -> Result<std::result::Result<Self, String>> {
        let unsupported = |feature| {
            Ok(Err(format!(
                "native Parquet morsels do not support {feature} on {}",
                scan.table_name
            )))
        };
        let options = table.options();
        let Some(format) = options.format.downcast_ref::<ParquetFormat>() else {
            return unsupported("non-Parquet listing scans");
        };
        if !options.table_partition_cols.is_empty() {
            return unsupported("partition columns");
        }
        if !options.file_sort_order.is_empty() || options.output_partitioning.is_some() {
            return unsupported("declared file ordering or distribution");
        }
        let crypto = &format.options().crypto;
        if crypto.file_decryption.is_some() || crypto.factory_id.is_some() {
            return unsupported("Parquet encryption");
        }
        let filters: Vec<_> = unnormalize_cols(scan.filters.iter().cloned())
            .into_iter()
            .collect();
        for filter in &filters {
            if !supported_expr(filter)? {
                return unsupported("a scan-context or asynchronous filter");
            }
        }
        let leaf = table
            .scan_with_args(
                session,
                ScanArgs::default()
                    .with_projection(scan.projection.as_deref())
                    .with_filters(Some(&filters)),
            )
            .await?;
        let plan = leaf.plan();
        let mut source = Self {
            table: scan.table_name.to_string(),
            schema: plan.schema(),
            config: None,
            files: Arc::default(),
            pushdown_filters: false,
            bulk_scan_plan: None,
            dynamic_join_filters: Vec::new(),
            universal_shared_filter_ids: Vec::new(),
            dynamic_topn_filter: None,
            dynamic_frozen_group_filter: None,
            metrics: ExecutionPlanMetricsSet::new(),
        };
        if source.schema.as_ref() != scan.projected_schema.as_arrow() {
            return unsupported("a scan schema different from the logical projection");
        }
        if plan.is::<EmptyExec>() {
            return Ok(Ok(source));
        }
        let Some(config) = plan
            .downcast_ref::<DataSourceExec>()
            .and_then(|exec| exec.data_source().downcast_ref::<FileScanConfig>())
        else {
            return unsupported("a wrapped Parquet scan");
        };
        let Some(parquet) = config.file_source().downcast_ref::<ParquetSource>() else {
            return unsupported("a non-Parquet file source");
        };
        if config.limit.is_some()
            || config.preserves_file_order()
            || config.output_partitioning.is_some()
        {
            return unsupported("scan limits, ordering or distribution");
        }
        if config.file_compression_type != FileCompressionType::UNCOMPRESSED
            || config
                .file_groups
                .iter()
                .flat_map(|group| group.iter())
                .any(|file| {
                    file.range.is_some()
                        || !file.extensions.is_empty()
                        || !file.partition_values.is_empty()
                })
        {
            return unsupported("a split, compressed or extended file layout");
        }
        if !config.table_partition_cols().is_empty()
            || !parquet.table_schema().virtual_columns().is_empty()
        {
            return unsupported("partition or virtual columns");
        }
        if let Some(feature) = parquet.unsupported_buffered_morsel_source() {
            return unsupported(feature);
        }

        let pushdown_filters =
            session.config_options().execution.parquet.pushdown_filters
                || parquet.table_parquet_options().global.pushdown_filters;
        let mut config = config.clone();
        if !pushdown_filters {
            config.file_source = Arc::new(parquet.clone().with_pushdown_filters(false));
            Self::attach_pruning_hints(
                &mut config,
                &scan.filters,
                &scan.projected_schema,
                session,
            )?;
        }
        source.pushdown_filters = pushdown_filters;
        source.metrics = config.file_source().metrics().clone();
        source.files = std::mem::take(&mut config.file_groups)
            .into_iter()
            .flat_map(|group| group.into_inner())
            .collect();
        source.config = Some(Box::new(config));
        Ok(Ok(source))
    }

    fn attach_pruning_hints(
        config: &mut FileScanConfig,
        scan_filters: &[Expr],
        projected_schema: &DFSchema,
        session: &dyn Session,
    ) -> Result<()> {
        // The listing provider's file predicates are inexact. Attach pruning
        // hints in projected coordinates, without removing any logical Filter.
        let physical_hints = scan_filters
            .iter()
            .filter(|expr| {
                !expr.is_volatile()
                    && !expr
                        .exists(|e| Ok(matches!(e, Expr::ScalarSubquery(_))))
                        .unwrap_or(true)
                    && expr
                        .column_refs()
                        .iter()
                        .all(|col| projected_schema.has_column(col))
            })
            .map(|expr| {
                create_physical_expr(
                    expr,
                    projected_schema,
                    session.execution_props(),
                    &PhysicalPlanningContext::default(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        if !physical_hints.is_empty() {
            let mut prune_only = session.config_options().clone();
            prune_only.execution.parquet.pushdown_filters = false;
            let update = config.try_pushdown_filters(physical_hints, &prune_only)?;
            if update
                .filters
                .iter()
                .any(|pushed| matches!(pushed, PushedDown::Yes))
            {
                return internal_err!(
                    "Native Parquet scan received exact filter pushdown"
                );
            }
            if let Some(updated) = update.updated_node {
                *config = updated
                    .downcast_ref::<FileScanConfig>()
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Expected FileScanConfig from Parquet filter pushdown"
                        )
                    })?
                    .clone();
            }
        }
        Ok(())
    }

    pub(super) fn pushdown_operators(
        &mut self,
        operators: &mut Vec<Operator>,
        is_count_sink: bool,
        scan_filters: &[Expr],
        scan_projected_schema: &DFSchema,
        session: &dyn Session,
    ) -> Result<()> {
        if !self.pushdown_filters {
            return Ok(());
        }
        let Some(config) = self.config.as_mut() else {
            return Ok(());
        };

        let leading_filters = operators
            .iter()
            .take_while(|op| {
                matches!(
                    op,
                    Operator::Filter {
                        projection: None,
                        ..
                    }
                )
            })
            .count();
        if leading_filters == 0 {
            if !scan_filters.is_empty() {
                if let Some(parquet) =
                    config.file_source().downcast_ref::<ParquetSource>()
                {
                    config.file_source =
                        Arc::new(parquet.clone().with_pushdown_filters(false));
                }
                Self::attach_pruning_hints(
                    config,
                    scan_filters,
                    scan_projected_schema,
                    session,
                )?;
                self.metrics = config.file_source().metrics().clone();
            }
            return Ok(());
        }

        let drained: Vec<_> = operators.drain(..leading_filters).collect();
        let mut candidates = Vec::new();
        let mut residual = Vec::new();
        for op in drained {
            let Operator::Filter { predicate, .. } = op else {
                unreachable!();
            };
            for expr in split_conjunction(&predicate) {
                let has_scalar_subquery =
                    expr.exists(|e| Ok(e.is::<ScalarSubqueryExpr>()))?;
                if is_volatile(expr) || has_scalar_subquery {
                    residual.push(Arc::clone(expr));
                } else {
                    candidates.push(Arc::clone(expr));
                }
            }
        }
        let mut pushed_static_preds = Vec::new();
        if !candidates.is_empty() {
            let mut pushdown_cfg = session.config_options().clone();
            pushdown_cfg.execution.parquet.pushdown_filters = true;
            let update =
                config.try_pushdown_filters(candidates.clone(), &pushdown_cfg)?;
            if update.filters.len() != candidates.len() {
                return internal_err!(
                    "Parquet filter pushdown returned {} results for {} filters",
                    update.filters.len(),
                    candidates.len()
                );
            }
            for (expr, pushed) in candidates.into_iter().zip(update.filters) {
                if matches!(pushed, PushedDown::Yes) {
                    pushed_static_preds.push(expr);
                } else {
                    residual.push(expr);
                }
            }
            if let Some(updated) = update.updated_node {
                **config = updated
                    .downcast_ref::<FileScanConfig>()
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Expected FileScanConfig from Parquet filter pushdown"
                        )
                    })?
                    .clone();
            }
        }
        if !residual.is_empty() {
            operators.insert(
                0,
                Operator::Filter {
                    predicate: conjunction(residual),
                    projection: None,
                },
            );
        }

        // Narrow the Parquet output projection when pushed-down filter columns
        // are no longer referenced by remaining operators or the sink.
        let mut needed_cols = Vec::new();
        let mut first_projection = None;
        for (idx, op) in operators.iter().enumerate() {
            match op {
                Operator::Filter { predicate, .. } => {
                    needed_cols.extend(
                        collect_columns(predicate).into_iter().map(|c| c.index()),
                    );
                }
                Operator::Projection(projector) => {
                    needed_cols.extend(projector.projection().column_indices());
                    first_projection = Some(idx);
                    break;
                }
                Operator::HashProbe(_) => break,
            }
        }
        let mut narrowed_for_bulk = false;
        if first_projection.is_some() || is_count_sink {
            needed_cols.sort_unstable();
            needed_cols.dedup();
            if needed_cols.len() < self.schema.fields().len() {
                let pre_narrow_schema = Arc::clone(&self.schema);
                let pre_narrow_projection = config
                    .file_source()
                    .downcast_ref::<ParquetSource>()
                    .map(|p| p.projection_exprs().clone());
                let narrow = ProjectionExprs::from_indices(&needed_cols, &self.schema);
                if let Some(updated) = config.try_swapping_with_projection(&narrow)? {
                    let updated = updated
                        .downcast_ref::<FileScanConfig>()
                        .ok_or_else(|| {
                            internal_datafusion_err!(
                                "Expected FileScanConfig from Parquet projection pushdown"
                            )
                        })?
                        .clone();
                    let narrowed_schema = updated.projected_schema()?;
                    if narrowed_schema.as_ref() == &self.schema.project(&needed_cols)? {
                        let end = first_projection.map_or(operators.len(), |i| i + 1);
                        let mut remapped = Vec::with_capacity(end);
                        for op in &operators[..end] {
                            match op {
                                Operator::Filter {
                                    predicate,
                                    projection,
                                } => {
                                    debug_assert!(projection.is_none());
                                    remapped.push(Operator::Filter {
                                        predicate: narrow.project_expr(predicate)?,
                                        projection: None,
                                    });
                                }
                                Operator::Projection(projector) => {
                                    let proj = projector
                                        .projection()
                                        .clone()
                                        .try_map_exprs(|expr| narrow.project_expr(&expr))?
                                        .make_projector_with_schema_metadata(
                                            &narrowed_schema,
                                            projector.output_schema(),
                                        )?;
                                    remapped.push(Operator::Projection(proj));
                                }
                                Operator::HashProbe(_) => unreachable!(),
                            }
                        }
                        for (slot, op) in operators[..end].iter_mut().zip(remapped) {
                            *slot = op;
                        }
                        **config = updated;
                        self.schema = narrowed_schema;
                        if !pushed_static_preds.is_empty()
                            && let Some(pre_proj) = pre_narrow_projection
                        {
                            // Keep only columns needed by either output or
                            // pushed static predicates in `bulk_schema`.
                            let mut bulk_cols = needed_cols.clone();
                            for expr in &pushed_static_preds {
                                bulk_cols.extend(
                                    collect_columns(expr).into_iter().map(|c| c.index()),
                                );
                            }
                            bulk_cols.sort_unstable();
                            bulk_cols.dedup();
                            if bulk_cols.len() == pre_narrow_schema.fields().len() {
                                self.bulk_scan_plan = Some(BulkScanPlan {
                                    bulk_projection: Some(pre_proj),
                                    bulk_schema: pre_narrow_schema,
                                    bulk_to_output: Some(needed_cols.clone()),
                                    pushed_static_preds: pushed_static_preds.clone(),
                                });
                            } else {
                                let bulk_narrow = ProjectionExprs::from_indices(
                                    &bulk_cols,
                                    &pre_narrow_schema,
                                );
                                let remapped_preds = pushed_static_preds
                                    .iter()
                                    .map(|e| bulk_narrow.project_expr(e))
                                    .collect::<Result<Vec<_>>>()?;
                                let bulk_to_output: Vec<usize> = needed_cols
                                    .iter()
                                    .map(|col_idx| {
                                        bulk_cols.binary_search(col_idx).expect(
                                            "needed_cols is a subset of bulk_cols",
                                        )
                                    })
                                    .collect();
                                let selected_proj_exprs: Vec<_> = bulk_cols
                                    .iter()
                                    .map(|&idx| pre_proj.as_ref()[idx].clone())
                                    .collect();
                                let bulk_schema =
                                    Arc::new(pre_narrow_schema.project(&bulk_cols)?);
                                self.bulk_scan_plan = Some(BulkScanPlan {
                                    bulk_projection: Some(ProjectionExprs::new(
                                        selected_proj_exprs,
                                    )),
                                    bulk_schema,
                                    bulk_to_output: Some(bulk_to_output),
                                    pushed_static_preds: remapped_preds,
                                });
                            }
                            narrowed_for_bulk = true;
                        }
                    }
                }
            }
        }
        if !narrowed_for_bulk && !pushed_static_preds.is_empty() {
            self.bulk_scan_plan = Some(BulkScanPlan {
                bulk_projection: None,
                bulk_schema: Arc::clone(&self.schema),
                bulk_to_output: None,
                pushed_static_preds,
            });
        }

        self.metrics = config.file_source().metrics().clone();
        Ok(())
    }

    pub(super) fn pushdown_filters(&self) -> bool {
        self.pushdown_filters
    }

    pub(super) fn pushed_predicate(&self) -> Option<Arc<dyn PhysicalExpr>> {
        self.config.as_ref()?.file_source().exact_filter()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.files.is_empty()
    }

    pub(super) fn total_file_bytes(&self) -> u64 {
        self.files
            .iter()
            .map(|f| f.object_meta.size)
            .fold(0u64, u64::saturating_add)
    }

    pub(super) fn file_schema(&self) -> &SchemaRef {
        self.config
            .as_ref()
            .map_or(&self.schema, |c| c.file_schema())
    }

    /// Approximate projected byte size from Parquet file sizes when footer
    /// row-count statistics are absent (`collect_statistics = false`).
    fn fallback_file_byte_size(&self) -> Precision<usize> {
        if self.is_empty() {
            return Precision::Exact(0);
        }
        let file_bytes = self.total_file_bytes();
        if file_bytes == 0 {
            return Precision::Absent;
        }
        let col_width = |f: &Arc<arrow::datatypes::Field>| match f.data_type() {
            arrow::datatypes::DataType::Utf8
            | arrow::datatypes::DataType::LargeUtf8
            | arrow::datatypes::DataType::Utf8View
            | arrow::datatypes::DataType::Binary
            | arrow::datatypes::DataType::LargeBinary
            | arrow::datatypes::DataType::BinaryView => 4u64,
            arrow::datatypes::DataType::Decimal128(_, _)
            | arrow::datatypes::DataType::Decimal256(_, _) => 2u64,
            _ => 1u64,
        };
        let proj_width: u64 = self
            .schema
            .fields()
            .iter()
            .map(col_width)
            .sum::<u64>()
            .max(1);
        let file_width: u64 = self
            .file_schema()
            .fields()
            .iter()
            .map(col_width)
            .sum::<u64>()
            .max(proj_width);
        let approx = file_bytes.saturating_mul(4).saturating_mul(proj_width) / file_width;
        Precision::Inexact(usize::try_from(approx.max(1)).unwrap_or(usize::MAX))
    }

    /// Return unfiltered base cardinality and per-column upper-bound distinct
    /// domain estimates (aligned with `self.schema`) from Parquet footer
    /// statistics, falling back to `fallback_file_byte_size` when statistics
    /// were not collected.
    pub(super) fn base_cardinality_and_domains(
        &self,
    ) -> (EstimatedCardinality, Vec<Option<usize>>) {
        let num_cols = self.schema.fields().len();
        if self.is_empty() {
            return (EstimatedCardinality::empty(), vec![Some(0); num_cols]);
        }
        let Some(config) = &self.config else {
            return (EstimatedCardinality::empty(), vec![Some(0); num_cols]);
        };
        let Ok(stats) = config.partition_statistics(None) else {
            return (
                EstimatedCardinality {
                    num_rows: Precision::Absent,
                    total_byte_size: self.fallback_file_byte_size(),
                },
                vec![None; num_cols],
            );
        };
        let Some(&rows) = stats.num_rows.get_value() else {
            return (
                EstimatedCardinality {
                    num_rows: Precision::Absent,
                    total_byte_size: self.fallback_file_byte_size(),
                },
                vec![None; num_cols],
            );
        };
        if rows == 0 {
            let zero = if stats.num_rows.is_exact().unwrap_or(false) {
                EstimatedCardinality::empty()
            } else {
                EstimatedCardinality::inexact(0, 0)
            };
            return (zero, vec![Some(0); num_cols]);
        }

        let total_byte_size = if stats.total_byte_size.get_value().is_some() {
            stats.total_byte_size
        } else if stats.column_statistics.len() == num_cols {
            let mut sum = 0usize;
            let mut all_exact = stats.num_rows.is_exact().unwrap_or(false);
            for (field, cs) in self
                .schema
                .fields()
                .iter()
                .zip(stats.column_statistics.iter())
            {
                let floor_bytes = if field.data_type().primitive_width().is_none() {
                    rows.saturating_mul(estimate_field_bytes(field.data_type()) as usize)
                } else {
                    0
                };
                if let Some(&col_bytes) = cs.byte_size.get_value() {
                    // Parquet's `uncompressed_size` for dictionary-encoded
                    // Utf8/Binary columns reflects dictionary page size rather
                    // than unpacked Arrow memory; floor variable-width columns
                    // by `rows * estimate_field_bytes` to avoid undercounting.
                    if col_bytes < floor_bytes {
                        sum = sum.saturating_add(floor_bytes);
                        all_exact = false;
                    } else {
                        sum = sum.saturating_add(col_bytes);
                        all_exact &= cs.byte_size.is_exact().unwrap_or(false);
                    }
                } else {
                    let est = rows
                        .saturating_mul(estimate_field_bytes(field.data_type()) as usize);
                    sum = sum.saturating_add(est);
                    all_exact = false;
                }
            }
            if all_exact {
                Precision::Exact(sum)
            } else {
                Precision::Inexact(sum)
            }
        } else {
            let est: usize = self
                .schema
                .fields()
                .iter()
                .map(|f| {
                    rows.saturating_mul(estimate_field_bytes(f.data_type()) as usize)
                })
                .fold(0usize, usize::saturating_add);
            Precision::Inexact(est)
        };

        let col_domains = if stats.column_statistics.len() == num_cols {
            stats
                .column_statistics
                .iter()
                .map(|cs| {
                    if let Some(&dc) = cs.distinct_count.get_value()
                        && dc > 0
                    {
                        return Some(dc);
                    }
                    if let (Some(min), Some(max)) =
                        (cs.min_value.get_value(), cs.max_value.get_value())
                        && let Some(card) = Interval::try_new(min.clone(), max.clone())
                            .ok()
                            .and_then(|iv| iv.cardinality())
                        && card > 0
                    {
                        return Some(usize::try_from(card).unwrap_or(usize::MAX));
                    }
                    None
                })
                .collect()
        } else {
            vec![None; num_cols]
        };

        (
            EstimatedCardinality {
                num_rows: stats.num_rows,
                total_byte_size,
            },
            col_domains,
        )
    }

    /// Estimate combined filter selectivity of `self.pushed_predicate()` plus
    /// `extra_predicates` over this scan's Parquet footer column statistics,
    /// returning selectivity, tightened per-column distinct domain bounds,
    /// and whether heuristic estimation or unresolved scalar subqueries were
    /// involved.
    pub(super) fn analyze_filter_selectivity(
        &self,
        extra_predicates: &[Arc<dyn PhysicalExpr>],
        default_selectivity: f64,
    ) -> ParquetFilterAnalysis {
        let mut all_conjuncts: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        if let Some(pred) = self.pushed_predicate() {
            all_conjuncts.extend(split_conjunction(&pred).into_iter().cloned());
        }
        let file_schema = self.file_schema();
        for pred in extra_predicates {
            for c in split_conjunction(pred) {
                match reassign_expr_columns(Arc::clone(c), file_schema) {
                    Ok(rebound) => all_conjuncts.push(rebound),
                    Err(_) => all_conjuncts.push(Arc::clone(c)),
                }
            }
        }
        if all_conjuncts.is_empty() {
            return ParquetFilterAnalysis {
                selectivity: 1.0,
                tightened_domains: Vec::new(),
                used_heuristic: false,
                has_scalar_subquery: false,
            };
        }

        let has_scalar_subquery = all_conjuncts.iter().any(|c| {
            c.exists(|e| Ok(e.is::<ScalarSubqueryExpr>()))
                .unwrap_or(false)
        });

        let mut tightened: Vec<(usize, usize)> = Vec::new();
        for c in &all_conjuncts {
            if let Some(name) = extract_const_equality_col_name(c)
                && let Ok(idx) = self.schema.index_of(name)
            {
                tightened.push((idx, 1));
            }
        }

        // Check for literal-false or contradictory equality across all conjuncts first.
        let full_heuristic =
            estimate_conjuncts_selectivity(&all_conjuncts, default_selectivity, None);
        if full_heuristic == 0.0 {
            return ParquetFilterAnalysis {
                selectivity: 0.0,
                tightened_domains: tightened,
                used_heuristic: false,
                has_scalar_subquery,
            };
        }

        let (interval_sel, remaining) =
            self.analyze_interval_selectivity_inclusive(None, extra_predicates);

        let stats = self.config.as_ref().map(|c| c.statistics());
        if let Some(ref s) = stats
            && s.column_statistics.len() == file_schema.fields().len()
        {
            let interval_conjs: Vec<Arc<dyn PhysicalExpr>> = all_conjuncts
                .iter()
                .filter(|c| {
                    let cols = collect_columns(c);
                    !cols.is_empty()
                        && cols.iter().all(|col| {
                            s.column_statistics.get(col.index()).is_some_and(|cs| {
                                cs.min_value.get_value().is_some()
                                    && cs.max_value.get_value().is_some()
                            })
                        })
                        && datafusion_physical_expr::intervals::utils::check_support(
                            c,
                            file_schema,
                        )
                })
                .cloned()
                .collect();
            if !interval_conjs.is_empty()
                && let Ok(ctx) =
                    datafusion_physical_expr::AnalysisContext::try_from_statistics(
                        file_schema,
                        &s.column_statistics,
                    )
                && let Ok(res) = datafusion_physical_expr::analyze(
                    &conjunction(interval_conjs),
                    ctx,
                    file_schema,
                )
            {
                for b in res.boundaries {
                    if let Some(card) =
                        b.interval.as_ref().and_then(|iv| iv.cardinality())
                        && card > 0
                        && let Ok(proj_idx) = self.schema.index_of(b.column.name())
                    {
                        tightened.push((
                            proj_idx,
                            usize::try_from(card).unwrap_or(usize::MAX),
                        ));
                    }
                }
            }
        }

        let mut combined_sel = interval_sel.unwrap_or(1.0);
        let mut final_remaining = Vec::with_capacity(remaining.len());
        for c in remaining {
            if let Some(in_list) = c.downcast_ref::<InListExpr>()
                && let Some(col) = in_list.expr().downcast_ref::<Column>()
            {
                if !in_list.negated()
                    && !in_list.list().is_empty()
                    && let Ok(proj_idx) = self.schema.index_of(col.name())
                {
                    tightened.push((proj_idx, in_list.list().len()));
                }
                if let Some(ref s) = stats
                    && s.column_statistics.len() == file_schema.fields().len()
                    && let Some(cs) = s.column_statistics.get(col.index())
                    && let (Some(min), Some(max)) =
                        (cs.min_value.get_value(), cs.max_value.get_value())
                    && let Some(span) = Interval::try_new(min.clone(), max.clone())
                        .ok()
                        .and_then(|iv| iv.cardinality())
                    && span > 0
                {
                    let k = in_list.list().len().max(1) as f64;
                    let in_sel = (k / (span as f64)).clamp(1e-6, 1.0);
                    let sel = if in_list.negated() {
                        (1.0 - in_sel).clamp(1e-6, 1.0)
                    } else {
                        in_sel
                    };
                    combined_sel *= sel;
                    continue;
                }
            }
            final_remaining.push(c);
        }

        let mut used_heuristic = has_scalar_subquery;
        if !final_remaining.is_empty() {
            let rem_sel = estimate_conjuncts_selectivity(
                &final_remaining,
                default_selectivity,
                None,
            );
            if rem_sel == 0.0 {
                return ParquetFilterAnalysis {
                    selectivity: 0.0,
                    tightened_domains: tightened,
                    used_heuristic: false,
                    has_scalar_subquery,
                };
            }
            if rem_sel < 1.0 {
                used_heuristic = true;
            }
            combined_sel *= rem_sel;
        }
        ParquetFilterAnalysis {
            selectivity: combined_sel.clamp(1e-6, 1.0),
            tightened_domains: tightened,
            used_heuristic,
            has_scalar_subquery,
        }
    }

    /// Return projected scan statistics only when this scan is completely
    /// unfiltered and `collect_statistics` is enabled.
    pub(super) fn exact_statistics(
        &self,
        collect_statistics: bool,
    ) -> Result<Option<Statistics>> {
        if !collect_statistics
            || self.pushed_predicate().is_some()
            || !self.dynamic_join_filters.is_empty()
            || self.dynamic_topn_filter.is_some()
            || self.dynamic_frozen_group_filter.is_some()
        {
            return Ok(None);
        }
        let Some(config) = &self.config else {
            let column_statistics = self
                .schema
                .fields()
                .iter()
                .map(|_| ColumnStatistics {
                    null_count: Precision::Exact(0),
                    max_value: Precision::Absent,
                    min_value: Precision::Absent,
                    sum_value: Precision::Absent,
                    distinct_count: Precision::Exact(0),
                    byte_size: Precision::Exact(0),
                })
                .collect();
            return Ok(Some(Statistics {
                num_rows: Precision::Exact(0),
                total_byte_size: Precision::Exact(0),
                column_statistics,
            }));
        };
        if config.file_source().filter().is_some() {
            return Ok(None);
        }
        let mut stats = (*config.partition_statistics(None)?).clone();
        if stats.num_rows == Precision::Exact(0) {
            for col in &mut stats.column_statistics {
                col.null_count = Precision::Exact(0);
            }
        }
        Ok(Some(stats))
    }

    /// Return Parquet statistics for this scan, fetching cached footer
    /// metadata when `collect_statistics` was disabled during table registration
    /// (bounded to scans with at most 16 files).
    pub(super) async fn effective_statistics(
        &self,
        session: &dyn Session,
    ) -> Option<Statistics> {
        let config = self.config.as_ref()?;
        let stats = config.statistics();
        if stats.num_rows.get_value().is_some() {
            return Some(stats.clone());
        }
        if self.files.is_empty() || self.files.len() > 16 {
            return None;
        }
        let store = session
            .runtime_env()
            .object_store(&config.object_store_url)
            .ok()?;
        let cache = session
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let file_schema = config.file_schema();
        let mut per_file = Vec::with_capacity(self.files.len());
        for file in self.files.iter() {
            let file_stats = DFParquetMetadata::new(&store, &file.object_meta)
                .with_file_metadata_cache(Some(Arc::clone(&cache)))
                .fetch_statistics(file_schema)
                .await
                .ok()?;
            per_file.push(file_stats);
        }
        Statistics::try_merge_iter(per_file.iter(), file_schema).ok()
    }

    /// Compute a reliable exact upper bound on the maximum per-key multiplicity
    /// (join fan-out) for `key_col_names` in this Parquet build scan:
    /// 1. If Parquet statistics report `Precision::Exact(distinct_count == num_rows)`
    ///    on any key column, keys are provably unique (`Some(1)`).
    /// 2. Otherwise, for small dimension builds (`<= 131,072` rows, `<= 16 MiB`,
    ///    `<= 4` files), read ONLY the key column(s) via `DataSourceExec` and
    ///    count exact per-key multiplicities, stopping early if any key exceeds
    ///    `max_allowed`.
    /// 3. Returns `None` if fan-out exceeds `max_allowed` or cannot be reliably
    ///    bounded (never approximates distinct count from integer min/max span).
    pub(super) async fn bound_key_max_multiplicity(
        &self,
        session: &dyn Session,
        stats: &Statistics,
        key_col_names: &[&str],
        max_allowed: usize,
    ) -> Option<usize> {
        const MAX_INSPECT_ROWS: usize = 131_072;
        const MAX_INSPECT_FILE_BYTES: u64 = 16 * 1024 * 1024;
        const MAX_INSPECT_FILES: usize = 4;

        let raw_rows = *stats.num_rows.get_value()?;
        if raw_rows == 0 {
            return Some(0);
        }
        if key_col_names.is_empty() {
            return None;
        }
        let config = self.config.as_ref()?;
        let file_schema = config.file_schema();

        let mut key_col_indices = Vec::with_capacity(key_col_names.len());
        for &name in key_col_names {
            let idx = file_schema.index_of(name).ok()?;
            key_col_indices.push(idx);
        }

        // Fast path: exact Parquet distinct_count == num_rows proves uniqueness.
        if stats.column_statistics.len() == file_schema.fields().len() {
            for &idx in &key_col_indices {
                if stats.column_statistics[idx].distinct_count
                    == Precision::Exact(raw_rows)
                {
                    return Some(1);
                }
            }
        }

        // Exact key-column inspection for small dimension builds (e.g. TPC-H
        // supplier/nation, TPC-DS household_demographics/date_dim).
        if raw_rows > MAX_INSPECT_ROWS
            || self.total_file_bytes() > MAX_INSPECT_FILE_BYTES
            || self.files.is_empty()
            || self.files.len() > MAX_INSPECT_FILES
        {
            return None;
        }

        let parquet_source = ParquetSource::new(Arc::clone(config.file_schema()));
        let key_scan_cfg = FileScanConfigBuilder::new(
            config.object_store_url.clone(),
            Arc::new(parquet_source),
        )
        .with_file_groups(vec![FileGroup::new(self.files.to_vec())])
        .with_projection_indices(Some(key_col_indices.clone()))
        .ok()?
        .build();
        let exec = DataSourceExec::from_data_source(key_scan_cfg);

        let mut max_mult = 0usize;
        let single_i64 = key_col_indices.len() == 1
            && *file_schema.field(key_col_indices[0]).data_type()
                == arrow::datatypes::DataType::Int64;
        let single_i32 = key_col_indices.len() == 1
            && *file_schema.field(key_col_indices[0]).data_type()
                == arrow::datatypes::DataType::Int32;

        let mut i64_counts: HashMap<i64, usize> = if single_i64 {
            HashMap::with_capacity(raw_rows.min(65_536))
        } else {
            HashMap::new()
        };
        let mut i32_counts: HashMap<i32, usize> = if single_i32 {
            HashMap::with_capacity(raw_rows.min(65_536))
        } else {
            HashMap::new()
        };
        let mut row_counts: HashMap<OwnedRow, usize> = HashMap::new();
        let converter = if !single_i64 && !single_i32 {
            let sort_fields: Vec<SortField> = key_col_indices
                .iter()
                .map(|&idx| SortField::new(file_schema.field(idx).data_type().clone()))
                .collect();
            Some(RowConverter::new(sort_fields).ok()?)
        } else {
            None
        };

        let mut stream = exec.execute(0, session.task_ctx()).ok()?;
        while let Some(batch) = stream.next().await {
            let batch = batch.ok()?;
            if batch.num_rows() == 0 {
                continue;
            }
            if single_i64 {
                let arr = batch.column(0).as_any().downcast_ref::<Int64Array>()?;
                for i in 0..arr.len() {
                    if arr.is_null(i) {
                        continue;
                    }
                    let c = i64_counts.entry(arr.value(i)).or_insert(0);
                    *c += 1;
                    if *c > max_mult {
                        max_mult = *c;
                        if max_mult > max_allowed {
                            return None;
                        }
                    }
                }
            } else if single_i32 {
                let arr = batch.column(0).as_any().downcast_ref::<Int32Array>()?;
                for i in 0..arr.len() {
                    if arr.is_null(i) {
                        continue;
                    }
                    let c = i32_counts.entry(arr.value(i)).or_insert(0);
                    *c += 1;
                    if *c > max_mult {
                        max_mult = *c;
                        if max_mult > max_allowed {
                            return None;
                        }
                    }
                }
            } else {
                let conv = converter.as_ref()?;
                let rows = conv.convert_columns(batch.columns()).ok()?;
                for row in rows.iter() {
                    let c = row_counts.entry(row.owned()).or_insert(0);
                    *c += 1;
                    if *c > max_mult {
                        max_mult = *c;
                        if max_mult > max_allowed {
                            return None;
                        }
                    }
                }
            }
        }
        Some(max_mult.max(1))
    }

    /// Estimate selectivity of interval-analyzable conjuncts over this scan's
    /// Parquet footer column statistics (`min`/`max`), returning
    /// `(interval_selectivity, remaining_non_interval_conjuncts)`.
    ///
    /// Conjuncts whose referenced columns lack min/max statistics or are not
    /// supported by interval analysis (e.g. `Utf8` equality, `LIKE`, `IN`) are
    /// returned in `remaining_non_interval_conjuncts` so heuristic selectivity
    /// (`pipeline_filter_shift`) still accounts for them.
    pub(super) fn analyze_interval_selectivity(
        &self,
        extra_predicates: &[Arc<dyn PhysicalExpr>],
    ) -> (Option<f64>, Vec<Arc<dyn PhysicalExpr>>) {
        self.analyze_interval_selectivity_inner(None, extra_predicates, false)
    }

    /// Variant of [`Self::analyze_interval_selectivity`] that accepts explicit
    /// `stats_override` (e.g. fetched footer metadata) and returns `Some(1.0)`
    /// when statistics prove a predicate passes all rows (e.g. `ss_amt > 0` on
    /// strictly positive data).
    pub(super) fn analyze_interval_selectivity_inclusive(
        &self,
        stats_override: Option<&Statistics>,
        extra_predicates: &[Arc<dyn PhysicalExpr>],
    ) -> (Option<f64>, Vec<Arc<dyn PhysicalExpr>>) {
        self.analyze_interval_selectivity_inner(stats_override, extra_predicates, true)
    }

    fn analyze_interval_selectivity_inner(
        &self,
        stats_override: Option<&Statistics>,
        extra_predicates: &[Arc<dyn PhysicalExpr>],
        allow_one: bool,
    ) -> (Option<f64>, Vec<Arc<dyn PhysicalExpr>>) {
        let mut all_conjuncts: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        if let Some(pred) = self.pushed_predicate() {
            all_conjuncts.extend(split_conjunction(&pred).into_iter().cloned());
        }
        let Some(config) = &self.config else {
            all_conjuncts.extend(
                extra_predicates
                    .iter()
                    .flat_map(|p| split_conjunction(p).into_iter().cloned()),
            );
            return (None, all_conjuncts);
        };
        let file_schema = config.file_schema();
        for pred in extra_predicates {
            for c in split_conjunction(pred) {
                match reassign_expr_columns(Arc::clone(c), file_schema) {
                    Ok(rebound) => all_conjuncts.push(rebound),
                    Err(_) => all_conjuncts.push(Arc::clone(c)),
                }
            }
        }
        if all_conjuncts.is_empty() {
            return (None, all_conjuncts);
        }
        let owned_stats;
        let stats = match stats_override {
            Some(s) => s,
            None => {
                owned_stats = config.statistics();
                &owned_stats
            }
        };
        if stats.column_statistics.len() != file_schema.fields().len() {
            return (None, all_conjuncts);
        }
        let mut interval_conjuncts = Vec::new();
        let mut other_conjuncts = Vec::new();
        let is_interval_supported = |expr: &Arc<dyn PhysicalExpr>| -> bool {
            let cols = collect_columns(expr);
            let cols_have_bounds = !cols.is_empty()
                && cols.iter().all(|col| {
                    stats.column_statistics.get(col.index()).is_some_and(|cs| {
                        cs.min_value.get_value().is_some()
                            && cs.max_value.get_value().is_some()
                    })
                });
            let is_non_int_equality = allow_one
                && expr.downcast_ref::<BinaryExpr>().is_some_and(|bin| {
                    *bin.op() == ExprOperator::Eq
                        && cols.iter().any(|col| {
                            file_schema.fields().get(col.index()).is_some_and(|f| {
                                !f.data_type().is_integer()
                                    && !matches!(
                                        f.data_type(),
                                        arrow::datatypes::DataType::Date32
                                            | arrow::datatypes::DataType::Date64
                                    )
                            })
                        })
                });
            !is_non_int_equality
                && cols_have_bounds
                && datafusion_physical_expr::intervals::utils::check_support(
                    expr,
                    file_schema,
                )
        };
        for c in &all_conjuncts {
            if is_interval_supported(c) {
                interval_conjuncts.push(Arc::clone(c));
            } else {
                other_conjuncts.push(Arc::clone(c));
            }
        }
        let mut combined_sel: Option<f64> = None;
        if !interval_conjuncts.is_empty() {
            let sel = datafusion_physical_expr::AnalysisContext::try_from_statistics(
                file_schema,
                &stats.column_statistics,
            )
            .ok()
            .and_then(|ctx| {
                datafusion_physical_expr::analyze(
                    &conjunction(interval_conjuncts),
                    ctx,
                    file_schema,
                )
                .ok()
            })
            .and_then(|res| res.selectivity)
            .filter(|sel| sel.is_finite() && (0.0..=1.0).contains(sel));
            if let Some(s) = sel {
                combined_sel = Some(s.clamp(1e-6, 1.0));
            }
        }

        // Also analyze top-level OR disjunctions whose branches are each
        // interval-supported (e.g. `d_year = 2001 OR d_year = 2002`) by summing
        // branch interval selectivities (clamped to 1.0).
        let mut remaining = Vec::with_capacity(other_conjuncts.len());
        for c in other_conjuncts {
            let mut or_branches = Vec::new();
            flatten_physical_or(&c, &mut or_branches);
            if or_branches.len() >= 2
                && or_branches.len() <= 32
                && or_branches.iter().all(|b| {
                    let b_conjs = split_conjunction(b);
                    !b_conjs.is_empty()
                        && b_conjs.iter().all(|bc| is_interval_supported(bc))
                })
            {
                let mut sum_sel = 0.0_f64;
                let mut all_ok = true;
                for b in &or_branches {
                    let b_sel =
                        datafusion_physical_expr::AnalysisContext::try_from_statistics(
                            file_schema,
                            &stats.column_statistics,
                        )
                        .ok()
                        .and_then(|ctx| {
                            datafusion_physical_expr::analyze(b, ctx, file_schema).ok()
                        })
                        .and_then(|res| res.selectivity)
                        .filter(|s| s.is_finite() && (0.0..=1.0).contains(s));
                    if let Some(s) = b_sel {
                        sum_sel += s;
                    } else {
                        all_ok = false;
                        break;
                    }
                }
                if all_ok {
                    let or_sel = sum_sel.clamp(1e-6, 1.0);
                    combined_sel = Some(combined_sel.unwrap_or(1.0) * or_sel);
                    continue;
                }
            }
            remaining.push(c);
        }

        match combined_sel {
            Some(sel) if allow_one || sel < 1.0 => {
                (Some(sel.clamp(1e-6, 1.0)), remaining)
            }
            _ => (None, all_conjuncts),
        }
    }

    /// Estimate `(total_rows, per_predicate_surviving_rg_rows)` using cached
    /// Parquet footer metadata and row-group statistics pruning. Returns `None`
    /// if metadata is unavailable or the scan spans more than 16 files.
    pub(super) async fn estimate_pruned_row_group_rows(
        &self,
        session: &dyn Session,
        predicates: &[Option<Arc<dyn PhysicalExpr>>],
    ) -> Option<(usize, Vec<usize>)> {
        let config = self.config.as_ref()?;
        if self.files.is_empty() || self.files.len() > 16 {
            return None;
        }
        let store = session
            .runtime_env()
            .object_store(&config.object_store_url)
            .ok()?;
        let cache = session
            .runtime_env()
            .cache_manager
            .get_file_metadata_cache();
        let file_schema = config.file_schema();

        let pruning_preds: Vec<Option<PruningPredicate>> = predicates
            .iter()
            .map(|p| {
                let expr = p.as_ref()?;
                let rebound =
                    reassign_expr_columns(Arc::clone(expr), file_schema).ok()?;
                let pp = PruningPredicateBuilder::new()
                    .with_file_schema(Arc::clone(file_schema))
                    .try_build(rebound)
                    .ok()?;
                (!pp.always_true()).then_some(pp)
            })
            .collect();

        let dummy_metrics = ExecutionPlanMetricsSet::new();
        let file_metrics = ParquetFileMetrics::new(0, "cse_rg_est", &dummy_metrics);

        let mut total_rows = 0usize;
        let mut surviving = vec![0usize; predicates.len()];
        for file in self.files.iter() {
            let metadata = DFParquetMetadata::new(&store, &file.object_meta)
                .with_file_metadata_cache(Some(Arc::clone(&cache)))
                .fetch_metadata()
                .await
                .ok()?;
            let rgs = metadata.row_groups();
            let file_rows: usize = rgs.iter().map(|rg| rg.num_rows() as usize).sum();
            total_rows = total_rows.saturating_add(file_rows);
            for (idx, pp_opt) in pruning_preds.iter().enumerate() {
                let Some(pp) = pp_opt else {
                    surviving[idx] = surviving[idx].saturating_add(file_rows);
                    continue;
                };
                let mut filter =
                    RowGroupAccessPlanFilter::new(ParquetAccessPlan::new_all(rgs.len()));
                filter.prune_by_statistics_with_metadata(
                    file_schema.as_ref(),
                    metadata.as_ref(),
                    pp,
                    &file_metrics,
                );
                let plan = filter.build();
                let mut kept_rows = 0usize;
                for rg_idx in plan.row_group_indexes() {
                    kept_rows = kept_rows.saturating_add(rgs[rg_idx].num_rows() as usize);
                }
                surviving[idx] = surviving[idx].saturating_add(kept_rows);
            }
        }
        Some((total_rows, surviving))
    }

    fn has_selective_dynamic_bloom(
        &self,
        parquet: &ParquetSource,
        published_filters: &HashMap<usize, Arc<DynamicJoinFilterData>>,
    ) -> bool {
        let Some(config) = &self.config else {
            return false;
        };
        // Only skip BulkDecode A/B probing when RowFilter actually has at least
        // one non-predicate payload column to skip (when every projected column
        // is already read by predicates, e.g. Q21's l1 scan, single-phase
        // BulkDecode can beat multi-phase RowFilter).
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        let has_non_pred_payload = self
            .schema
            .fields()
            .iter()
            .any(|f| !pred_cols.contains(f.name()));
        if !has_non_pred_payload {
            return false;
        }
        let file_schema = config.file_schema();
        let stats = config.statistics();
        if stats.column_statistics.len() != file_schema.fields().len() {
            return false;
        }
        for binding in &self.dynamic_join_filters {
            if !binding.all_keys_bound || binding.probe_key_exprs.len() != 1 {
                continue;
            }
            let Some(filter_data) = published_filters.get(&binding.filter_id) else {
                continue;
            };
            if filter_data.build_entries == 0
                || filter_data.null_equality != NullEquality::NullEqualsNothing
                || !matches!(
                    filter_data.membership,
                    JoinMembershipFilter::Bloom(_) | JoinMembershipFilter::InList(_)
                )
            {
                continue;
            }
            let Some(col) = binding.probe_key_exprs[0]
                .as_ref()
                .and_then(|e| e.downcast_ref::<Column>())
            else {
                continue;
            };
            let Ok(file_idx) = file_schema.index_of(col.name()) else {
                continue;
            };
            let cs = &stats.column_statistics[file_idx];
            let Some(span) =
                scalar_integer_span(cs.min_value.get_value(), cs.max_value.get_value())
            else {
                continue;
            };
            if span >= 100.0 && (filter_data.build_entries as f64 / span) <= 0.05 {
                return true;
            }
        }
        false
    }

    /// Returns `true` when a dynamic-only scan over fixed-width columns probes
    /// small build table(s) (`<= 16,384` entries, e.g. L1/L2 `ArrayMap` /
    /// `SingleHashTable`) whose domain selectivity (`> 2%`) is too dense for
    /// Parquet `RowSelection` to skip compressed pages (e.g. TPC-H Q11
    /// `partsupp`). In this regime, contiguous `BulkDecode` directly into
    /// `HashJoinProbe` avoids two-phase I/O, Bloom evaluation, and fragmented
    /// `RowSelection` decoding.
    fn should_force_bulk_dynamic_small_build(
        &self,
        parquet: &ParquetSource,
        published_filters: &HashMap<usize, Arc<DynamicJoinFilterData>>,
    ) -> bool {
        let Some(config) = &self.config else {
            return false;
        };
        if self
            .bulk_scan_plan
            .as_ref()
            .is_some_and(|p| !p.pushed_static_preds.is_empty())
        {
            return false;
        }
        if !self
            .schema
            .fields()
            .iter()
            .all(|f| fixed_type_byte_width(f.data_type()).is_some())
        {
            return false;
        }
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        let has_non_pred_payload = self
            .schema
            .fields()
            .iter()
            .any(|f| !pred_cols.contains(f.name()));
        if !has_non_pred_payload {
            return false;
        }
        let file_schema = config.file_schema();
        let stats = config.statistics();
        if stats.column_statistics.len() != file_schema.fields().len() {
            return false;
        }
        let mut saw_binding = false;
        for binding in &self.dynamic_join_filters {
            let Some(filter_data) = published_filters.get(&binding.filter_id) else {
                continue;
            };
            if !binding.all_keys_bound
                || binding.probe_key_exprs.len() != 1
                || filter_data.build_entries == 0
                || filter_data.build_entries > 16_384
                || filter_data.null_equality != NullEquality::NullEqualsNothing
                || !matches!(
                    filter_data.membership,
                    JoinMembershipFilter::Bloom(_) | JoinMembershipFilter::InList(_)
                )
            {
                return false;
            }
            let Some(col) = binding.probe_key_exprs[0]
                .as_ref()
                .and_then(|e| e.downcast_ref::<Column>())
            else {
                return false;
            };
            let Ok(file_idx) = file_schema.index_of(col.name()) else {
                return false;
            };
            let cs = &stats.column_statistics[file_idx];
            let Some(span) =
                scalar_integer_span(cs.min_value.get_value(), cs.max_value.get_value())
            else {
                return false;
            };
            if span < 100.0 || (filter_data.build_entries as f64 / span) <= 0.02 {
                return false;
            }
            saw_binding = true;
        }
        saw_binding
    }

    /// Returns `true` when every projected column is fixed-width and already
    /// referenced by pushed predicates (`non_pred_payload_cols == 0`), and
    /// every pushed dynamic join filter is a flat-int Bloom filter whose build
    /// table has an L2-resident `RegisterBloom64` prefilter (`16,384 < rows <=
    /// 524,288`, e.g. TPC-H Q4 `lineitem` and Q22 `orders`). In this regime,
    /// `RowFilter` cannot skip any non-predicate column, while `BulkDecode` +
    /// fused in-join `RegisterBloom64` avoids multi-phase I/O, `BooleanArray`
    /// allocation, and `RowSelection` decode overhead.
    fn should_force_bulk_dynamic_all_pred_radix(
        &self,
        parquet: &ParquetSource,
        published_filters: &HashMap<usize, Arc<DynamicJoinFilterData>>,
    ) -> bool {
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        if !self
            .schema
            .fields()
            .iter()
            .all(|f| fixed_type_byte_width(f.data_type()).is_some())
        {
            return false;
        }
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        let has_non_pred_payload = self
            .schema
            .fields()
            .iter()
            .any(|f| !pred_cols.contains(f.name()));
        if has_non_pred_payload {
            return false;
        }
        let mut saw_binding = false;
        for binding in &self.dynamic_join_filters {
            let Some(filter_data) = published_filters.get(&binding.filter_id) else {
                continue;
            };
            let flat_int_key = matches!(
                filter_data.key_kind,
                KeyKind::Int32
                    | KeyKind::Int64
                    | KeyKind::UInt32
                    | KeyKind::UInt64
                    | KeyKind::Int32Pair
                    | KeyKind::Int64Pair
            );
            if !flat_int_key
                || filter_data.null_equality != NullEquality::NullEqualsNothing
                || !matches!(filter_data.membership, JoinMembershipFilter::Bloom(_))
                || filter_data.build_entries <= RADIX_JOIN_THRESHOLD_ROWS
                || filter_data.build_entries > MAX_REGISTER_BLOOM_ROWS
            {
                return false;
            }
            saw_binding = true;
        }
        saw_binding
    }

    /// Returns `true` for a static-only scan where multi-column predicates
    /// already decode >= 75% of the projected row width and every remaining
    /// non-predicate payload column is narrow fixed-width (e.g. TPC-H Q16
    /// `part`, where `p_brand`/`p_type`/`p_size` are predicate columns and only
    /// 8-byte `p_partkey` is skipped by `RowFilter`).
    fn should_force_bulk_narrow_static_payload(&self, parquet: &ParquetSource) -> bool {
        if self.bulk_scan_plan.is_none() {
            return false;
        }
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        if pred_cols.len() < 2 || expr_contains_equality(&pred) {
            return false;
        }
        let mut pred_weight = 0usize;
        let mut non_pred_weight = 0usize;
        let mut non_pred_cols = 0usize;
        for field in self.schema.fields() {
            let dt = field.data_type();
            if pred_cols.contains(field.name()) {
                pred_weight = pred_weight.saturating_add(estimated_col_weight(dt));
            } else {
                let Some(w) = fixed_type_byte_width(dt) else {
                    return false;
                };
                non_pred_weight = non_pred_weight.saturating_add(w);
                non_pred_cols += 1;
            }
        }
        non_pred_cols > 0 && non_pred_weight.saturating_mul(3) < pred_weight
    }

    /// Returns `true` when this Parquet scan reads a single small file
    /// (`<= 8 MiB` compressed and a known row count `<= 131,072`), typically a
    /// 1-row-group dimension table (`supplier`, `nation`, `region`). When row
    /// statistics are absent (e.g. `collect_statistics = false`), returns
    /// `false` so builds stay on `max_workers` and sequential scheduling.
    pub(super) fn is_small_single_file_build(&self) -> bool {
        if self.files.len() != 1 {
            return false;
        }
        let total_bytes: u64 = self.files.iter().map(|f| f.object_meta.size).sum();
        if total_bytes > 8 * 1024 * 1024 {
            return false;
        }
        self.config
            .as_ref()
            .and_then(|c| c.statistics().num_rows.get_value().copied())
            .is_some_and(|rows| rows <= 131_072)
    }

    pub(super) fn effective_build_workers(
        &self,
        max_workers: NonZeroUsize,
    ) -> NonZeroUsize {
        if self.files.is_empty() || self.is_small_single_file_build() {
            NonZeroUsize::MIN
        } else {
            max_workers
        }
    }

    fn should_prefer_rf_wave1(&self, parquet: &ParquetSource) -> bool {
        if self.bulk_scan_plan.is_none() {
            return false;
        }
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        if pred_cols.len() != 1 {
            return false;
        }
        let non_pred_payload_cols = self
            .schema
            .fields()
            .iter()
            .filter(|f| !pred_cols.contains(f.name()))
            .count();
        if non_pred_payload_cols < 2 {
            return false;
        }
        let (interval_sel, remaining) = self.analyze_interval_selectivity(&[]);
        remaining.is_empty() && interval_sel.is_some_and(|sel| sel <= 0.02)
    }

    fn has_wide_non_pred_payload(&self, parquet: &ParquetSource) -> bool {
        let Some(pred) = parquet.exact_filter() else {
            return false;
        };
        let pred_cols: HashSet<String> = collect_columns(&pred)
            .into_iter()
            .map(|c| c.name().to_owned())
            .collect();
        if pred_cols.is_empty() {
            return false;
        }
        let non_pred_cols = self
            .schema
            .fields()
            .iter()
            .filter(|f| !pred_cols.contains(f.name()))
            .count();
        non_pred_cols >= WIDE_NON_PRED_COL_THRESHOLD
            && non_pred_cols >= pred_cols.len().saturating_mul(2)
    }

    pub(super) fn apply_expressions(
        &self,
        f: &mut dyn FnMut(&Arc<dyn PhysicalExpr>) -> Result<TreeNodeRecursion>,
    ) -> Result<TreeNodeRecursion> {
        match &self.config {
            Some(config) => config.apply_expressions(f),
            None => Ok(TreeNodeRecursion::Continue),
        }
    }

    pub(super) fn add_dynamic_join_filter(&mut self, binding: JoinFilterBinding) {
        if self.config.is_some() && !self.files.is_empty() {
            self.dynamic_join_filters.push(binding);
        }
    }

    pub(super) fn dynamic_join_filters(&self) -> &[JoinFilterBinding] {
        &self.dynamic_join_filters
    }

    pub(super) fn set_dynamic_topn_filter(&mut self, binding: TopNFilterBinding) {
        if self.config.is_some() && !self.files.is_empty() {
            self.dynamic_topn_filter = Some(Box::new(binding));
        }
    }

    pub(super) fn dynamic_topn_filter(&self) -> Option<&TopNFilterBinding> {
        self.dynamic_topn_filter.as_deref()
    }

    pub(super) fn set_dynamic_frozen_group_filter(
        &mut self,
        binding: FrozenGroupFilterBinding,
    ) {
        if self.config.is_some() && !self.files.is_empty() {
            self.dynamic_frozen_group_filter = Some(Box::new(binding));
        }
    }

    pub(super) fn dynamic_frozen_group_filter(
        &self,
    ) -> Option<&FrozenGroupFilterBinding> {
        self.dynamic_frozen_group_filter.as_deref()
    }

    #[expect(clippy::too_many_arguments)]
    pub(super) fn start(
        &self,
        context: &TaskContext,
        tasks: &mut JoinSet<Result<WorkerState>>,
        workers: NonZeroUsize,
        measurement: Option<&Arc<RunMetrics>>,
        published_filters: &HashMap<usize, Arc<DynamicJoinFilterData>>,
        keep_dynamic_preds_in_bulk: bool,
        dynamic_topn_threshold: Option<Arc<SharedTopNThreshold>>,
        dynamic_frozen_group_filter: Option<Arc<DynamicFilterPhysicalExpr>>,
        limited_distinct_seed: Option<Arc<SharedLimitedDistinct>>,
    ) -> Result<ReadyReaders> {
        let read_ahead = workers.get().min(MAX_READ_AHEAD);
        let claimed_counter =
            MetricBuilder::new(&self.metrics).counter("parquet_morsels_claimed", 0);
        let Some(base_config) = &self.config else {
            let (_, _, ready) =
                ready::channel(read_ahead, measurement.cloned(), claimed_counter, None);
            return Ok(ready);
        };

        let mut runtime_config_owned: Option<FileScanConfig> = None;
        let mut pushed_dynamic_preds: Vec<Arc<dyn PhysicalExpr>> = Vec::new();
        if !self.dynamic_join_filters.is_empty() && !published_filters.is_empty() {
            let mut dynamic_preds = Vec::new();
            for binding in &self.dynamic_join_filters {
                let Some(filter_data) = published_filters.get(&binding.filter_id) else {
                    continue;
                };
                match binding.build_predicates(
                    filter_data,
                    self.pushdown_filters,
                    &self.schema,
                )? {
                    BoundJoinPredicates::ShortCircuitEmpty => {
                        MetricBuilder::new(&self.metrics)
                            .counter("join_dynamic_filter_short_circuits", 0)
                            .add(1);
                        let (_, _, ready) = ready::channel(
                            read_ahead,
                            measurement.cloned(),
                            claimed_counter,
                            None,
                        );
                        return Ok(ready);
                    }
                    BoundJoinPredicates::Predicates(preds) => {
                        dynamic_preds.extend(preds);
                    }
                }
            }
            if !dynamic_preds.is_empty() {
                let mut runtime_opts =
                    context.session_config().options().as_ref().clone();
                runtime_opts.execution.parquet.pushdown_filters = self.pushdown_filters;
                let pushed_count = dynamic_preds.len();
                let update = base_config
                    .try_pushdown_filters(dynamic_preds.clone(), &runtime_opts)?;
                if let Some(updated) = update.updated_node {
                    let updated_cfg = updated
                        .downcast_ref::<FileScanConfig>()
                        .ok_or_else(|| {
                            internal_datafusion_err!(
                                "Expected FileScanConfig from dynamic join filter pushdown"
                            )
                        })?
                        .clone();
                    MetricBuilder::new(&self.metrics)
                        .counter("join_dynamic_filters_pushed", 0)
                        .add(pushed_count);
                    if self.pushdown_filters {
                        for (pred, pushed) in
                            dynamic_preds.into_iter().zip(update.filters)
                        {
                            if matches!(pushed, PushedDown::Yes) {
                                pushed_dynamic_preds.push(pred);
                            }
                        }
                    }
                    runtime_config_owned = Some(updated_cfg);
                }
            }
        }
        let pushed_dynamic_filter = !pushed_dynamic_preds.is_empty();
        let mut has_dynamic_topn_filter = false;
        let mut reordered_files: Option<Vec<PartitionedFile>> = None;
        if let (Some(threshold), Some(binding)) =
            (dynamic_topn_threshold.as_ref(), &self.dynamic_topn_filter)
        {
            let topn_expr = threshold.dynamic_filter();
            let mut runtime_opts = context.session_config().options().as_ref().clone();
            runtime_opts.execution.parquet.pushdown_filters = self.pushdown_filters;
            let current_cfg = runtime_config_owned.as_ref().unwrap_or(base_config);
            let update =
                current_cfg.try_pushdown_filters(vec![topn_expr], &runtime_opts)?;
            if let Some(updated) = update.updated_node {
                let mut updated_cfg = updated
                    .downcast_ref::<FileScanConfig>()
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Expected FileScanConfig from dynamic TopN filter pushdown"
                        )
                    })?
                    .clone();
                has_dynamic_topn_filter = true;
                MetricBuilder::new(&self.metrics)
                    .counter("topn_dynamic_filters_pushed", 0)
                    .add(1);
                if let SortOrderPushdownResult::Inexact { inner } =
                    updated_cfg.try_pushdown_sort(binding.reorder_ordering.as_ref())?
                    && let Some(sorted_cfg) = inner.downcast_ref::<FileScanConfig>()
                {
                    updated_cfg = sorted_cfg.clone();
                }
                if let Some(pq_src) =
                    updated_cfg.file_source().downcast_ref::<ParquetSource>()
                {
                    reordered_files = Some(pq_src.reorder_files(self.files.to_vec()));
                }
                runtime_config_owned = Some(updated_cfg);
            }
        }
        let mut has_dynamic_frozen_group_filter = false;
        let mut frozen_filter_rf_enabled = false;
        if let Some(frozen_expr) = dynamic_frozen_group_filter {
            // Only pay RowFilter overhead for the frozen IN hint when there is
            // a variable-length or wide non-predicate payload column to skip
            // (e.g. `SearchPhrase` in q17). For single-column or narrow
            // fixed-width scans (e.g. `RegionID` + `ResolutionWidth`), keep
            // `pushdown_filters = false` so RowGroupPruner still prunes while
            // decoding stays on the fast plain BulkDecode path.
            let frozen_filter_benefits_rf =
                self.dynamic_frozen_group_filter.as_ref().is_some_and(|b| {
                    let pred_name = b.scan_column.name();
                    let mut non_pred_cols = 0usize;
                    let mut has_varlen = false;
                    let mut fixed_bytes = 0usize;
                    for field in self.schema.fields() {
                        if field.name() == pred_name {
                            continue;
                        }
                        non_pred_cols += 1;
                        match fixed_type_byte_width(field.data_type()) {
                            Some(w) => fixed_bytes += w,
                            None => has_varlen = true,
                        }
                    }
                    has_varlen || non_pred_cols >= 4 || fixed_bytes > 16
                });
            let enable_rf = self.pushdown_filters
                && (self.bulk_scan_plan.is_some() || frozen_filter_benefits_rf);
            let mut runtime_opts = context.session_config().options().as_ref().clone();
            runtime_opts.execution.parquet.pushdown_filters = enable_rf;
            let current_cfg = runtime_config_owned.as_ref().unwrap_or(base_config);
            let update = current_cfg.try_pushdown_filters(
                vec![frozen_expr as Arc<dyn PhysicalExpr>],
                &runtime_opts,
            )?;
            if let Some(updated) = update.updated_node {
                let updated_cfg = updated
                    .downcast_ref::<FileScanConfig>()
                    .ok_or_else(|| {
                        internal_datafusion_err!(
                            "Expected FileScanConfig from dynamic frozen-group filter pushdown"
                        )
                    })?
                    .clone();
                has_dynamic_frozen_group_filter = true;
                frozen_filter_rf_enabled = enable_rf;
                MetricBuilder::new(&self.metrics)
                    .counter("frozen_group_dynamic_filters_pushed", 0)
                    .add(1);
                runtime_config_owned = Some(updated_cfg);
            }
        }
        let config = runtime_config_owned.as_ref().unwrap_or(base_config);
        let parquet = config
            .file_source()
            .downcast_ref::<ParquetSource>()
            .ok_or_else(|| {
                internal_datafusion_err!("Expected the admitted ParquetSource")
            })?;
        let has_pushed_filter = parquet.exact_filter().is_some();
        let can_adapt = has_pushed_filter
            && self.pushdown_filters
            && (self.bulk_scan_plan.is_some()
                || pushed_dynamic_filter
                || frozen_filter_rf_enabled);

        let row_filter_skip = if self.pushdown_filters && !pushed_dynamic_preds.is_empty()
        {
            let static_preds = self
                .bulk_scan_plan
                .as_ref()
                .map(|plan| plan.pushed_static_preds.as_slice())
                .unwrap_or(&[]);
            build_redundant_dynamic_range_skip(&pushed_dynamic_preds, static_preds)
        } else {
            None
        };

        let bulk_filter_plan = if can_adapt {
            let bulk_schema = self.bulk_scan_plan.as_ref().map_or_else(
                || Arc::clone(&self.schema),
                |plan| Arc::clone(&plan.bulk_schema),
            );
            let bulk_to_output = self
                .bulk_scan_plan
                .as_ref()
                .and_then(|plan| plan.bulk_to_output.clone());
            let mut bulk_preds: Vec<Arc<dyn PhysicalExpr>> = self
                .bulk_scan_plan
                .as_ref()
                .map(|plan| plan.pushed_static_preds.clone())
                .unwrap_or_default();
            if keep_dynamic_preds_in_bulk {
                for dyn_pred in pushed_dynamic_preds {
                    let remapped = if let Some(cols) = &bulk_to_output {
                        dyn_pred
                            .transform_up(|node| {
                                if let Some(col) = node.downcast_ref::<Column>() {
                                    let bulk_idx = cols[col.index()];
                                    return Ok(Transformed::yes(Arc::new(Column::new(
                                        bulk_schema.field(bulk_idx).name(),
                                        bulk_idx,
                                    ))));
                                }
                                Ok(Transformed::no(node))
                            })?
                            .data
                    } else {
                        dyn_pred
                    };
                    bulk_preds.push(remapped);
                }
            }
            let compiled_filter = (!bulk_preds.is_empty())
                .then(|| CompiledFilter::try_new(conjunction(bulk_preds), &bulk_schema))
                .transpose()?;
            Some(Arc::new(BulkFilterPlan {
                compiled_filter,
                bulk_to_output,
                output_schema: Arc::clone(&self.schema),
            }))
        } else {
            None
        };

        let prefer_rf_wave1 =
            can_adapt && !pushed_dynamic_filter && self.should_prefer_rf_wave1(parquet);
        let wide_non_pred_payload = can_adapt && self.has_wide_non_pred_payload(parquet);

        let mut adaptive_cfg_opt = can_adapt.then(|| {
            context
                .session_config()
                .get_extension::<AdaptiveRowFilterConfig>()
                .map(|c| (*c).clone())
                .unwrap_or_default()
        });
        if let Some(cfg) = adaptive_cfg_opt.as_mut()
            && cfg.mode == AdaptiveRowFilterMode::Adaptive
            && cfg.test_mode_costs_ns_per_row.is_none()
        {
            let force_bulk_dynamic = pushed_dynamic_filter
                && (self
                    .should_force_bulk_dynamic_small_build(parquet, published_filters)
                    || self.should_force_bulk_dynamic_all_pred_radix(
                        parquet,
                        published_filters,
                    ));
            let force_bulk_static = !pushed_dynamic_filter
                && !has_dynamic_topn_filter
                && !has_dynamic_frozen_group_filter
                && !prefer_rf_wave1
                && !wide_non_pred_payload
                && self.should_force_bulk_narrow_static_payload(parquet);
            if force_bulk_dynamic || force_bulk_static {
                cfg.mode = AdaptiveRowFilterMode::ForceBulk;
            }
        }
        let is_force_bulk = adaptive_cfg_opt
            .as_ref()
            .is_some_and(|c| c.mode == AdaptiveRowFilterMode::ForceBulk);
        let topn_has_non_pred_payload = has_dynamic_topn_filter
            && self.dynamic_topn_filter.as_ref().is_some_and(|binding| {
                let mut filter_cols: HashSet<String> = parquet
                    .exact_filter()
                    .map(|pred| {
                        collect_columns(&pred)
                            .into_iter()
                            .map(|c| c.name().to_owned())
                            .collect()
                    })
                    .unwrap_or_default();
                for key in &binding.keys {
                    filter_cols.insert(key.scan_column.name().to_owned());
                }
                self.schema
                    .fields()
                    .iter()
                    .any(|f| !filter_cols.contains(f.name()))
            });
        let skip_bulk_probe = can_adapt
            && !is_force_bulk
            && (wide_non_pred_payload
                || topn_has_non_pred_payload
                || frozen_filter_rf_enabled
                || (pushed_dynamic_filter
                    && self.has_selective_dynamic_bloom(parquet, published_filters)));

        let ready_capacity = if has_pushed_filter
            && !is_force_bulk
            && (pushed_dynamic_filter || prefer_rf_wave1)
        {
            read_ahead.saturating_mul(2).min(MAX_READ_AHEAD)
        } else {
            read_ahead
        };
        let (publish, phase2, ready) = ready::channel(
            ready_capacity,
            measurement.cloned(),
            claimed_counter,
            bulk_filter_plan,
        );

        let adaptive_ctx = adaptive_cfg_opt.map(|adaptive_cfg| {
            let bulk_proj = self.bulk_scan_plan.as_ref().and_then(|plan| {
                plan.bulk_projection
                    .as_ref()
                    .map(|proj| (proj.clone(), Arc::clone(&plan.bulk_schema)))
            });
            let mut ctx = AdaptiveRowFilterContext::new(
                adaptive_cfg,
                self.files.len(),
                pushed_dynamic_filter,
                bulk_proj,
                Some(Arc::new(adaptive_filter::analyze_conjunct)),
                &self.metrics,
            )
            .with_prefer_rf_wave1(prefer_rf_wave1)
            .with_skip_bulk_probe(skip_bulk_probe);
            if let Some(skip) = row_filter_skip {
                ctx = ctx.with_row_filter_skip(skip);
            }
            Arc::new(ctx)
        });
        let scan_files = reordered_files
            .map(Arc::from)
            .unwrap_or_else(|| Arc::clone(&self.files));
        let has_custom_reader_factory = parquet
            .parquet_file_reader_factory()
            .is_some_and(|factory| {
                !factory.is::<DefaultParquetFileReaderFactory>()
                    && !factory.is::<CachedParquetFileReaderFactory>()
            });
        // Intra-RG splitting holds `FrontierGuard` and split buffer leases
        // inside the file continuation planner across slices; never block a
        // seed lane on `seed_gate` while split execution is enabled. Also skip
        // seed gating when there are no non-predicate payload columns to save
        // in Phase 2, when `pushdown_filters` is disabled, when
        // `num_lanes <= seed_lanes`, or when `self.files.len() <= num_lanes`
        // (few-file scans where holding lanes back starves workers).
        let split_enabled = context
            .session_config()
            .get_extension::<ParquetSplitConfig>()
            .map_or_else(|| ParquetSplitConfig::default().enabled, |c| c.enabled);
        let num_lanes = read_ahead.min(self.files.len());
        let seed_lanes = dynamic_topn_threshold
            .as_ref()
            .map_or(num_lanes, |t| t.configure_seed_lanes(num_lanes));
        let use_seed_gate = has_dynamic_topn_filter
            && self.pushdown_filters
            && topn_has_non_pred_payload
            && !split_enabled
            && num_lanes > seed_lanes
            && self.files.len() > num_lanes;
        if !use_seed_gate && let Some(t) = &dynamic_topn_threshold {
            t.release_seed_gate();
        }
        let topn_seed_threshold =
            use_seed_gate.then_some(dynamic_topn_threshold).flatten();
        let use_ld_seed = !split_enabled
            && limited_distinct_seed
                .as_ref()
                .is_some_and(|ld| !ld.is_seed_released());
        if !use_ld_seed && let Some(ld) = &limited_distinct_seed {
            ld.release_seed();
        }
        let limited_distinct_seed =
            use_ld_seed.then_some(limited_distinct_seed).flatten();
        let work = Arc::new(FileWork {
            morselizer: parquet.create_adaptive_buffered_morselizer(
                config,
                context,
                adaptive_ctx,
            )?,
            files: scan_files,
            next: AtomicUsize::new(0),
            publish,
            measurement: measurement.cloned(),
            topn_threshold: topn_seed_threshold,
            limited_distinct_seed,
            seed_lanes,
            has_custom_reader_factory,
        });
        // Each lane owns one planner and can drive at most one pending I/O
        // phase or hold one reader waiting to publish.
        for lane_id in 0..num_lanes {
            let work = Arc::clone(&work);
            tasks.spawn(async move {
                work.produce(lane_id).await?;
                Ok(WorkerState::None)
            });
        }
        if has_pushed_filter && !self.files.is_empty() {
            // Phase-2 I/O lanes fetch post-RowFilter output ranges requested
            // by workers so workers never await object-store I/O.
            for _ in 0..read_ahead {
                let phase2 = phase2.clone();
                let measurement = measurement.cloned();
                tasks.spawn(async move {
                    run_phase2_lane(phase2, measurement).await?;
                    Ok(WorkerState::None)
                });
            }
        }
        Ok(ready)
    }
}

fn fixed_type_byte_width(dt: &arrow::datatypes::DataType) -> Option<usize> {
    use arrow::datatypes::DataType;
    match dt {
        DataType::Boolean | DataType::Int8 | DataType::UInt8 => Some(1),
        DataType::Int16 | DataType::UInt16 | DataType::Float16 => Some(2),
        DataType::Int32
        | DataType::UInt32
        | DataType::Float32
        | DataType::Date32
        | DataType::Time32(_) => Some(4),
        DataType::Int64
        | DataType::UInt64
        | DataType::Float64
        | DataType::Date64
        | DataType::Time64(_)
        | DataType::Timestamp(_, _)
        | DataType::Duration(_) => Some(8),
        DataType::Decimal128(_, _) => Some(16),
        DataType::Decimal256(_, _) => Some(32),
        DataType::FixedSizeBinary(n) if *n >= 0 => Some(*n as usize),
        _ => None,
    }
}

fn estimated_col_weight(dt: &arrow::datatypes::DataType) -> usize {
    fixed_type_byte_width(dt).unwrap_or(32)
}

fn expr_contains_equality(expr: &Arc<dyn PhysicalExpr>) -> bool {
    let mut found = false;
    let _ = expr.apply(|node| {
        if let Some(bin) = node.downcast_ref::<BinaryExpr>()
            && matches!(bin.op(), ExprOperator::Eq | ExprOperator::IsNotDistinctFrom)
        {
            found = true;
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}

fn scalar_integer_span(
    min: Option<&ScalarValue>,
    max: Option<&ScalarValue>,
) -> Option<f64> {
    let to_i128 = |sv: &ScalarValue| match sv {
        ScalarValue::Int8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int64(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt64(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Date32(Some(v)) => Some(i128::from(*v)),
        _ => None,
    };
    let lo = to_i128(min?)?;
    let hi = to_i128(max?)?;
    if hi < lo {
        return None;
    }
    Some((hi - lo).saturating_add(1) as f64)
}

fn extract_col_range_bound(
    expr: &Arc<dyn PhysicalExpr>,
) -> Option<(String, ExprOperator, ScalarValue)> {
    let bin = expr.downcast_ref::<BinaryExpr>()?;
    if let (Some(col), Some(lit)) = (
        bin.left().downcast_ref::<Column>(),
        bin.right().downcast_ref::<Literal>(),
    ) && matches!(bin.op(), ExprOperator::GtEq | ExprOperator::LtEq)
    {
        return Some((col.name().to_owned(), *bin.op(), lit.value().clone()));
    }
    if let (Some(lit), Some(col)) = (
        bin.left().downcast_ref::<Literal>(),
        bin.right().downcast_ref::<Column>(),
    ) && let Some(swapped) = bin.op().swap()
        && matches!(swapped, ExprOperator::GtEq | ExprOperator::LtEq)
    {
        return Some((col.name().to_owned(), swapped, lit.value().clone()));
    }
    None
}

fn build_redundant_dynamic_range_skip(
    pushed_dynamic_preds: &[Arc<dyn PhysicalExpr>],
    pushed_static_preds: &[Arc<dyn PhysicalExpr>],
) -> Option<RowFilterSkipPredicate> {
    let mut bloom_cols: HashSet<String> = HashSet::new();
    for pred in pushed_dynamic_preds {
        for c in split_conjunction(pred) {
            if let Some(bloom) = c.downcast_ref::<JoinBloomFilterExpr>()
                && bloom.key_exprs().len() == 1
                && bloom.null_equality() == NullEquality::NullEqualsNothing
                && let Some(col) = bloom.key_exprs()[0].downcast_ref::<Column>()
            {
                bloom_cols.insert(col.name().to_owned());
            }
        }
    }
    if bloom_cols.is_empty() {
        return None;
    }
    let mut static_bounds: Vec<(String, ExprOperator, ScalarValue)> = Vec::new();
    for pred in pushed_static_preds {
        for c in split_conjunction(pred) {
            if let Some(bound) = extract_col_range_bound(c)
                && !static_bounds.contains(&bound)
            {
                static_bounds.push(bound);
            }
        }
    }
    let mut redundant_bounds: Vec<(String, ExprOperator, ScalarValue)> = Vec::new();
    for pred in pushed_dynamic_preds {
        for c in split_conjunction(pred) {
            if let Some(bound) = extract_col_range_bound(c)
                && bloom_cols.contains(&bound.0)
                && !static_bounds.contains(&bound)
                && !redundant_bounds.contains(&bound)
            {
                redundant_bounds.push(bound);
            }
        }
    }
    if redundant_bounds.is_empty() {
        return None;
    }
    Some(Arc::new(move |expr: &Arc<dyn PhysicalExpr>| {
        extract_col_range_bound(expr).is_some_and(|b| redundant_bounds.contains(&b))
    }))
}

fn source_schema(source: &Source) -> SchemaRef {
    match source {
        Source::Memory(m) => Arc::clone(&m.schema),
        Source::MetadataValues(m) => Arc::clone(&m.schema),
        Source::Parquet(p) => Arc::clone(&p.schema),
        Source::Stage(s) => Arc::clone(&s.schema),
        Source::Union(u) => Arc::clone(&u.schema),
    }
}

fn compute_operator_schemas(
    base_schema: &SchemaRef,
    operators: &[Operator],
) -> Result<Vec<SchemaRef>> {
    let mut schemas = Vec::with_capacity(operators.len() + 1);
    schemas.push(Arc::clone(base_schema));
    for op in operators {
        let prev = schemas.last().expect("non-empty schemas");
        let next = match op {
            Operator::Filter {
                projection: None, ..
            } => Arc::clone(prev),
            Operator::Filter {
                projection: Some(indices),
                ..
            } => Arc::new(prev.project(indices)?),
            Operator::Projection(projector) => Arc::clone(projector.output_schema()),
            Operator::HashProbe(probe) => Arc::clone(&probe.output_schema),
        };
        schemas.push(next);
    }
    Ok(schemas)
}

fn compute_pipeline_schemas(
    source: &Source,
    operators: &[Operator],
) -> Result<Vec<SchemaRef>> {
    compute_operator_schemas(&source_schema(source), operators)
}

/// Bind dynamic join filters across the entire DAG (root pipeline, intermediate
/// stages, and nested join build pipelines), pushing filters into both direct
/// probe `ParquetScan`s, earlier `Inner`/`BuildSemi`/`BuildAnti` join build
/// pipelines, and single-consumer upstream grouped-`Aggregate`/`GroupCount`/`Sort`
/// stages.
pub(super) fn bind_dag_dynamic_join_filters(
    stages: &mut [StageSpec],
    scalar_subqueries: Option<&ScalarSubqueryState>,
    root_pipeline: &mut Pipeline,
    max_inlist_values: usize,
    max_inlist_bytes: usize,
) -> Result<()> {
    let stage_ref_counts = count_dag_stage_refs(stages, scalar_subqueries, root_pipeline);

    bind_pipeline_dynamic_join_filters_with_stages(
        &mut root_pipeline.source,
        &mut root_pipeline.operators,
        stages,
        &stage_ref_counts,
        max_inlist_values,
        max_inlist_bytes,
    )?;

    for idx in (0..stages.len()).rev() {
        let (earlier_stages, rest) = stages.split_at_mut(idx);
        if let Some(pipeline) = Arc::get_mut(&mut rest[0].pipeline) {
            bind_pipeline_dynamic_join_filters_with_stages(
                &mut pipeline.source,
                &mut pipeline.operators,
                earlier_stages,
                &stage_ref_counts,
                max_inlist_values,
                max_inlist_bytes,
            )?;
        }
    }
    Ok(())
}

/// Bind dynamic TopN threshold pushdown across the DAG (root pipeline and any
/// intermediate stages) whenever a `TopNSink` sits directly over a native
/// `ParquetScan` (optionally through pass-through `Filter` / `Projection`
/// operators) and its leading sort key maps directly to a scanned Parquet column.
pub(super) fn bind_dag_dynamic_topn_filters(
    stages: &mut [StageSpec],
    root_pipeline: &mut Pipeline,
) -> Result<()> {
    bind_pipeline_dynamic_topn_filter(root_pipeline)?;
    for stage in stages {
        if let Some(pipeline) = Arc::get_mut(&mut stage.pipeline) {
            bind_pipeline_dynamic_topn_filter(pipeline)?;
        }
    }
    Ok(())
}

fn bind_pipeline_dynamic_topn_filter(pipeline: &mut Pipeline) -> Result<()> {
    if let Source::Union(union_src) = &mut pipeline.source {
        for branch_arc in &mut union_src.branches {
            if let Some(branch) = Arc::get_mut(branch_arc) {
                bind_pipeline_dynamic_topn_filter(branch)?;
            }
        }
    }
    let Sink::TopN { sink, .. } = &pipeline.sink else {
        return Ok(());
    };
    if sink.heap_limit() == 0 {
        return Ok(());
    }
    let Source::Parquet(pq) = &pipeline.source else {
        return Ok(());
    };
    let Some(config) = &pq.config else {
        return Ok(());
    };
    if pq.files.is_empty() {
        return Ok(());
    }
    // Only push through pass-through Filter / Projection operators (never joins).
    if pipeline
        .operators
        .iter()
        .any(|op| !matches!(op, Operator::Filter { .. } | Operator::Projection(_)))
    {
        return Ok(());
    }

    let schemas = compute_pipeline_schemas(&pipeline.source, &pipeline.operators)?;
    let scan_schema = &pq.schema;
    let file_schema = config.file_schema();
    let ordering = sink.ordering();
    let mut keys: Vec<TopNKeyBinding> = Vec::with_capacity(ordering.len());
    let mut reorder_exprs: Vec<PhysicalSortExpr> = Vec::with_capacity(ordering.len());

    for sort_expr in ordering.iter() {
        let Some(col) = remap_column_through_pass_through_ops(
            &sort_expr.expr,
            &pipeline.operators,
            &schemas,
        ) else {
            break;
        };
        let scan_field = scan_schema.field(col.index());
        let dt = scan_field.data_type();
        // Parquet min/max statistics exclude NaN, while Arrow `total_cmp`
        // orders `+NaN` above `+Inf` (DESC) and `-NaN` below `-Inf` (ASC).
        // Stop the mapped prefix before any floating-point key so row groups
        // mixing NaN with finite values are never wrongfully pruned.
        let is_float = matches!(
            dt,
            arrow::datatypes::DataType::Float16
                | arrow::datatypes::DataType::Float32
                | arrow::datatypes::DataType::Float64
        );
        if dt.is_nested() || is_float {
            break;
        }
        // Verify the column exists in the physical file schema with the exact
        // same DataType so Parquet min/max statistics and RowFilter agree.
        let Ok(file_field) = file_schema.field_with_name(scan_field.name()) else {
            break;
        };
        if file_field.data_type() != dt {
            break;
        }
        let scan_col = Column::new(scan_field.name(), col.index());
        keys.push(TopNKeyBinding {
            scan_column: scan_col.clone(),
            scan_column_nullable: scan_field.is_nullable(),
            options: sort_expr.options,
        });
        reorder_exprs.push(PhysicalSortExpr::new(Arc::new(scan_col), sort_expr.options));
    }

    if keys.is_empty() {
        return Ok(());
    }
    let Some(reorder_ordering) = LexOrdering::new(reorder_exprs) else {
        return Ok(());
    };
    let covers_full_ordering = keys.len() == ordering.len();
    let binding = TopNFilterBinding {
        keys,
        covers_full_ordering,
        reorder_ordering,
    };
    if let Source::Parquet(pq) = &mut pipeline.source {
        pq.set_dynamic_topn_filter(binding);
    }
    Ok(())
}

/// Maximum number of frozen groups for which a dynamic `IN (...)` predicate is
/// pushed back into `NativeParquet`.
const FROZEN_DYNAMIC_FILTER_MAX_GROUPS: usize = 64;

/// Bind dynamic frozen-group `IN (...)` filter pushdown across the DAG whenever
/// a `LimitedAggregateSink` sits directly over a native `ParquetScan` (optionally
/// through pass-through `Filter` / `Projection` operators).
pub(super) fn bind_dag_dynamic_frozen_group_filters(
    stages: &mut [StageSpec],
    root_pipeline: &mut Pipeline,
) -> Result<()> {
    bind_pipeline_dynamic_frozen_group_filter(root_pipeline)?;
    for stage in stages {
        if let Some(pipeline) = Arc::get_mut(&mut stage.pipeline) {
            bind_pipeline_dynamic_frozen_group_filter(pipeline)?;
        }
    }
    Ok(())
}

fn bind_pipeline_dynamic_frozen_group_filter(pipeline: &mut Pipeline) -> Result<()> {
    if let Source::Union(union_src) = &mut pipeline.source {
        for branch_arc in &mut union_src.branches {
            if let Some(branch) = Arc::get_mut(branch_arc) {
                bind_pipeline_dynamic_frozen_group_filter(branch)?;
            }
        }
    }
    let Sink::LimitedAggregate { sink, .. } = &pipeline.sink else {
        return Ok(());
    };
    let target = sink.target();
    if target == 0 || target > FROZEN_DYNAMIC_FILTER_MAX_GROUPS {
        return Ok(());
    }
    let Source::Parquet(pq) = &pipeline.source else {
        return Ok(());
    };
    let Some(config) = &pq.config else {
        return Ok(());
    };
    if pq.files.is_empty() {
        return Ok(());
    }
    // Only push through pass-through Filter / Projection operators (never joins).
    if pipeline
        .operators
        .iter()
        .any(|op| !matches!(op, Operator::Filter { .. } | Operator::Projection(_)))
    {
        return Ok(());
    }

    let schemas = compute_pipeline_schemas(&pipeline.source, &pipeline.operators)?;
    let scan_schema = &pq.schema;
    let file_schema = config.file_schema();

    // Pick the best mapped key column, preferring wider fixed-width non-float
    // columns (e.g. Int64 UserID over Utf8 SearchPhrase) so Phase-1 RowFilter
    // decodes a narrow cheap column and skips variable-length payload columns.
    let mut best: Option<(u8, FrozenGroupFilterBinding)> = None;
    for (group_key_idx, key_expr) in sink.group_exprs().iter().enumerate() {
        let Some(col) = remap_column_through_pass_through_ops(
            key_expr,
            &pipeline.operators,
            &schemas,
        ) else {
            continue;
        };
        let scan_field = scan_schema.field(col.index());
        let dt = scan_field.data_type();
        let is_float = matches!(
            dt,
            arrow::datatypes::DataType::Float16
                | arrow::datatypes::DataType::Float32
                | arrow::datatypes::DataType::Float64
        );
        if dt.is_nested() || is_float {
            continue;
        }
        let Ok(file_field) = file_schema.field_with_name(scan_field.name()) else {
            continue;
        };
        if file_field.data_type() != dt {
            continue;
        }
        let score: u8 = match dt {
            arrow::datatypes::DataType::Int64
            | arrow::datatypes::DataType::UInt64
            | arrow::datatypes::DataType::Timestamp(_, _)
            | arrow::datatypes::DataType::Date64
            | arrow::datatypes::DataType::Time64(_) => 5,
            arrow::datatypes::DataType::Int32
            | arrow::datatypes::DataType::UInt32
            | arrow::datatypes::DataType::Date32
            | arrow::datatypes::DataType::Time32(_)
            | arrow::datatypes::DataType::Decimal128(_, _) => 4,
            arrow::datatypes::DataType::Int16 | arrow::datatypes::DataType::UInt16 => 3,
            arrow::datatypes::DataType::Int8 | arrow::datatypes::DataType::UInt8 => 2,
            arrow::datatypes::DataType::Boolean => 1,
            _ => 2,
        };
        let candidate = FrozenGroupFilterBinding {
            group_key_idx,
            scan_column: Column::new(scan_field.name(), col.index()),
            scan_schema: Arc::clone(scan_schema),
        };
        if best
            .as_ref()
            .is_none_or(|(best_score, _)| score > *best_score)
        {
            best = Some((score, candidate));
        }
    }

    if let Some((_, binding)) = best
        && let Source::Parquet(pq) = &mut pipeline.source
    {
        pq.set_dynamic_frozen_group_filter(binding);
    }
    Ok(())
}

fn remap_column_through_pass_through_ops(
    expr: &Arc<dyn PhysicalExpr>,
    operators: &[Operator],
    schemas: &[SchemaRef],
) -> Option<Column> {
    let mut col = expr.downcast_ref::<Column>()?.clone();
    for (op_idx, op) in operators.iter().enumerate().rev() {
        let prev_schema = &schemas[op_idx];
        match op {
            Operator::Filter {
                projection: None, ..
            } => {}
            Operator::Filter {
                projection: Some(indices),
                ..
            } => {
                let prev_idx = *indices.get(col.index())?;
                col = Column::new(prev_schema.field(prev_idx).name(), prev_idx);
            }
            Operator::Projection(projector) => {
                let proj_expr = &projector.projection().as_ref().get(col.index())?.expr;
                let prev_col = proj_expr.downcast_ref::<Column>()?;
                col = Column::new(
                    prev_schema.field(prev_col.index()).name(),
                    prev_col.index(),
                );
            }
            Operator::HashProbe(_) => return None,
        }
    }
    Some(col)
}

pub(super) fn collect_pipeline_bound_filter_ids(
    pipeline: &Pipeline,
    stages: &[StageSpec],
    out: &mut HashSet<usize>,
) {
    match &pipeline.source {
        Source::Parquet(pq) => {
            for binding in pq.dynamic_join_filters() {
                out.insert(binding.filter_id);
            }
        }
        Source::Stage(stage_src) => {
            if let Some(spec) = stages.get(stage_src.stage_id.0) {
                collect_pipeline_bound_filter_ids(&spec.pipeline, stages, out);
            }
        }
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_pipeline_bound_filter_ids(branch, stages, out);
            }
        }
        Source::Memory(_) | Source::MetadataValues(_) => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            collect_pipeline_bound_filter_ids(&probe.build_pipeline, stages, out);
        }
    }
}

pub(super) fn collect_pipeline_universal_filter_ids(
    pipeline: &Pipeline,
    stages: &[StageSpec],
    out: &mut HashSet<usize>,
) {
    match &pipeline.source {
        Source::Parquet(pq) => {
            for &fid in &pq.universal_shared_filter_ids {
                out.insert(fid);
            }
        }
        Source::Stage(stage_src) => {
            if let Some(spec) = stages.get(stage_src.stage_id.0) {
                collect_pipeline_universal_filter_ids(&spec.pipeline, stages, out);
            }
        }
        Source::Union(union_src) => {
            for branch in &union_src.branches {
                collect_pipeline_universal_filter_ids(branch, stages, out);
            }
        }
        Source::Memory(_) | Source::MetadataValues(_) => {}
    }
    for op in &pipeline.operators {
        if let Operator::HashProbe(probe) = op {
            collect_pipeline_universal_filter_ids(&probe.build_pipeline, stages, out);
        }
    }
}

fn mark_pipeline_universal_filter_id(
    pipeline: &mut Pipeline,
    earlier_stages: &mut [StageSpec],
    stage_ref_counts: &[usize],
    filter_id: usize,
) {
    match &mut pipeline.source {
        Source::Parquet(pq) => {
            if pq
                .dynamic_join_filters()
                .iter()
                .any(|b| b.filter_id == filter_id)
                && !pq.universal_shared_filter_ids.contains(&filter_id)
            {
                pq.universal_shared_filter_ids.push(filter_id);
            }
        }
        Source::Stage(stage_src)
            if stage_src.stage_id.0 < earlier_stages.len()
                && stage_ref_counts[stage_src.stage_id.0] == 1 =>
        {
            let (sub_earlier, rest) = earlier_stages.split_at_mut(stage_src.stage_id.0);
            if let Some(sub_pipeline) = Arc::get_mut(&mut rest[0].pipeline) {
                mark_pipeline_universal_filter_id(
                    sub_pipeline,
                    sub_earlier,
                    stage_ref_counts,
                    filter_id,
                );
            }
        }
        Source::Union(union_src) => {
            for branch_arc in &mut union_src.branches {
                if let Some(branch) = Arc::get_mut(branch_arc) {
                    mark_pipeline_universal_filter_id(
                        branch,
                        earlier_stages,
                        stage_ref_counts,
                        filter_id,
                    );
                }
            }
        }
        _ => {}
    }
    for op in &mut pipeline.operators {
        if let Operator::HashProbe(probe_arc) = op
            && let Some(probe) = Arc::get_mut(probe_arc)
            && let Some(build_pipeline) = Arc::get_mut(&mut probe.build_pipeline)
        {
            mark_pipeline_universal_filter_id(
                build_pipeline,
                earlier_stages,
                stage_ref_counts,
                filter_id,
            );
        }
    }
}

fn build_pipeline_is_filtered(pipeline: &Pipeline) -> bool {
    match &pipeline.source {
        Source::Stage(_) => return true,
        Source::Parquet(pq) if !pq.dynamic_join_filters().is_empty() => return true,
        Source::Union(union_src)
            if !union_src.branches.is_empty()
                && union_src
                    .branches
                    .iter()
                    .all(|b| build_pipeline_is_filtered(b)) =>
        {
            return true;
        }
        _ => {}
    }
    if pipeline_has_non_stage_filter(&pipeline.source, &pipeline.operators) {
        return true;
    }
    pipeline.operators.iter().any(|op| {
        matches!(
            op,
            Operator::HashProbe(probe)
                if matches!(
                    probe.kind,
                    ProbeJoinKind::Inner
                        | ProbeJoinKind::ProbeSemi
                        | ProbeJoinKind::BuildSemi
                        | ProbeJoinKind::BuildAnti
                        | ProbeJoinKind::BuildMark
                ) && build_pipeline_is_filtered(&probe.build_pipeline)
        )
    })
}

fn can_reach(adj: &[Vec<usize>], start: usize, target: usize) -> bool {
    if start == target {
        return true;
    }
    let mut visited = vec![false; adj.len()];
    let mut stack = vec![start];
    visited[start] = true;
    while let Some(u) = stack.pop() {
        for &v in &adj[u] {
            if v == target {
                return true;
            }
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    false
}

fn bind_pipeline_dynamic_join_filters_with_stages(
    source: &mut Source,
    operators: &mut [Operator],
    stages_prefix: &mut [StageSpec],
    stage_ref_counts: &[usize],
    max_inlist_values: usize,
    max_inlist_bytes: usize,
) -> Result<()> {
    // Bind joins inside union branches first.
    if let Source::Union(union_src) = source {
        for branch_arc in &mut union_src.branches {
            if let Some(branch) = Arc::get_mut(branch_arc) {
                bind_pipeline_dynamic_join_filters_with_stages(
                    &mut branch.source,
                    &mut branch.operators,
                    stages_prefix,
                    stage_ref_counts,
                    max_inlist_values,
                    max_inlist_bytes,
                )?;
            }
        }
    }

    // Bind joins inside nested build pipelines first.
    for op in operators.iter_mut() {
        if let Operator::HashProbe(probe_arc) = op
            && let Some(probe) = Arc::get_mut(probe_arc)
            && let Some(build_pipeline) = Arc::get_mut(&mut probe.build_pipeline)
        {
            bind_pipeline_dynamic_join_filters_with_stages(
                &mut build_pipeline.source,
                &mut build_pipeline.operators,
                stages_prefix,
                stage_ref_counts,
                max_inlist_values,
                max_inlist_bytes,
            )?;
        }
    }

    let schemas = compute_pipeline_schemas(source, operators)?;

    let mut backward_bound: Vec<(usize, bool)> = Vec::new();
    for op_idx in 0..operators.len() {
        let (filter_id, probe_keys) = match &operators[op_idx] {
            Operator::HashProbe(probe) if probe.kind.allows_dynamic_filter_pushdown() => {
                (probe.filter_id, probe.probe_key_exprs().to_vec())
            }
            _ => continue,
        };
        if probe_keys.is_empty() {
            continue;
        }

        let key_opts: Vec<Option<Arc<dyn PhysicalExpr>>> =
            probe_keys.into_iter().map(Some).collect();
        let (mut bound_any, mut any_pushdown) = push_filter_into_prefix(
            source,
            &mut operators[..op_idx],
            &schemas[..=op_idx],
            filter_id,
            &key_opts,
            stages_prefix,
            stage_ref_counts,
        )?;
        let (univ_bound, univ_pushdown) = push_universal_filter_into_shared_stages(
            source,
            &operators[..op_idx],
            &schemas[..=op_idx],
            filter_id,
            &key_opts,
            stages_prefix,
            stage_ref_counts,
        )?;
        bound_any |= univ_bound;
        any_pushdown |= univ_pushdown;
        if bound_any {
            backward_bound.push((op_idx, any_pushdown));
        }
    }

    // Enable dynamic filters AFTER the full backward loop completes so earlier
    // builds that received a backward dynamic filter (e.g. TPC-H Q18 `orders`
    // filtered by `stage_0`) are recognized as filtered before sibling forward
    // propagation runs.
    for (op_idx, any_pushdown) in backward_bound {
        if let Operator::HashProbe(probe_arc) = &mut operators[op_idx]
            && let Some(probe) = Arc::get_mut(probe_arc)
            && let Some(build_pipeline) = Arc::get_mut(&mut probe.build_pipeline)
        {
            let build_is_filtered = build_pipeline_is_filtered(build_pipeline);
            if let Sink::HashJoinBuild(sink_arc) = &mut build_pipeline.sink
                && let Some(sink) = Arc::get_mut(sink_arc)
            {
                sink.enable_dynamic_filter(DynamicJoinFilterConfig {
                    max_inlist_values,
                    max_inlist_bytes,
                    build_bloom: any_pushdown,
                    build_is_filtered,
                });
            }
        }
    }

    // Sibling forward dynamic filter propagation across `Inner` / `ProbeSemi`
    // joins in the same pipeline sharing a probe key column (e.g., TPC-H Q9
    // `part.p_partkey = lineitem.l_partkey = partsupp.ps_partkey`).
    let probe_op_indices: Vec<usize> = operators
        .iter()
        .enumerate()
        .filter_map(|(i, op)| matches!(op, Operator::HashProbe(_)).then_some(i))
        .collect();
    if probe_op_indices.len() >= 2 {
        let mut filter_id_to_pos: HashMap<usize, usize> =
            HashMap::with_capacity(probe_op_indices.len());
        for (pos, &op_idx) in probe_op_indices.iter().enumerate() {
            if let Operator::HashProbe(p) = &operators[op_idx] {
                filter_id_to_pos.insert(p.filter_id, pos);
            }
        }
        let mut deps: Vec<Vec<usize>> = vec![Vec::new(); probe_op_indices.len()];
        let mut bound_ids = HashSet::new();
        for (dst_pos, &op_idx) in probe_op_indices.iter().enumerate() {
            bound_ids.clear();
            if let Operator::HashProbe(p) = &operators[op_idx] {
                collect_pipeline_bound_filter_ids(
                    &p.build_pipeline,
                    stages_prefix,
                    &mut bound_ids,
                );
            }
            for fid in &bound_ids {
                if let Some(&src_pos) = filter_id_to_pos.get(fid)
                    && src_pos != dst_pos
                {
                    deps[src_pos].push(dst_pos);
                }
            }
        }

        for a_pos in 0..probe_op_indices.len() {
            let a = probe_op_indices[a_pos];
            let (a_filter_id, a_null_eq, a_probe_keys, a_key_types, a_filtered) =
                match &operators[a] {
                    Operator::HashProbe(p) if p.kind.allows_dynamic_filter_pushdown() => {
                        let Sink::HashJoinBuild(sink) = &p.build_pipeline.sink else {
                            continue;
                        };
                        let filtered = pipeline_has_non_stage_filter(
                            &p.build_pipeline.source,
                            &p.build_pipeline.operators,
                        );
                        (
                            p.filter_id,
                            p.null_equality(),
                            p.probe_key_exprs().to_vec(),
                            sink.key_types().to_vec(),
                            filtered,
                        )
                    }
                    _ => continue,
                };
            // Only propagate forward from genuinely filtered non-Stage builds
            // into unfiltered sibling builds so selective dimension tables run
            // before large unfiltered siblings without inverting stage-vs-dim order.
            if !a_filtered || a_probe_keys.is_empty() {
                continue;
            }

            let mut a_bound_any = false;
            let mut a_any_pushdown = false;

            for (b_pos, &b) in probe_op_indices.iter().enumerate().skip(a_pos + 1) {
                // Stop if any operator between `a` and `b` can fabricate NULL-padded
                // probe rows or emit unmatched build rows instead of filtering probe rows.
                let safe_span = operators[a + 1..b].iter().all(|op| match op {
                    Operator::Filter { .. } | Operator::Projection(_) => true,
                    Operator::HashProbe(mid) => matches!(
                        mid.kind,
                        ProbeJoinKind::Inner
                            | ProbeJoinKind::ProbeSemi
                            | ProbeJoinKind::ProbeAnti { .. }
                    ),
                });
                if !safe_span {
                    break;
                }
                if can_reach(&deps, b_pos, a_pos) {
                    continue;
                }

                let mapped_for_b_build: Option<Vec<Option<Arc<dyn PhysicalExpr>>>> = {
                    let Operator::HashProbe(b_probe) = &operators[b] else {
                        continue;
                    };
                    if !matches!(
                        b_probe.kind,
                        ProbeJoinKind::Inner | ProbeJoinKind::ProbeSemi
                    ) || b_probe.null_equality() != a_null_eq
                    {
                        continue;
                    }
                    if pipeline_has_non_stage_filter(
                        &b_probe.build_pipeline.source,
                        &b_probe.build_pipeline.operators,
                    ) {
                        continue;
                    }
                    let Sink::HashJoinBuild(b_sink) = &b_probe.build_pipeline.sink else {
                        continue;
                    };
                    let b_probe_keys = b_probe.probe_key_exprs();
                    let b_build_keys = b_sink.key_exprs();
                    let b_key_types = b_sink.key_types();
                    if b_probe_keys.len() != b_build_keys.len() {
                        continue;
                    }

                    let mut remapped_b_keys: Vec<Option<Arc<dyn PhysicalExpr>>> =
                        Vec::with_capacity(b_probe_keys.len());
                    for bk in b_probe_keys {
                        remapped_b_keys.push(remap_probe_key_to_scan(
                            Arc::clone(bk),
                            &operators[a..b],
                            &schemas[a..=b],
                        )?);
                    }

                    let mut target_keys: Vec<Option<Arc<dyn PhysicalExpr>>> =
                        vec![None; a_probe_keys.len()];
                    let mut matched_any = false;
                    for (j, (ak, a_dt)) in
                        a_probe_keys.iter().zip(a_key_types.iter()).enumerate()
                    {
                        for (k, rb_opt) in remapped_b_keys.iter().enumerate() {
                            if let Some(rb) = rb_opt
                                && rb.as_ref() == ak.as_ref()
                                && b_key_types.get(k) == Some(a_dt)
                            {
                                target_keys[j] = Some(Arc::clone(&b_build_keys[k]));
                                matched_any = true;
                                break;
                            }
                        }
                    }
                    matched_any.then_some(target_keys)
                };

                if let Some(target_keys) = mapped_for_b_build
                    && let Operator::HashProbe(b_arc) = &mut operators[b]
                    && let Some(b_probe) = Arc::get_mut(b_arc)
                    && let Some(b_build_pipeline) =
                        Arc::get_mut(&mut b_probe.build_pipeline)
                {
                    let b_build_schemas = compute_pipeline_schemas(
                        &b_build_pipeline.source,
                        &b_build_pipeline.operators,
                    )?;
                    let (sub_bound, sub_pushdown) = push_filter_into_prefix(
                        &mut b_build_pipeline.source,
                        &mut b_build_pipeline.operators,
                        &b_build_schemas,
                        a_filter_id,
                        &target_keys,
                        stages_prefix,
                        stage_ref_counts,
                    )?;
                    if sub_bound {
                        deps[a_pos].push(b_pos);
                        a_bound_any = true;
                        a_any_pushdown |= sub_pushdown;
                    }
                }
            }

            if a_bound_any
                && let Operator::HashProbe(a_arc) = &mut operators[a]
                && let Some(a_probe) = Arc::get_mut(a_arc)
                && let Some(a_build_pipeline) = Arc::get_mut(&mut a_probe.build_pipeline)
                && let Sink::HashJoinBuild(a_sink_arc) = &mut a_build_pipeline.sink
                && let Some(a_sink) = Arc::get_mut(a_sink_arc)
            {
                a_sink.enable_dynamic_filter(DynamicJoinFilterConfig {
                    max_inlist_values,
                    max_inlist_bytes,
                    build_bloom: a_any_pushdown,
                    build_is_filtered: true,
                });
            }
        }
    }
    Ok(())
}

/// Push `key_exprs` (in `schemas[prefix_ops.len()]` coordinates) into:
/// 1. `source` (if `Source::Parquet`, or recursively across a single-consumer
///    `Source::Stage` backed by a grouped `Aggregate`, `GroupCount`, `Sort`, or
///    `Result` sink), and
/// 2. any earlier `Inner`/`BuildSemi`/`BuildAnti` `HashProbe` inside `prefix_ops`
///    (recursively into its `build_pipeline`).
///
/// Returns `(bound_any, any_target_has_pushdown_filters)`.
fn push_filter_into_prefix(
    source: &mut Source,
    prefix_ops: &mut [Operator],
    schemas: &[SchemaRef],
    filter_id: usize,
    key_exprs: &[Option<Arc<dyn PhysicalExpr>>],
    stages_prefix: &mut [StageSpec],
    stage_ref_counts: &[usize],
) -> Result<(bool, bool)> {
    let mut bound_any = false;
    let mut any_pushdown = false;

    // 1. Try pushing directly onto `source` (Parquet or single-consumer Stage).
    match source {
        Source::Parquet(pq) if pq.config.is_some() && !pq.files.is_empty() => {
            let mut mapped_keys = Vec::with_capacity(key_exprs.len());
            for expr_opt in key_exprs {
                let mapped = match expr_opt {
                    Some(e) => {
                        remap_probe_key_to_scan(Arc::clone(e), prefix_ops, schemas)?
                    }
                    None => None,
                };
                mapped_keys.push(mapped);
            }
            let all_keys_bound =
                !mapped_keys.is_empty() && mapped_keys.iter().all(Option::is_some);
            let any_key_bound = mapped_keys.iter().any(Option::is_some);
            if any_key_bound {
                pq.add_dynamic_join_filter(JoinFilterBinding {
                    filter_id,
                    probe_key_exprs: mapped_keys,
                    all_keys_bound,
                });
                bound_any = true;
                any_pushdown |= pq.pushdown_filters();
            }
        }
        Source::Stage(stage_src)
            if stage_src.stage_id.0 < stages_prefix.len()
                && stage_ref_counts[stage_src.stage_id.0] == 1 =>
        {
            let mut stage_out_keys = Vec::with_capacity(key_exprs.len());
            for expr_opt in key_exprs {
                let mapped = match expr_opt {
                    Some(e) => {
                        remap_probe_key_to_scan(Arc::clone(e), prefix_ops, schemas)?
                    }
                    None => None,
                };
                stage_out_keys.push(mapped);
            }
            if stage_out_keys.iter().any(Option::is_some) {
                let (earlier_stages, rest) =
                    stages_prefix.split_at_mut(stage_src.stage_id.0);
                let target_stage = &mut rest[0];
                if let Some(target_pipeline) = Arc::get_mut(&mut target_stage.pipeline) {
                    let target_schemas = compute_pipeline_schemas(
                        &target_pipeline.source,
                        &target_pipeline.operators,
                    )?;
                    let pre_sink_schema =
                        target_schemas.last().expect("non-empty schemas");
                    if let Some(pre_sink_keys) = remap_keys_through_stage_sink(
                        &target_pipeline.sink,
                        pre_sink_schema,
                        &stage_out_keys,
                    )? && pre_sink_keys.iter().any(Option::is_some)
                    {
                        let (sub_bound, sub_pushdown) = push_filter_into_prefix(
                            &mut target_pipeline.source,
                            &mut target_pipeline.operators,
                            &target_schemas,
                            filter_id,
                            &pre_sink_keys,
                            earlier_stages,
                            stage_ref_counts,
                        )?;
                        bound_any |= sub_bound;
                        any_pushdown |= sub_pushdown;
                    }
                }
            }
        }
        Source::Union(union_src) => {
            let mut union_out_keys = Vec::with_capacity(key_exprs.len());
            for expr_opt in key_exprs {
                let mapped = match expr_opt {
                    Some(e) => {
                        remap_probe_key_to_scan(Arc::clone(e), prefix_ops, schemas)?
                    }
                    None => None,
                };
                union_out_keys.push(mapped);
            }
            if union_out_keys.iter().any(Option::is_some) {
                for (branch_arc, branch_schema) in union_src
                    .branches
                    .iter_mut()
                    .zip(union_src.branch_schemas.iter())
                {
                    let Some(branch) = Arc::get_mut(branch_arc) else {
                        continue;
                    };
                    let mut branch_out_keys = Vec::with_capacity(union_out_keys.len());
                    for key_opt in &union_out_keys {
                        let mapped = match key_opt {
                            Some(e) => relabel_expr_columns_for_schema(
                                Arc::clone(e),
                                branch_schema,
                            )?,
                            None => None,
                        };
                        branch_out_keys.push(mapped);
                    }
                    if !branch_out_keys.iter().any(Option::is_some) {
                        continue;
                    }
                    let branch_schemas =
                        compute_pipeline_schemas(&branch.source, &branch.operators)?;
                    let pre_sink_schema =
                        branch_schemas.last().expect("non-empty schemas");
                    if let Some(pre_sink_keys) = remap_keys_through_stage_sink(
                        &branch.sink,
                        pre_sink_schema,
                        &branch_out_keys,
                    )? && pre_sink_keys.iter().any(Option::is_some)
                    {
                        let (sub_bound, sub_pushdown) = push_filter_into_prefix(
                            &mut branch.source,
                            &mut branch.operators,
                            &branch_schemas,
                            filter_id,
                            &pre_sink_keys,
                            stages_prefix,
                            stage_ref_counts,
                        )?;
                        bound_any |= sub_bound;
                        any_pushdown |= sub_pushdown;
                    }
                }
            }
        }
        _ => {}
    }

    // 2. Try pushing onto earlier `Inner`/`BuildSemi`/`BuildAnti` joins' build
    // pipelines in `prefix_ops`. Stop as soon as we cross an incompatible join.
    for u in (0..prefix_ops.len()).rev() {
        let kind = match &prefix_ops[u] {
            Operator::HashProbe(p) => p.kind,
            _ => continue,
        };
        if !matches!(
            kind,
            ProbeJoinKind::Inner | ProbeJoinKind::BuildSemi | ProbeJoinKind::BuildAnti
        ) {
            break;
        }
        let mut build_key_opts: Vec<Option<Arc<dyn PhysicalExpr>>> =
            Vec::with_capacity(key_exprs.len());
        let mut any_mapped_to_build = false;
        for expr_opt in key_exprs {
            let mapped_to_u_out = match expr_opt {
                Some(e) => remap_probe_key_to_scan(
                    Arc::clone(e),
                    &prefix_ops[u + 1..],
                    &schemas[u + 1..],
                )?,
                None => None,
            };
            let mapped_to_build = match mapped_to_u_out {
                Some(e) => {
                    let Operator::HashProbe(p) = &prefix_ops[u] else {
                        unreachable!()
                    };
                    let Sink::HashJoinBuild(build_sink) = &p.build_pipeline.sink else {
                        unreachable!()
                    };
                    let build_schemas = compute_pipeline_schemas(
                        &p.build_pipeline.source,
                        &p.build_pipeline.operators,
                    )?;
                    let build_sink_input_schema = build_schemas.last().unwrap();
                    remap_expr_to_build_input(
                        e,
                        &p.output_projection,
                        build_sink.payload_columns(),
                        build_sink_input_schema,
                    )?
                }
                None => None,
            };
            if mapped_to_build.is_some() {
                any_mapped_to_build = true;
            }
            build_key_opts.push(mapped_to_build);
        }
        if any_mapped_to_build
            && let Operator::HashProbe(probe_arc) = &mut prefix_ops[u]
            && let Some(probe) = Arc::get_mut(probe_arc)
            && let Some(build_pipeline) = Arc::get_mut(&mut probe.build_pipeline)
        {
            let build_schemas = compute_pipeline_schemas(
                &build_pipeline.source,
                &build_pipeline.operators,
            )?;
            let (sub_bound, sub_pushdown) = push_filter_into_prefix(
                &mut build_pipeline.source,
                &mut build_pipeline.operators,
                &build_schemas,
                filter_id,
                &build_key_opts,
                stages_prefix,
                stage_ref_counts,
            )?;
            bound_any |= sub_bound;
            any_pushdown |= sub_pushdown;
        }
        // BuildSemi/BuildAnti only emit build columns; earlier probe columns do not survive.
        if kind != ProbeJoinKind::Inner {
            break;
        }
    }

    Ok((bound_any, any_pushdown))
}

/// Push dynamic join filter `filter_id` (produced by an `Inner` or `ProbeSemi`
/// join after `prefix_ops`) into any multi-consumer shared stage `S` whose
/// **entire** set of DAG references (`stage_ref_counts[S]`) sits in this
/// pipeline's `Inner`-joined prefix (`source` + `Inner` builds in `prefix_ops`)
/// and equates the **exact same** output column(s) of `S` with `key_exprs`.
///
/// Because every consumer of `S` across the whole DAG must satisfy `filter_id`
/// on the same output column(s) of `S`, and `filter_id`'s build pipeline sits
/// strictly after all consumers of `S` (zero dependency cycles), pushing
/// `filter_id` into `S` is 100% semantically exact for every consumer.
fn push_universal_filter_into_shared_stages(
    source: &Source,
    prefix_ops: &[Operator],
    schemas: &[SchemaRef],
    filter_id: usize,
    key_exprs: &[Option<Arc<dyn PhysicalExpr>>],
    stages_prefix: &mut [StageSpec],
    stage_ref_counts: &[usize],
) -> Result<(bool, bool)> {
    let mut stage_consumers: HashMap<usize, Vec<Vec<Option<usize>>>> = HashMap::new();
    let mut all_inner = true;

    for u in (0..prefix_ops.len()).rev() {
        let Operator::HashProbe(p) = &prefix_ops[u] else {
            continue;
        };
        if p.kind != ProbeJoinKind::Inner {
            all_inner = false;
            break;
        }
        if let Source::Stage(stage_src) = &p.build_pipeline.source
            && stage_src.stage_id.0 < stages_prefix.len()
            && stage_ref_counts[stage_src.stage_id.0] >= 2
            && let Sink::HashJoinBuild(build_sink) = &p.build_pipeline.sink
        {
            let build_schemas = compute_pipeline_schemas(
                &p.build_pipeline.source,
                &p.build_pipeline.operators,
            )?;
            let build_sink_input_schema = build_schemas.last().unwrap();
            let mut stage_cols: Vec<Option<usize>> = Vec::with_capacity(key_exprs.len());
            for expr_opt in key_exprs {
                let Some(e) = expr_opt else {
                    stage_cols.push(None);
                    continue;
                };
                // 1) Direct remap if the build column survived in `p.output_projection`.
                let mut build_key = remap_probe_key_to_scan(
                    Arc::clone(e),
                    &prefix_ops[u + 1..],
                    &schemas[u + 1..],
                )?
                .map(|mapped_to_u_out| {
                    remap_expr_to_build_input(
                        mapped_to_u_out,
                        &p.output_projection,
                        build_sink.payload_columns(),
                        build_sink_input_schema,
                    )
                })
                .transpose()?
                .flatten();

                // 2) Inner-join key equality (`p.probe_key[j] == p.build_key[j]`):
                // even when `p.output_projection` kept only the probe key, any
                // downstream filter on that probe key equally constrains the
                // matching build key under `NullEqualsNothing`.
                if build_key.is_none()
                    && p.null_equality() == NullEquality::NullEqualsNothing
                    && let Some(probe_in_expr) = remap_probe_key_to_scan(
                        Arc::clone(e),
                        &prefix_ops[u..],
                        &schemas[u..],
                    )?
                    && let Some(probe_in_col) = probe_in_expr.downcast_ref::<Column>()
                {
                    for (j, pk) in p.probe_key_exprs().iter().enumerate() {
                        if let Some(pk_col) = pk.downcast_ref::<Column>()
                            && pk_col.index() == probe_in_col.index()
                            && let Some(bk) = build_sink.key_exprs().get(j)
                        {
                            build_key = Some(Arc::clone(bk));
                            break;
                        }
                    }
                }

                let stage_col = match build_key {
                    Some(bk) => remap_probe_key_to_scan(
                        bk,
                        &p.build_pipeline.operators,
                        &build_schemas,
                    )?
                    .and_then(|ex| ex.downcast_ref::<Column>().map(Column::index)),
                    None => None,
                };
                stage_cols.push(stage_col);
            }
            stage_consumers
                .entry(stage_src.stage_id.0)
                .or_default()
                .push(stage_cols);
        }
    }

    if all_inner
        && let Source::Stage(stage_src) = source
        && stage_src.stage_id.0 < stages_prefix.len()
        && stage_ref_counts[stage_src.stage_id.0] >= 2
    {
        let mut stage_cols: Vec<Option<usize>> = Vec::with_capacity(key_exprs.len());
        for expr_opt in key_exprs {
            let stage_col = match expr_opt {
                Some(e) => remap_probe_key_to_scan(Arc::clone(e), prefix_ops, schemas)?
                    .and_then(|ex| ex.downcast_ref::<Column>().map(Column::index)),
                None => None,
            };
            stage_cols.push(stage_col);
        }
        stage_consumers
            .entry(stage_src.stage_id.0)
            .or_default()
            .push(stage_cols);
    }

    let mut bound_any = false;
    let mut any_pushdown = false;
    let mut candidate_ids: Vec<usize> = stage_consumers.keys().copied().collect();
    candidate_ids.sort_unstable();
    for stage_id in candidate_ids {
        let entries = &stage_consumers[&stage_id];
        if entries.len() != stage_ref_counts[stage_id] {
            continue;
        }
        let first = &entries[0];
        if !first.iter().any(Option::is_some) || !entries[1..].iter().all(|e| e == first)
        {
            continue;
        }
        let (earlier_stages, rest) = stages_prefix.split_at_mut(stage_id);
        let target_stage = &mut rest[0];
        let stage_out_keys: Vec<Option<Arc<dyn PhysicalExpr>>> = first
            .iter()
            .map(|col_opt| {
                col_opt.map(|idx| {
                    let name = target_stage.output_schema.field(idx).name();
                    Arc::new(Column::new(name, idx)) as Arc<dyn PhysicalExpr>
                })
            })
            .collect();
        if let Some(target_pipeline) = Arc::get_mut(&mut target_stage.pipeline) {
            let target_schemas = compute_pipeline_schemas(
                &target_pipeline.source,
                &target_pipeline.operators,
            )?;
            let pre_sink_schema = target_schemas.last().expect("non-empty schemas");
            if let Some(pre_sink_keys) = remap_keys_through_stage_sink(
                &target_pipeline.sink,
                pre_sink_schema,
                &stage_out_keys,
            )? && pre_sink_keys.iter().any(Option::is_some)
            {
                let (sub_bound, sub_pushdown) = push_filter_into_prefix(
                    &mut target_pipeline.source,
                    &mut target_pipeline.operators,
                    &target_schemas,
                    filter_id,
                    &pre_sink_keys,
                    earlier_stages,
                    stage_ref_counts,
                )?;
                if sub_bound {
                    mark_pipeline_universal_filter_id(
                        target_pipeline,
                        earlier_stages,
                        stage_ref_counts,
                        filter_id,
                    );
                    bound_any = true;
                    any_pushdown |= sub_pushdown;
                }
            }
        }
    }

    Ok((bound_any, any_pushdown))
}

type MappedKeyExprs = Vec<Option<Arc<dyn PhysicalExpr>>>;

fn relabel_expr_columns_for_schema(
    expr: Arc<dyn PhysicalExpr>,
    target_schema: &arrow::datatypes::Schema,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut valid = true;
    let transformed = expr.transform_up(|e| {
        if !valid {
            return Ok(Transformed::no(e));
        }
        if let Some(col) = e.downcast_ref::<Column>() {
            let Some(field) = target_schema.fields().get(col.index()) else {
                valid = false;
                return Ok(Transformed::no(e));
            };
            if field.name() == col.name() {
                return Ok(Transformed::no(e));
            }
            return Ok(Transformed::yes(
                Arc::new(Column::new(field.name(), col.index())) as Arc<dyn PhysicalExpr>,
            ));
        }
        Ok(Transformed::no(e))
    })?;
    Ok(valid.then_some(transformed.data))
}

fn remap_keys_through_ops(
    keys: &[Option<Arc<dyn PhysicalExpr>>],
    ops: &[Operator],
    base_schema: &SchemaRef,
) -> Result<MappedKeyExprs> {
    if ops.is_empty() {
        return Ok(keys.to_vec());
    }
    let schemas = compute_operator_schemas(base_schema, ops)?;
    let mut out = Vec::with_capacity(keys.len());
    for key in keys {
        let mapped = match key {
            Some(e) => remap_probe_key_to_scan(Arc::clone(e), ops, &schemas)?,
            None => None,
        };
        out.push(mapped);
    }
    Ok(out)
}

/// Remap join key expressions from a stage's final output schema backward
/// through its `Sink` (and any post-sink `result_operators` / `Sort`) into the
/// stage pipeline's pre-sink schema.
///
/// Only grouped `Aggregate` / `GroupCount` (direct pass-through `GROUP BY`
/// column references, never ungrouped, `TopN`, or `Sort` with `OFFSET`/`LIMIT`),
/// plain `Sort` (without `OFFSET`/`LIMIT`), and `Result` stages allow sound pushdown.
fn remap_keys_through_stage_sink(
    sink: &Sink,
    pre_sink_schema: &SchemaRef,
    stage_out_keys: &[Option<Arc<dyn PhysicalExpr>>],
) -> Result<Option<MappedKeyExprs>> {
    let remap_post_sort = |post_sort: &Option<PostSort>,
                           keys: &[Option<Arc<dyn PhysicalExpr>>]|
     -> Result<Option<MappedKeyExprs>> {
        match post_sort {
            None => Ok(Some(keys.to_vec())),
            Some(PostSort::Sort {
                sink: sort_sink,
                result_operators,
            }) => {
                if sort_sink.has_skip_or_fetch() {
                    return Ok(None);
                }
                Ok(Some(remap_keys_through_ops(
                    keys,
                    result_operators,
                    sort_sink.input_schema(),
                )?))
            }
            Some(PostSort::TopN { .. }) => Ok(None),
        }
    };

    match sink {
        Sink::Aggregate {
            sink: agg_sink,
            result_operators,
            post_sort,
        } => {
            if !agg_sink.is_grouped() || agg_sink.has_grouping_set() {
                return Ok(None);
            }
            let Some(after_agg_keys) = remap_post_sort(post_sort, stage_out_keys)? else {
                return Ok(None);
            };
            let agg_out_keys = remap_keys_through_ops(
                &after_agg_keys,
                result_operators,
                agg_sink.schema(),
            )?;
            let group_exprs = agg_sink.group_exprs();
            let mut pre_sink_keys = Vec::with_capacity(agg_out_keys.len());
            for key_opt in agg_out_keys {
                let mapped = key_opt.and_then(|expr| {
                    let out_col = expr.downcast_ref::<Column>()?;
                    let group_expr = group_exprs.get(out_col.index())?;
                    let in_col = group_expr.downcast_ref::<Column>()?;
                    let field = pre_sink_schema.fields().get(in_col.index())?;
                    Some(Arc::new(Column::new(field.name(), in_col.index()))
                        as Arc<dyn PhysicalExpr>)
                });
                pre_sink_keys.push(mapped);
            }
            Ok(Some(pre_sink_keys))
        }
        Sink::GroupCount {
            sink: gc_sink,
            result_operators,
            post_sort,
        } => {
            let Some(after_gc_keys) = remap_post_sort(post_sort, stage_out_keys)? else {
                return Ok(None);
            };
            let gc_out_keys = remap_keys_through_ops(
                &after_gc_keys,
                result_operators,
                gc_sink.schema(),
            )?;
            let mut pre_sink_keys = Vec::with_capacity(gc_out_keys.len());
            for key_opt in gc_out_keys {
                let mapped = key_opt.and_then(|expr| {
                    let out_col = expr.downcast_ref::<Column>()?;
                    if out_col.index() != 0 {
                        return None;
                    }
                    let field = pre_sink_schema.fields().get(gc_sink.key_index)?;
                    Some(Arc::new(Column::new(field.name(), gc_sink.key_index))
                        as Arc<dyn PhysicalExpr>)
                });
                pre_sink_keys.push(mapped);
            }
            Ok(Some(pre_sink_keys))
        }
        Sink::Sort {
            sink: sort_sink,
            result_operators,
        } => {
            if sort_sink.has_skip_or_fetch() {
                return Ok(None);
            }
            Ok(Some(remap_keys_through_ops(
                stage_out_keys,
                result_operators,
                sort_sink.input_schema(),
            )?))
        }
        Sink::Result => Ok(Some(stage_out_keys.to_vec())),
        Sink::Count { .. }
        | Sink::Window { .. }
        | Sink::TopN { .. }
        | Sink::Limit { .. }
        | Sink::LimitedDistinct { .. }
        | Sink::LimitedAggregate { .. }
        | Sink::HashJoinBuild(_) => Ok(None),
    }
}

fn remap_expr_to_build_input(
    expr: Arc<dyn PhysicalExpr>,
    output_projection: &[JoinOutputCol],
    payload_columns: &[usize],
    build_input_schema: &SchemaRef,
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut saw_col = false;
    let mut unmappable = false;
    let mapped = expr
        .transform_up(|node| {
            if let Some(col) = node.downcast_ref::<Column>() {
                saw_col = true;
                match output_projection[col.index()] {
                    JoinOutputCol::Build(payload_pos) => {
                        let build_col_idx = payload_columns[payload_pos];
                        return Ok(Transformed::yes(Arc::new(Column::new(
                            build_input_schema.field(build_col_idx).name(),
                            build_col_idx,
                        ))));
                    }
                    JoinOutputCol::Probe(_) | JoinOutputCol::Mark => {
                        unmappable = true;
                    }
                }
            }
            Ok(Transformed::no(node))
        })?
        .data;
    if !saw_col || unmappable {
        return Ok(None);
    }
    let has_subquery = mapped.exists(|e| Ok(e.is::<ScalarSubqueryExpr>()))?;
    if is_volatile(&mapped) || has_subquery {
        return Ok(None);
    }
    Ok(Some(mapped))
}

fn remap_probe_key_to_scan(
    mut expr: Arc<dyn PhysicalExpr>,
    preceding_ops: &[Operator],
    schemas: &[SchemaRef],
) -> Result<Option<Arc<dyn PhysicalExpr>>> {
    let mut crossed_residual_filter = false;
    for step in (0..preceding_ops.len()).rev() {
        let prev_schema = &schemas[step];
        match &preceding_ops[step] {
            Operator::Filter {
                projection: None, ..
            } => {
                crossed_residual_filter = true;
            }
            Operator::Filter {
                projection: Some(indices),
                ..
            } => {
                crossed_residual_filter = true;
                expr = expr
                    .transform_up(|node| {
                        if let Some(col) = node.downcast_ref::<Column>() {
                            let src_idx = indices[col.index()];
                            return Ok(Transformed::yes(Arc::new(Column::new(
                                prev_schema.field(src_idx).name(),
                                src_idx,
                            ))));
                        }
                        Ok(Transformed::no(node))
                    })?
                    .data;
            }
            Operator::Projection(projector) => {
                let proj_exprs = projector.projection().as_ref();
                expr = expr
                    .transform_up(|node| {
                        if let Some(col) = node.downcast_ref::<Column>() {
                            return Ok(Transformed::yes(Arc::clone(
                                &proj_exprs[col.index()].expr,
                            )));
                        }
                        Ok(Transformed::no(node))
                    })?
                    .data;
            }
            Operator::HashProbe(mid_probe) => {
                let allow_equijoin_sub = matches!(
                    mid_probe.kind,
                    ProbeJoinKind::Inner | ProbeJoinKind::BuildSemi
                ) && mid_probe.null_equality()
                    == NullEquality::NullEqualsNothing;
                if mid_probe.needs_build_emission() && !allow_equijoin_sub {
                    return Ok(None);
                }
                let mut unmappable = false;
                expr = expr
                    .transform_up(|node| {
                        if let Some(col) = node.downcast_ref::<Column>() {
                            match mid_probe.output_projection[col.index()] {
                                JoinOutputCol::Probe(p_idx) => {
                                    return Ok(Transformed::yes(Arc::new(Column::new(
                                        prev_schema.field(p_idx).name(),
                                        p_idx,
                                    ))));
                                }
                                JoinOutputCol::Build(b_idx) if allow_equijoin_sub => {
                                    if let Sink::HashJoinBuild(build_sink) =
                                        &mid_probe.build_pipeline.sink
                                    {
                                        let payload_col =
                                            build_sink.payload_columns()[b_idx];
                                        if let Some(k) =
                                            build_sink.key_exprs().iter().position(|ke| {
                                                ke.downcast_ref::<Column>().is_some_and(
                                                    |c| c.index() == payload_col,
                                                )
                                            })
                                        {
                                            let probe_key =
                                                &mid_probe.probe_key_exprs()[k];
                                            let out_dt = mid_probe
                                                .output_schema
                                                .field(col.index())
                                                .data_type();
                                            if probe_key
                                                .data_type(prev_schema)
                                                .is_ok_and(|dt| &dt == out_dt)
                                            {
                                                return Ok(Transformed::yes(Arc::clone(
                                                    probe_key,
                                                )));
                                            }
                                        }
                                    }
                                    unmappable = true;
                                }
                                JoinOutputCol::Build(_) | JoinOutputCol::Mark => {
                                    unmappable = true;
                                }
                            }
                        }
                        Ok(Transformed::no(node))
                    })?
                    .data;
                if unmappable {
                    return Ok(None);
                }
            }
        }
    }
    // Never push a potentially-fallible expression (e.g. `CAST(s AS BIGINT)`)
    // below an unpushed residual `Operator::Filter` that may guard it.
    if crossed_residual_filter && !expr.is::<Column>() {
        return Ok(None);
    }
    let has_subquery = expr.exists(|e| Ok(e.is::<ScalarSubqueryExpr>()))?;
    if is_volatile(&expr) || has_subquery {
        return Ok(None);
    }
    Ok(Some(expr))
}

async fn run_phase2_lane(
    phase2: Phase2Queue,
    measurement: Option<Arc<RunMetrics>>,
) -> Result<()> {
    let mut cancel_rx = phase2.cancel_rx();
    while let Some(Phase2Task {
        mut io,
        permit,
        filter_guard,
    }) = phase2.claim().await
    {
        loop {
            if phase2.is_cancelled() {
                return Ok(());
            }
            let io_fut = async {
                match &measurement {
                    Some(run) => Arc::clone(run).io(io).await,
                    None => io.await,
                }
            };
            let next = tokio::select! {
                biased;
                _ = cancel_rx.wait_for(|&c| c) => return Ok(()),
                res = io_fut => res?,
            };
            let Some(mut step) = next.plan()? else {
                break;
            };
            let mut morsels = step.take_morsels();
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            if let Some(morsel) = morsels.pop() {
                if !morsels.is_empty() || !ready.is_empty() || pending.is_some() {
                    return internal_err!(
                        "Expected a single decode-only Parquet morsel from Phase-2 planner"
                    );
                }
                phase2.publish_morsel(morsel, permit, filter_guard);
                break;
            }
            if ready.len() == 2 && pending.is_none() {
                let rg_filter = ready.pop().unwrap();
                phase2.publish_filter(rg_filter, permit, filter_guard);
                break;
            }
            if let Some(more_io) = pending {
                if !ready.is_empty() {
                    return internal_err!(
                        "Unexpected ready planner alongside Phase-2 pending I/O"
                    );
                }
                io = more_io;
                continue;
            }
            return internal_err!(
                "Unexpected MorselPlan from Phase-2 Parquet continuation"
            );
        }
    }
    Ok(())
}

struct SeedReleaseGuard(Option<Arc<SharedTopNThreshold>>);

impl Drop for SeedReleaseGuard {
    fn drop(&mut self) {
        if let Some(t) = self.0.take() {
            t.release_seed_gate();
        }
    }
}

struct LimitedDistinctSeedGuard(Option<Arc<SharedLimitedDistinct>>);

impl Drop for LimitedDistinctSeedGuard {
    fn drop(&mut self) {
        if let Some(ld) = self.0.take() {
            ld.release_seed();
        }
    }
}

struct FileWork {
    morselizer: Box<dyn Morselizer>,
    files: Arc<[PartitionedFile]>,
    next: AtomicUsize,
    publish: Publisher,
    measurement: Option<Arc<RunMetrics>>,
    topn_threshold: Option<Arc<SharedTopNThreshold>>,
    limited_distinct_seed: Option<Arc<SharedLimitedDistinct>>,
    seed_lanes: usize,
    has_custom_reader_factory: bool,
}

impl FileWork {
    async fn produce(&self, lane_id: usize) -> Result<()> {
        let is_seed_lane = lane_id < self.seed_lanes;
        if !is_seed_lane && let Some(t) = &self.topn_threshold {
            let mut cancel_rx = self.publish.cancel_rx();
            tokio::select! {
                biased;
                _ = cancel_rx.wait_for(|&c| c) => return Ok(()),
                () = t.wait_seed_gate() => {}
            }
        }
        let is_ld_seed_lane = lane_id == 0 && self.limited_distinct_seed.is_some();
        if lane_id > 0
            && let Some(ld) = &self.limited_distinct_seed
        {
            let mut cancel_rx = self.publish.cancel_rx();
            tokio::select! {
                biased;
                _ = cancel_rx.wait_for(|&c| c) => return Ok(()),
                () = ld.wait_seed() => {}
            }
        }
        let _seed_guard =
            is_seed_lane.then(|| SeedReleaseGuard(self.topn_threshold.clone()));
        let _ld_seed_guard = is_ld_seed_lane
            .then(|| LimitedDistinctSeedGuard(self.limited_distinct_seed.clone()));
        while !self.publish.is_cancelled() {
            let Some(file) = self.files.get(self.next.fetch_add(1, Ordering::Relaxed))
            else {
                break;
            };
            let published = self
                .produce_file(file, is_seed_lane, is_ld_seed_lane)
                .await
                .map_err(|error| {
                    error.context(format!(
                        "Planning Parquet morsels for {}",
                        file.object_meta.location
                    ))
                })?;
            if self.publish.is_cancelled() {
                break;
            }
            if is_seed_lane
                && !published
                && let Some(t) = &self.topn_threshold
                && !t.is_seed_released()
            {
                t.on_seed_rg_completed();
            }
            // Files pruned without publishing a reader may not suspend in I/O.
            tokio::task::coop::consume_budget().await;
        }
        Ok(())
    }

    async fn produce_file(
        &self,
        file: &PartitionedFile,
        is_seed_lane: bool,
        is_ld_seed_lane: bool,
    ) -> Result<bool> {
        let mut cancel_rx = self.publish.cancel_rx();
        let mut planner = self.morselizer.plan_file(file.clone())?;
        let mut published_any = false;
        while !self.publish.is_cancelled() {
            let Some(mut step) = planner.plan()? else {
                break;
            };
            let mut morsels = step.take_morsels();
            let mut ready = step.take_ready_planners();
            let pending = step.take_pending_planner();
            if ready.len() == 2 && morsels.is_empty() && pending.is_none() {
                let rg_filter = ready.pop().unwrap();
                let file_continuation = ready.pop().unwrap();
                if !self.publish.send_filter(rg_filter).await {
                    return Ok(published_any);
                }
                published_any = true;
                if is_ld_seed_lane
                    && !self.has_custom_reader_factory
                    && let Some(ld) = &self.limited_distinct_seed
                {
                    tokio::select! {
                        biased;
                        _ = cancel_rx.wait_for(|&c| c) => return Ok(published_any),
                        () = ld.wait_seed() => {}
                    }
                }
                if is_seed_lane
                    && !self.has_custom_reader_factory
                    && let Some(t) = &self.topn_threshold
                    && !t.is_seed_released()
                {
                    tokio::select! {
                        biased;
                        _ = cancel_rx.wait_for(|&c| c) => return Ok(published_any),
                        () = t.wait_seed_gate() => {}
                    }
                }
                planner = file_continuation;
                continue;
            }
            if morsels.len() > 1 || ready.len() + usize::from(pending.is_some()) > 1 {
                return internal_err!(
                    "Expected at most one Parquet reader and one file continuation per step"
                );
            }
            if let Some(morsel) = morsels.pop() {
                if !self.publish.send(morsel).await {
                    return Ok(published_any);
                }
                published_any = true;
                if is_ld_seed_lane
                    && !self.has_custom_reader_factory
                    && let Some(ld) = &self.limited_distinct_seed
                {
                    tokio::select! {
                        biased;
                        _ = cancel_rx.wait_for(|&c| c) => return Ok(published_any),
                        () = ld.wait_seed() => {}
                    }
                }
                if is_seed_lane
                    && !self.has_custom_reader_factory
                    && let Some(t) = &self.topn_threshold
                    && !t.is_seed_released()
                {
                    tokio::select! {
                        biased;
                        _ = cancel_rx.wait_for(|&c| c) => return Ok(published_any),
                        () = t.wait_seed_gate() => {}
                    }
                }
            }
            planner = if let Some(io) = pending {
                let io_fut = async {
                    match &self.measurement {
                        Some(run) => Arc::clone(run).io(io).await,
                        None => io.await,
                    }
                };
                tokio::select! {
                    biased;
                    _ = cancel_rx.wait_for(|&c| c) => return Ok(published_any),
                    res = io_fut => res?,
                }
            } else if let Some(next) = ready.pop() {
                next
            } else {
                break;
            };
        }
        Ok(published_any)
    }
}
