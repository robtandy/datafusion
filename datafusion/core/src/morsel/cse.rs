// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Common Subplan Elimination (CSE) & Shared Scan analysis for [`super::MorselQueryPlanner`].
//!
//! Detects duplicate pure (non-volatile) subplans across the logical query tree
//! (including uncorrelated scalar subqueries), covering:
//! 1. Exact structural matches ignoring `SubqueryAlias` and output aliases,
//! 2. Projection-subsumed `Join` subtrees whose scans/filters/joins are
//!    identical and differ only in column pruning,
//! 3. Filter-factored Stage CSE for repeated expensive subplans (`Aggregate`,
//!    `Join`, `Union`, `Window`, `Distinct`, `Sort`) differing only in pushed-down
//!    pure predicates on pullable columns, and
//! 4. Multi-consumer shared table scans over the same `Parquet` / `MemTable`
//!    source with union projection and combined disjunctive scan predicate.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::DataType;
use datafusion_common::tree_node::{Transformed, TreeNode, TreeNodeRecursion};
use datafusion_common::{
    Column, DFSchema, JoinConstraint, JoinType, NullEquality, ScalarValue, TableReference,
};
use datafusion_expr::expr::{BinaryExpr, Sort as SortExpr};
use datafusion_expr::logical_plan::{
    Aggregate, Distinct, FetchType, Filter, Join, Limit, MaterializedCteId,
    MaterializedCtePlan, Projection, SkipType, Sort, SubqueryAlias, TableScan,
    TableScanBuilder, Union, Window,
};
use datafusion_expr::{Expr, LogicalPlan, Operator, Subquery};
use indexmap::IndexMap;

use crate::datasource::{MemTable, source_as_provider};

/// Interned identifier for an exact canonical pure logical subplan.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ExactId(usize);

/// Interned identifier for a projection-stripped join relation tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct JoinRelId(usize);

/// Interned identifier for a filter-stripped canonical subplan skeleton.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SkeletonId(usize);

/// Provenance of a column inside a projection-stripped join subtree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct ColOrigin {
    leaf_idx: usize,
    src_col: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExactNode {
    TableScan {
        provider_ptr: usize,
        table_name: TableReference,
        projection: Vec<usize>,
        filters: Vec<Expr>,
        fetch: Option<usize>,
        skip: Option<usize>,
        output_types: Vec<(DataType, bool)>,
    },
    EmptyRelation {
        produce_one_row: bool,
        output_types: Vec<(DataType, bool)>,
    },
    Values {
        rows: Vec<Vec<Expr>>,
        output_types: Vec<(DataType, bool)>,
    },
    Filter {
        input: ExactId,
        predicate: Expr,
    },
    Projection {
        input: ExactId,
        exprs: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
    },
    Aggregate {
        input: ExactId,
        group_expr: Vec<Expr>,
        aggr_expr: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
    },
    Window {
        input: ExactId,
        window_expr: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
    },
    DistinctAll {
        input: ExactId,
    },
    Join {
        left: ExactId,
        right: ExactId,
        join_type: JoinType,
        join_constraint: JoinConstraint,
        null_equality: NullEquality,
        null_aware: bool,
        on: Vec<(Expr, Expr)>,
        filter: Option<Expr>,
    },
    Sort {
        input: ExactId,
        expr: Vec<SortExpr>,
        fetch: Option<usize>,
    },
    Limit {
        input: ExactId,
        skip: usize,
        fetch: Option<usize>,
    },
    Union {
        inputs: Vec<ExactId>,
        output_types: Vec<(DataType, bool)>,
    },
    MaterializedCteScan {
        scope_id: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum JoinRelNode {
    TableScan {
        leaf_idx: usize,
        provider_ptr: usize,
        table_name: TableReference,
        filters: Vec<Expr>,
        fetch: Option<usize>,
        skip: Option<usize>,
    },
    OpaqueLeaf {
        leaf_idx: usize,
        exact_id: ExactId,
    },
    Filter {
        input: JoinRelId,
        predicate: Expr,
    },
    Join {
        left: JoinRelId,
        right: JoinRelId,
        join_type: JoinType,
        join_constraint: JoinConstraint,
        null_equality: NullEquality,
        null_aware: bool,
        on: Vec<(Expr, Expr)>,
        filter: Option<Expr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SkeletonNode {
    TableScan {
        provider_ptr: usize,
        table_name: TableReference,
        projection: Vec<usize>,
        fetch: Option<usize>,
        skip: Option<usize>,
        output_types: Vec<(DataType, bool)>,
    },
    EmptyRelation {
        produce_one_row: bool,
        output_types: Vec<(DataType, bool)>,
    },
    Values {
        rows: Vec<Vec<Expr>>,
        output_types: Vec<(DataType, bool)>,
    },
    Projection {
        input: SkeletonId,
        exprs: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
        pinned: Vec<Expr>,
    },
    Aggregate {
        input: SkeletonId,
        group_expr: Vec<Expr>,
        aggr_expr: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
        pinned: Vec<Expr>,
    },
    Window {
        input: SkeletonId,
        window_expr: Vec<Expr>,
        output_types: Vec<(DataType, bool)>,
        pinned: Vec<Expr>,
    },
    DistinctAll {
        input: SkeletonId,
    },
    Join {
        left: SkeletonId,
        right: SkeletonId,
        join_type: JoinType,
        join_constraint: JoinConstraint,
        null_equality: NullEquality,
        null_aware: bool,
        on: Vec<(Expr, Expr)>,
        filter: Option<Expr>,
        left_pinned: Vec<Expr>,
        right_pinned: Vec<Expr>,
    },
    Sort {
        input: SkeletonId,
        expr: Vec<SortExpr>,
        fetch: Option<usize>,
        pinned: Vec<Expr>,
    },
    Limit {
        input: SkeletonId,
        skip: usize,
        fetch: Option<usize>,
        pinned: Vec<Expr>,
    },
    Union {
        inputs: Vec<SkeletonId>,
        output_types: Vec<(DataType, bool)>,
        branch_pinned: Vec<Vec<Expr>>,
    },
    MaterializedCteScan {
        scope_id: usize,
    },
}

/// Exact origin of a pullable filter conjunct inside a filter-stripped skeleton.
/// `slot_path` is built bottom-up (each parent pushes its child index), so
/// reversing `slot_path` yields the top-down path from the matched root to the
/// filter slot.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ConjunctOrigin {
    slot_path: Vec<u16>,
    slot_canon_expr: Expr,
}

#[derive(Debug, Clone)]
struct PullableConjunct {
    /// Canonical expression in the current node's output column coordinates (`@idx`).
    canon_expr: Expr,
    origins: Vec<ConjunctOrigin>,
}

#[derive(Debug, Clone)]
struct SkeletonInfo {
    skeleton_id: SkeletonId,
    pullable: Vec<PullableConjunct>,
}

#[derive(Debug, Clone)]
struct JoinRelInfo {
    rel_id: JoinRelId,
    provenance: Vec<ColOrigin>,
    output_types: Vec<(DataType, bool)>,
}

#[derive(Debug, Clone)]
struct NodeAnalysis {
    exact_id: ExactId,
    has_blocking: bool,
    has_join: bool,
    join_rel: Option<JoinRelInfo>,
    skeleton: Option<SkeletonInfo>,
}

type JoinRelSuperset<'plan> = (&'plan LogicalPlan, HashMap<usize, Option<Vec<usize>>>);

/// Per-branch metadata for a multi-consumer shared table scan, used by the
/// planner's cost / RG-pruning / projection-bloat guard.
#[derive(Debug, Clone)]
pub(super) struct SharedScanBranchSpec {
    /// Projected source column indices of this branch (`TableScan.projection`).
    pub(super) projection: Vec<usize>,
    /// Optional branch filter predicate expressed in full-table source column
    /// coordinates (`@src_col`).
    #[cfg_attr(not(feature = "parquet"), expect(dead_code))]
    pub(super) predicate: Option<Expr>,
}

/// Strategy used to materialize and consume a CSE group.
#[derive(Debug, Clone)]
pub(super) enum CseKind {
    /// Exact structural CSE or projection-subsumed Join CSE.
    Structural {
        /// When `Some`, selects columns from `representative`'s output schema
        /// to produce this occurrence's narrower output.
        col_mapping: Option<Vec<usize>>,
    },
    /// Filter-factored Stage CSE: `shared_plan` is the rewritten logical
    /// subplan with combined disjunctive predicates pushed into varying filter
    /// slots; `residual_filter` (in `@idx` coordinates of `shared_plan`'s
    /// output schema) is applied on top of `StageSource` for this consumer.
    FilterFactored {
        shared_plan: Arc<LogicalPlan>,
        residual_filter: Option<Expr>,
        widened_to_unfiltered: bool,
    },
    /// Multi-consumer Shared Table Scan: `shared_scan_plan` is a synthetic
    /// `Filter(P_union) -> TableScan(T, projection=U)` (or bare `TableScan`
    /// if unfiltered); `col_mapping` projects `U -> scan_i.projection` before
    /// consumer `i`'s existing `Filter` nodes run.
    SharedScan {
        shared_scan_plan: Arc<LogicalPlan>,
        col_mapping: Vec<usize>,
        branch_specs: Arc<Vec<SharedScanBranchSpec>>,
        /// Filter node pointers directly above `TableScan` already identically
        /// enforced by `shared_scan_plan` that may be skipped on this consumer.
        redundant_filter_ptrs: HashSet<usize>,
        is_mem_table: bool,
    },
}

/// Assignment for one logical node participating in a deduplicated CSE stage.
#[derive(Debug, Clone)]
pub(super) struct CseOccurrence<'plan> {
    pub(super) group_id: usize,
    pub(super) representative: &'plan LogicalPlan,
    pub(super) kind: CseKind,
    /// Number of unshadowed occurrences of this CSE group across the DAG.
    pub(super) consumer_count: usize,
    /// True if at least one occurrence sits beneath a filtered outer join.
    pub(super) any_under_filtered_outer_join: bool,
    /// True if every occurrence sits beneath a filtered outer join.
    pub(super) all_under_filtered_outer_join: bool,
}

/// Read-only CSE lookup table built once per `MorselQueryPlanner::try_lower`.
#[derive(Debug, Default)]
pub(super) struct CsePlan<'plan> {
    /// Keyed by `node as *const LogicalPlan as usize`.
    occurrences: HashMap<usize, CseOccurrence<'plan>>,
}

impl<'plan> CsePlan<'plan> {
    pub(super) fn analyze(root: &'plan LogicalPlan) -> Self {
        let mut analyzer = Analyzer::default();
        analyzer.analyze_plan(root);
        let occurrences = analyzer.select_cse_groups(root);
        Self { occurrences }
    }

    pub(super) fn lookup(&self, node: &LogicalPlan) -> Option<&CseOccurrence<'plan>> {
        self.occurrences.get(&plan_ptr(node))
    }
}

#[derive(Default)]
#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
struct Analyzer<'plan> {
    exact_intern: HashMap<ExactNode, ExactId>,
    join_rel_intern: HashMap<JoinRelNode, JoinRelId>,
    skeleton_intern: HashMap<SkeletonNode, SkeletonId>,
    nodes: HashMap<usize, NodeAnalysis>,
    /// Canonical `ExactId` per unique uncorrelated scalar subquery (or `None` if impure).
    subquery_canon: HashMap<Subquery, Option<ExactId>>,
    /// First-seen borrowed AST root for each unique uncorrelated scalar subquery.
    subquery_roots: HashMap<Subquery, &'plan LogicalPlan>,
    cte_scopes: HashMap<MaterializedCteId, usize>,
    next_cte_scope: usize,
}

fn schema_types(schema: &DFSchema) -> Vec<(DataType, bool)> {
    schema
        .as_arrow()
        .fields()
        .iter()
        .map(|f| (f.data_type().clone(), f.is_nullable()))
        .collect()
}

fn plan_ptr(plan: &LogicalPlan) -> usize {
    std::ptr::from_ref(plan).addr()
}

fn strip_alias(mut expr: &Expr) -> &Expr {
    while let Expr::Alias(alias) = expr {
        expr = &alias.expr;
    }
    expr
}

fn is_trivially_true_filter(expr: &Expr) -> bool {
    match strip_alias(expr) {
        Expr::Literal(ScalarValue::Boolean(Some(true)), _) => true,
        Expr::BinaryExpr(bin) if bin.op == Operator::And => {
            is_trivially_true_filter(&bin.left) && is_trivially_true_filter(&bin.right)
        }
        _ => false,
    }
}

fn is_column_only_projection(proj: &Projection) -> bool {
    proj.expr
        .iter()
        .all(|e| matches!(strip_alias(e), Expr::Column(_)))
}

fn unwrap_aliases_and_col_projs(mut plan: &LogicalPlan) -> &LogicalPlan {
    loop {
        match plan {
            LogicalPlan::SubqueryAlias(alias) => plan = &alias.input,
            LogicalPlan::Projection(proj) if is_column_only_projection(proj) => {
                plan = &proj.input;
            }
            _ => return plan,
        }
    }
}

/// Borrow every top-level expression directly attached to `plan` with lifetime `'plan`.
fn for_each_plan_expr<'plan>(plan: &'plan LogicalPlan, mut f: impl FnMut(&'plan Expr)) {
    match plan {
        LogicalPlan::Filter(filter) => f(&filter.predicate),
        LogicalPlan::Projection(proj) => {
            for e in &proj.expr {
                f(e);
            }
        }
        LogicalPlan::Aggregate(agg) => {
            for e in &agg.group_expr {
                f(e);
            }
            for e in &agg.aggr_expr {
                f(e);
            }
        }
        LogicalPlan::Window(window) => {
            for e in &window.window_expr {
                f(e);
            }
        }
        LogicalPlan::Join(join) => {
            for (l, r) in &join.on {
                f(l);
                f(r);
            }
            if let Some(filter) = &join.filter {
                f(filter);
            }
        }
        LogicalPlan::Sort(sort) => {
            for s in &sort.expr {
                f(&s.expr);
            }
        }
        LogicalPlan::TableScan(scan) => {
            for e in &scan.filters {
                f(e);
            }
        }
        LogicalPlan::Values(values) => {
            for row in &values.values {
                for e in row {
                    f(e);
                }
            }
        }
        _ => {}
    }
}

/// Borrow every uncorrelated `Expr::ScalarSubquery` directly inside `plan`'s expressions.
fn for_each_scalar_subquery<'plan>(
    plan: &'plan LogicalPlan,
    mut f: impl FnMut(&'plan Subquery),
) {
    for_each_plan_expr(plan, |expr| {
        let _ = expr.apply(|e| {
            if let Expr::ScalarSubquery(sq) = e
                && sq.outer_ref_columns.is_empty()
            {
                f(sq);
            }
            Ok(TreeNodeRecursion::Continue)
        });
    });
}

/// Returns true if `plan` contains any non-trivial `Filter`, `TableScan` filter,
/// or `Join` filter outside other occurrences of the SAME candidate
/// (`self_exact_id` / `self_join_rel_id` / `self_skeleton_id`). Filters inside
/// *other* eligible CSE subplans (such as a duplicated selective dimension
/// subquery) remain visible.
fn subtree_has_filter_excluding_candidate(
    plan: &LogicalPlan,
    analyzer: &Analyzer<'_>,
    self_exact_id: ExactId,
    self_join_rel_id: Option<JoinRelId>,
    self_skeleton_id: Option<SkeletonId>,
) -> bool {
    let mut found_filter = false;
    let mut found_external_scan = false;
    let _ = plan.apply(|node| {
        let ptr = plan_ptr(node);
        if let Some(info) = analyzer.nodes.get(&ptr)
            && (info.exact_id == self_exact_id
                || self_join_rel_id.is_some_and(|rel_id| {
                    info.join_rel.as_ref().is_some_and(|jr| jr.rel_id == rel_id)
                })
                || self_skeleton_id.is_some_and(|skel_id| {
                    !matches!(node, LogicalPlan::Filter(_))
                        && info
                            .skeleton
                            .as_ref()
                            .is_some_and(|sk| sk.skeleton_id == skel_id)
                }))
        {
            return Ok(TreeNodeRecursion::Jump);
        }
        match node {
            LogicalPlan::Filter(filter)
                if !is_trivially_true_filter(&filter.predicate) =>
            {
                found_filter = true;
            }
            LogicalPlan::TableScan(scan) => {
                found_external_scan = true;
                if scan.filters.iter().any(|f| !is_trivially_true_filter(f)) {
                    found_filter = true;
                }
            }
            LogicalPlan::Join(join)
                if join
                    .filter
                    .as_ref()
                    .is_some_and(|f| !is_trivially_true_filter(f)) =>
            {
                found_filter = true;
            }
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(_)) => {
                return Ok(TreeNodeRecursion::Jump);
            }
            _ => {}
        }
        if found_filter && (self_skeleton_id.is_none() || found_external_scan) {
            return Ok(TreeNodeRecursion::Stop);
        }
        Ok(TreeNodeRecursion::Continue)
    });
    if self_skeleton_id.is_some() {
        found_filter && found_external_scan
    } else {
        found_filter
    }
}

fn split_logical_conjuncts<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) {
    match strip_alias(expr) {
        Expr::BinaryExpr(bin) if bin.op == Operator::And => {
            split_logical_conjuncts(&bin.left, out);
            split_logical_conjuncts(&bin.right, out);
        }
        other => out.push(other),
    }
}

fn parse_canon_col_idx(col: &Column) -> Option<usize> {
    if col.relation.is_some() {
        return None;
    }
    col.name.strip_prefix('@')?.parse::<usize>().ok()
}

/// Canonicalize a pure filter expression without subqueries (for filter
/// factoring and shared table scan predicate algebra).
fn canonicalize_pure_filter_expr(
    expr: &Expr,
    resolve_col: &dyn Fn(&Column) -> Option<usize>,
) -> Option<Expr> {
    let mut valid = true;
    let transformed = expr
        .clone()
        .transform_up(|e| {
            if !valid {
                return Ok(Transformed::no(e));
            }
            if e.is_volatile_node() {
                valid = false;
                return Ok(Transformed::no(e));
            }
            match e {
                Expr::OuterReferenceColumn(_, _)
                | Expr::Exists(_)
                | Expr::InSubquery(_)
                | Expr::ScalarSubquery(_)
                | Expr::Placeholder(_) => {
                    valid = false;
                    Ok(Transformed::no(e))
                }
                Expr::Alias(alias) => Ok(Transformed::yes(*alias.expr)),
                Expr::Column(col) => {
                    if let Some(idx) = resolve_col(&col) {
                        Ok(Transformed::yes(Expr::Column(Column::new_unqualified(
                            format!("@{idx}"),
                        ))))
                    } else {
                        valid = false;
                        Ok(Transformed::no(Expr::Column(col)))
                    }
                }
                other => Ok(Transformed::no(other)),
            }
        })
        .ok()?;
    valid.then_some(transformed.data)
}

/// Remap canonical `@idx` column references inside `expr` via `remap`.
/// Returns `None` if any referenced `@idx` cannot be mapped.
fn remap_canon_expr(expr: &Expr, remap: &dyn Fn(usize) -> Option<usize>) -> Option<Expr> {
    let mut ok = true;
    let transformed = expr
        .clone()
        .transform_up(|e| {
            if !ok {
                return Ok(Transformed::no(e));
            }
            if let Expr::Column(col) = &e {
                let Some(idx) = parse_canon_col_idx(col) else {
                    ok = false;
                    return Ok(Transformed::no(e));
                };
                let Some(new_idx) = remap(idx) else {
                    ok = false;
                    return Ok(Transformed::no(e));
                };
                return Ok(Transformed::yes(Expr::Column(Column::new_unqualified(
                    format!("@{new_idx}"),
                ))));
            }
            Ok(Transformed::no(e))
        })
        .ok()?;
    ok.then_some(transformed.data)
}

/// Resolve canonical `@idx` columns in `expr` into qualified `DFSchema` columns.
pub(super) fn resolve_canon_expr_to_dfschema(
    expr: &Expr,
    schema: &DFSchema,
) -> Option<Expr> {
    let mut ok = true;
    let transformed = expr
        .clone()
        .transform_up(|e| {
            if !ok {
                return Ok(Transformed::no(e));
            }
            if let Expr::Column(col) = &e {
                let Some(idx) = parse_canon_col_idx(col) else {
                    ok = false;
                    return Ok(Transformed::no(e));
                };
                if idx >= schema.fields().len() {
                    ok = false;
                    return Ok(Transformed::no(e));
                }
                let (qual, field) = schema.qualified_field(idx);
                return Ok(Transformed::yes(Expr::Column(Column::new(
                    qual.cloned(),
                    field.name(),
                ))));
            }
            Ok(Transformed::no(e))
        })
        .ok()?;
    ok.then_some(transformed.data)
}

fn sort_and_dedup_exprs(mut exprs: Vec<Expr>) -> Vec<Expr> {
    exprs.sort_by_cached_key(|e| format!("{e:?}"));
    exprs.dedup();
    exprs
}

fn push_slot_child(mut pc: PullableConjunct, child_idx: u16) -> PullableConjunct {
    for orig in &mut pc.origins {
        orig.slot_path.push(child_idx);
    }
    pc
}

impl<'plan> Analyzer<'plan> {
    fn intern_exact(&mut self, node: ExactNode) -> ExactId {
        if let Some(&id) = self.exact_intern.get(&node) {
            return id;
        }
        let id = ExactId(self.exact_intern.len());
        self.exact_intern.insert(node, id);
        id
    }

    fn intern_join_rel(&mut self, node: JoinRelNode) -> JoinRelId {
        if let Some(&id) = self.join_rel_intern.get(&node) {
            return id;
        }
        let id = JoinRelId(self.join_rel_intern.len());
        self.join_rel_intern.insert(node, id);
        id
    }

    fn intern_skeleton(&mut self, node: SkeletonNode) -> SkeletonId {
        if let Some(&id) = self.skeleton_intern.get(&node) {
            return id;
        }
        let id = SkeletonId(self.skeleton_intern.len());
        self.skeleton_intern.insert(node, id);
        id
    }

    fn ensure_scalar_subquery_analyzed(&mut self, sq: &'plan Subquery) {
        if self.subquery_canon.contains_key(sq) {
            return;
        }
        let sub_root: &'plan LogicalPlan = sq.subquery.as_ref();
        self.subquery_roots.entry(sq.clone()).or_insert(sub_root);
        let res = self.analyze_plan(sub_root).map(|a| a.exact_id);
        self.subquery_canon.insert(sq.clone(), res);
    }

    /// Canonicalize an expression by checking purity (no volatile functions, no
    /// correlated outer refs), stripping `Expr::Alias`, replacing uncorrelated
    /// scalar subqueries with canonical placeholders, and rewriting every
    /// `Expr::Column` via `resolve_col`.
    ///
    /// Callers must call `ensure_scalar_subquery_analyzed` on all subqueries in
    /// `expr` beforehand so `self.subquery_canon` is populated.
    fn canonicalize_expr(
        &self,
        expr: &Expr,
        resolve_col: &dyn Fn(&Column) -> Option<String>,
    ) -> Option<Expr> {
        let mut valid = true;
        let transformed = expr
            .clone()
            .transform_up(|e| {
                if !valid {
                    return Ok(Transformed::no(e));
                }
                if e.is_volatile_node() {
                    valid = false;
                    return Ok(Transformed::no(e));
                }
                match e {
                    Expr::OuterReferenceColumn(_, _)
                    | Expr::Exists(_)
                    | Expr::InSubquery(_)
                    | Expr::Placeholder(_) => {
                        valid = false;
                        Ok(Transformed::no(e))
                    }
                    Expr::Alias(alias) => Ok(Transformed::yes(*alias.expr)),
                    Expr::ScalarSubquery(sq) => {
                        if let Some(Some(sq_id)) = self.subquery_canon.get(&sq) {
                            Ok(Transformed::yes(Expr::Column(Column::new_unqualified(
                                format!("__sq_{}", sq_id.0),
                            ))))
                        } else {
                            valid = false;
                            Ok(Transformed::no(Expr::ScalarSubquery(sq)))
                        }
                    }
                    Expr::Column(col) => {
                        if let Some(canon) = resolve_col(&col) {
                            Ok(Transformed::yes(Expr::Column(Column::new_unqualified(
                                canon,
                            ))))
                        } else {
                            valid = false;
                            Ok(Transformed::no(Expr::Column(col)))
                        }
                    }
                    other => Ok(Transformed::no(other)),
                }
            })
            .ok()?;
        valid.then_some(transformed.data)
    }

    fn canonicalize_expr_with_schema(
        &self,
        expr: &Expr,
        schema: &DFSchema,
    ) -> Option<Expr> {
        self.canonicalize_expr(expr, &|col| {
            schema
                .index_of_column(col)
                .ok()
                .map(|idx| format!("@{idx}"))
        })
    }

    fn analyze_plan(&mut self, plan: &'plan LogicalPlan) -> Option<NodeAnalysis> {
        let ptr = plan_ptr(plan);
        if let Some(existing) = self.nodes.get(&ptr) {
            return Some(existing.clone());
        }

        // Always analyze reachable uncorrelated scalar subqueries on this node
        // first, even if this node itself turns out to be impure (e.g. volatile).
        let mut sqs: Vec<&'plan Subquery> = Vec::new();
        for_each_scalar_subquery(plan, |sq| sqs.push(sq));
        for sq in sqs {
            self.ensure_scalar_subquery_analyzed(sq);
        }

        let analysis = match plan {
            LogicalPlan::SubqueryAlias(alias) => {
                // Transparent: analyze input, do NOT register alias itself in `self.nodes`.
                return self.analyze_plan(&alias.input);
            }
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) => {
                let scans = cte.scans().ok()?;
                if scans.is_empty() {
                    return self.analyze_plan(cte.continuation());
                }
                let _ = self.analyze_plan(cte.body());
                let scope_id = self.next_cte_scope;
                self.next_cte_scope += 1;
                let prev = self.cte_scopes.insert(cte.id, scope_id);
                let cont = self.analyze_plan(cte.continuation());
                match prev {
                    Some(old) => {
                        self.cte_scopes.insert(cte.id, old);
                    }
                    None => {
                        self.cte_scopes.remove(&cte.id);
                    }
                }
                return cont;
            }
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Scan(scan)) => {
                let scope_id = *self.cte_scopes.get(&scan.id)?;
                let exact_id =
                    self.intern_exact(ExactNode::MaterializedCteScan { scope_id });
                let skeleton_id =
                    self.intern_skeleton(SkeletonNode::MaterializedCteScan { scope_id });
                NodeAnalysis {
                    exact_id,
                    has_blocking: false,
                    has_join: false,
                    join_rel: None,
                    skeleton: Some(SkeletonInfo {
                        skeleton_id,
                        pullable: Vec::new(),
                    }),
                }
            }
            LogicalPlan::TableScan(scan) => {
                if !scan.statistics_requests.is_empty() {
                    return None;
                }
                let provider = source_as_provider(&scan.source).ok()?;
                let provider_ptr = Arc::as_ptr(&provider).cast::<()>().addr();
                let is_mem_table = provider.downcast_ref::<MemTable>().is_some();
                #[cfg(feature = "parquet")]
                let is_listing_table = provider
                    .downcast_ref::<crate::datasource::listing::ListingTable>()
                    .is_some();
                #[cfg(not(feature = "parquet"))]
                let is_listing_table = false;
                let full_schema = DFSchema::try_from_qualified_schema(
                    scan.table_name.clone(),
                    &scan.source.schema(),
                )
                .ok()?;
                let mut filters = Vec::with_capacity(scan.filters.len());
                for f in &scan.filters {
                    filters.push(self.canonicalize_expr_with_schema(f, &full_schema)?);
                }
                let projection = match &scan.projection {
                    Some(p) => p.clone(),
                    None => (0..scan.source.schema().fields().len()).collect(),
                };
                let output_types = schema_types(&scan.projected_schema);
                let exact_id = self.intern_exact(ExactNode::TableScan {
                    provider_ptr,
                    table_name: scan.table_name.clone(),
                    projection: projection.clone(),
                    filters,
                    fetch: scan.fetch,
                    skip: scan.skip,
                    output_types: output_types.clone(),
                });
                let skeleton =
                    if is_listing_table || (is_mem_table && scan.filters.is_empty()) {
                        let skeleton_id = self.intern_skeleton(SkeletonNode::TableScan {
                            provider_ptr,
                            table_name: scan.table_name.clone(),
                            projection,
                            fetch: scan.fetch,
                            skip: scan.skip,
                            output_types,
                        });
                        Some(SkeletonInfo {
                            skeleton_id,
                            pullable: Vec::new(),
                        })
                    } else {
                        None
                    };
                NodeAnalysis {
                    exact_id,
                    has_blocking: false,
                    has_join: false,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::EmptyRelation(empty) => {
                let output_types = schema_types(&empty.schema);
                let exact_id = self.intern_exact(ExactNode::EmptyRelation {
                    produce_one_row: empty.produce_one_row,
                    output_types: output_types.clone(),
                });
                let skeleton_id = self.intern_skeleton(SkeletonNode::EmptyRelation {
                    produce_one_row: empty.produce_one_row,
                    output_types,
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: false,
                    has_join: false,
                    join_rel: None,
                    skeleton: Some(SkeletonInfo {
                        skeleton_id,
                        pullable: Vec::new(),
                    }),
                }
            }
            LogicalPlan::Values(values) => {
                let mut rows = Vec::with_capacity(values.values.len());
                for row in &values.values {
                    let mut canon_row = Vec::with_capacity(row.len());
                    for expr in row {
                        canon_row.push(
                            self.canonicalize_expr_with_schema(expr, &values.schema)?,
                        );
                    }
                    rows.push(canon_row);
                }
                let output_types = schema_types(&values.schema);
                let exact_id = self.intern_exact(ExactNode::Values {
                    rows: rows.clone(),
                    output_types: output_types.clone(),
                });
                let skeleton_id =
                    self.intern_skeleton(SkeletonNode::Values { rows, output_types });
                NodeAnalysis {
                    exact_id,
                    has_blocking: false,
                    has_join: false,
                    join_rel: None,
                    skeleton: Some(SkeletonInfo {
                        skeleton_id,
                        pullable: Vec::new(),
                    }),
                }
            }
            LogicalPlan::Filter(filter) => {
                let child = self.analyze_plan(&filter.input);
                let pred = self.canonicalize_expr_with_schema(
                    &filter.predicate,
                    filter.input.schema(),
                );
                let (pred, child) = (pred?, child?);
                let exact_id = self.intern_exact(ExactNode::Filter {
                    input: child.exact_id,
                    predicate: pred,
                });
                let skeleton = child.skeleton.and_then(|mut child_skel| {
                    let mut raw_conjuncts = Vec::new();
                    split_logical_conjuncts(&filter.predicate, &mut raw_conjuncts);
                    let in_schema = filter.input.schema();
                    for c in raw_conjuncts {
                        if is_trivially_true_filter(c) {
                            continue;
                        }
                        let canon = canonicalize_pure_filter_expr(c, &|col| {
                            in_schema.index_of_column(col).ok()
                        })?;
                        child_skel.pullable.push(PullableConjunct {
                            canon_expr: canon.clone(),
                            origins: vec![ConjunctOrigin {
                                slot_path: Vec::new(),
                                slot_canon_expr: canon,
                            }],
                        });
                    }
                    Some(child_skel)
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: child.has_blocking,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Projection(proj) => {
                let child = self.analyze_plan(&proj.input)?;
                let mut exprs = Vec::with_capacity(proj.expr.len());
                for e in &proj.expr {
                    exprs.push(
                        self.canonicalize_expr_with_schema(e, proj.input.schema())?,
                    );
                }
                let output_types = schema_types(&proj.schema);
                let exact_id = self.intern_exact(ExactNode::Projection {
                    input: child.exact_id,
                    exprs: exprs.clone(),
                    output_types: output_types.clone(),
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    let mut in_to_out: HashMap<usize, usize> = HashMap::new();
                    for (out_idx, e) in exprs.iter().enumerate() {
                        if let Expr::Column(col) = strip_alias(e)
                            && let Some(in_idx) = parse_canon_col_idx(col)
                        {
                            in_to_out.entry(in_idx).or_insert(out_idx);
                        }
                    }
                    let mut pulled = Vec::new();
                    let mut pinned = Vec::new();
                    for pc in child_skel.pullable {
                        if let Some(remapped) = remap_canon_expr(&pc.canon_expr, &|idx| {
                            in_to_out.get(&idx).copied()
                        }) {
                            let mut next = push_slot_child(pc, 0);
                            next.canon_expr = remapped;
                            pulled.push(next);
                        } else {
                            pinned.push(pc.canon_expr);
                        }
                    }
                    let pinned = sort_and_dedup_exprs(pinned);
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Projection {
                        input: child_skel.skeleton_id,
                        exprs,
                        output_types: output_types.clone(),
                        pinned,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    }
                });
                let join_rel = if is_column_only_projection(proj)
                    && matches!(unwrap_aliases_and_col_projs(plan), LogicalPlan::Join(_))
                {
                    let mut next_leaf = 0;
                    self.analyze_join_rel(plan, &mut next_leaf).map(
                        |(rel_id, provenance)| JoinRelInfo {
                            rel_id,
                            provenance,
                            output_types,
                        },
                    )
                } else {
                    None
                };
                NodeAnalysis {
                    exact_id,
                    has_blocking: child.has_blocking,
                    has_join: child.has_join,
                    join_rel,
                    skeleton,
                }
            }
            LogicalPlan::Aggregate(agg) => {
                let child = self.analyze_plan(&agg.input)?;
                let mut group_expr = Vec::with_capacity(agg.group_expr.len());
                let mut aggr_expr = Vec::with_capacity(agg.aggr_expr.len());
                for e in &agg.group_expr {
                    group_expr
                        .push(self.canonicalize_expr_with_schema(e, agg.input.schema())?);
                }
                for e in &agg.aggr_expr {
                    aggr_expr
                        .push(self.canonicalize_expr_with_schema(e, agg.input.schema())?);
                }
                let output_types = schema_types(&agg.schema);
                let exact_id = self.intern_exact(ExactNode::Aggregate {
                    input: child.exact_id,
                    group_expr: group_expr.clone(),
                    aggr_expr: aggr_expr.clone(),
                    output_types: output_types.clone(),
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    let can_pull = !agg.group_expr.is_empty()
                        && !matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)]);
                    let mut group_in_to_out: HashMap<usize, usize> = HashMap::new();
                    if can_pull {
                        for (out_idx, e) in group_expr.iter().enumerate() {
                            if let Expr::Column(col) = strip_alias(e)
                                && let Some(in_idx) = parse_canon_col_idx(col)
                            {
                                group_in_to_out.entry(in_idx).or_insert(out_idx);
                            }
                        }
                    }
                    let mut pulled = Vec::new();
                    let mut pinned = Vec::new();
                    for pc in child_skel.pullable {
                        if can_pull
                            && let Some(remapped) =
                                remap_canon_expr(&pc.canon_expr, &|idx| {
                                    group_in_to_out.get(&idx).copied()
                                })
                        {
                            let mut next = push_slot_child(pc, 0);
                            next.canon_expr = remapped;
                            pulled.push(next);
                        } else {
                            pinned.push(pc.canon_expr);
                        }
                    }
                    let pinned = sort_and_dedup_exprs(pinned);
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Aggregate {
                        input: child_skel.skeleton_id,
                        group_expr,
                        aggr_expr,
                        output_types,
                        pinned,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    }
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: true,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Window(window) => {
                let child = self.analyze_plan(&window.input)?;
                let mut window_expr = Vec::with_capacity(window.window_expr.len());
                for e in &window.window_expr {
                    window_expr.push(
                        self.canonicalize_expr_with_schema(e, window.input.schema())?,
                    );
                }
                let output_types = schema_types(&window.schema);
                let exact_id = self.intern_exact(ExactNode::Window {
                    input: child.exact_id,
                    window_expr: window_expr.clone(),
                    output_types: output_types.clone(),
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    // A predicate can only be pulled through Window if every
                    // referenced column appears in the PARTITION BY of ALL
                    // window expressions (so filtering selects/drops whole
                    // partitions atomically).
                    let mut common_part_cols: Option<HashSet<usize>> = None;
                    for e in &window_expr {
                        let Expr::WindowFunction(wf) = strip_alias(e) else {
                            common_part_cols = Some(HashSet::new());
                            break;
                        };
                        let mut cols = HashSet::new();
                        for p in &wf.params.partition_by {
                            if let Expr::Column(col) = strip_alias(p)
                                && let Some(idx) = parse_canon_col_idx(col)
                            {
                                cols.insert(idx);
                            }
                        }
                        common_part_cols = Some(match common_part_cols {
                            None => cols,
                            Some(prev) => prev.intersection(&cols).copied().collect(),
                        });
                    }
                    let part_cols = common_part_cols.unwrap_or_default();
                    let mut pulled = Vec::new();
                    let mut pinned = Vec::new();
                    for pc in child_skel.pullable {
                        if !part_cols.is_empty()
                            && remap_canon_expr(&pc.canon_expr, &|idx| {
                                part_cols.contains(&idx).then_some(idx)
                            })
                            .is_some()
                        {
                            pulled.push(push_slot_child(pc, 0));
                        } else {
                            pinned.push(pc.canon_expr);
                        }
                    }
                    let pinned = sort_and_dedup_exprs(pinned);
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Window {
                        input: child_skel.skeleton_id,
                        window_expr,
                        output_types,
                        pinned,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    }
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: true,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Distinct(Distinct::All(input)) => {
                let child = self.analyze_plan(input)?;
                let exact_id = self.intern_exact(ExactNode::DistinctAll {
                    input: child.exact_id,
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    let pulled = child_skel
                        .pullable
                        .into_iter()
                        .map(|pc| push_slot_child(pc, 0))
                        .collect();
                    let skeleton_id = self.intern_skeleton(SkeletonNode::DistinctAll {
                        input: child_skel.skeleton_id,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    }
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: true,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Join(join) => {
                let left = self.analyze_plan(&join.left);
                let right = self.analyze_plan(&join.right);
                let (left, right) = (left?, right?);
                let mut on = Vec::with_capacity(join.on.len());
                for (l, r) in &join.on {
                    let cl = self.canonicalize_expr_with_schema(l, join.left.schema())?;
                    let cr =
                        self.canonicalize_expr_with_schema(r, join.right.schema())?;
                    on.push((cl, cr));
                }
                let filter = match &join.filter {
                    Some(f) => {
                        let left_schema = join.left.schema();
                        let right_schema = join.right.schema();
                        Some(self.canonicalize_expr(f, &|col| match (
                            left_schema.index_of_column(col).ok(),
                            right_schema.index_of_column(col).ok(),
                        ) {
                            (Some(idx), None) => Some(format!("L@{idx}")),
                            (None, Some(idx)) => Some(format!("R@{idx}")),
                            _ => None,
                        })?)
                    }
                    None => None,
                };
                let exact_id = self.intern_exact(ExactNode::Join {
                    left: left.exact_id,
                    right: right.exact_id,
                    join_type: join.join_type,
                    join_constraint: join.join_constraint,
                    null_equality: join.null_equality,
                    null_aware: join.null_aware,
                    on: on.clone(),
                    filter: filter.clone(),
                });
                let skeleton = match (left.skeleton, right.skeleton) {
                    (Some(l_skel), Some(r_skel)) => {
                        let left_len = join.left.schema().fields().len();
                        let can_pull_left = matches!(
                            join.join_type,
                            JoinType::Inner
                                | JoinType::Left
                                | JoinType::LeftSemi
                                | JoinType::LeftAnti
                        );
                        let can_pull_right = matches!(
                            join.join_type,
                            JoinType::Inner
                                | JoinType::Right
                                | JoinType::RightSemi
                                | JoinType::RightAnti
                        );
                        let right_offset = match join.join_type {
                            JoinType::Inner | JoinType::Right => left_len,
                            _ => 0,
                        };
                        let mut pulled = Vec::new();
                        let mut left_pinned = Vec::new();
                        let mut right_pinned = Vec::new();
                        for pc in l_skel.pullable {
                            if can_pull_left {
                                pulled.push(push_slot_child(pc, 0));
                            } else {
                                left_pinned.push(pc.canon_expr);
                            }
                        }
                        for pc in r_skel.pullable {
                            if can_pull_right
                                && let Some(remapped) =
                                    remap_canon_expr(&pc.canon_expr, &|idx| {
                                        Some(idx + right_offset)
                                    })
                            {
                                let mut next = push_slot_child(pc, 1);
                                next.canon_expr = remapped;
                                pulled.push(next);
                            } else {
                                right_pinned.push(pc.canon_expr);
                            }
                        }
                        let left_pinned = sort_and_dedup_exprs(left_pinned);
                        let right_pinned = sort_and_dedup_exprs(right_pinned);
                        let skeleton_id = self.intern_skeleton(SkeletonNode::Join {
                            left: l_skel.skeleton_id,
                            right: r_skel.skeleton_id,
                            join_type: join.join_type,
                            join_constraint: join.join_constraint,
                            null_equality: join.null_equality,
                            null_aware: join.null_aware,
                            on,
                            filter,
                            left_pinned,
                            right_pinned,
                        });
                        Some(SkeletonInfo {
                            skeleton_id,
                            pullable: pulled,
                        })
                    }
                    _ => None,
                };
                let mut next_leaf = 0;
                let join_rel = self.analyze_join_rel(plan, &mut next_leaf).map(
                    |(rel_id, provenance)| JoinRelInfo {
                        rel_id,
                        provenance,
                        output_types: schema_types(&join.schema),
                    },
                );
                NodeAnalysis {
                    exact_id,
                    has_blocking: left.has_blocking || right.has_blocking,
                    has_join: true,
                    join_rel,
                    skeleton,
                }
            }
            LogicalPlan::Sort(sort) => {
                let child = self.analyze_plan(&sort.input)?;
                let mut exprs = Vec::with_capacity(sort.expr.len());
                for s in &sort.expr {
                    let ce =
                        self.canonicalize_expr_with_schema(&s.expr, sort.input.schema())?;
                    exprs.push(SortExpr {
                        expr: ce,
                        asc: s.asc,
                        nulls_first: s.nulls_first,
                    });
                }
                let exact_id = self.intern_exact(ExactNode::Sort {
                    input: child.exact_id,
                    expr: exprs.clone(),
                    fetch: sort.fetch,
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    let (pulled, pinned) = if sort.fetch.is_none() {
                        (
                            child_skel
                                .pullable
                                .into_iter()
                                .map(|pc| push_slot_child(pc, 0))
                                .collect(),
                            Vec::new(),
                        )
                    } else {
                        let p = sort_and_dedup_exprs(
                            child_skel
                                .pullable
                                .into_iter()
                                .map(|pc| pc.canon_expr)
                                .collect(),
                        );
                        (Vec::new(), p)
                    };
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Sort {
                        input: child_skel.skeleton_id,
                        expr: exprs,
                        fetch: sort.fetch,
                        pinned,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    }
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: true,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Limit(limit) => {
                let child = self.analyze_plan(&limit.input)?;
                let SkipType::Literal(skip) = limit.get_skip_type().ok()? else {
                    return None;
                };
                let FetchType::Literal(fetch) = limit.get_fetch_type().ok()? else {
                    return None;
                };
                let exact_id = self.intern_exact(ExactNode::Limit {
                    input: child.exact_id,
                    skip,
                    fetch,
                });
                let skeleton = child.skeleton.map(|child_skel| {
                    let pinned = sort_and_dedup_exprs(
                        child_skel
                            .pullable
                            .into_iter()
                            .map(|pc| pc.canon_expr)
                            .collect(),
                    );
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Limit {
                        input: child_skel.skeleton_id,
                        skip,
                        fetch,
                        pinned,
                    });
                    SkeletonInfo {
                        skeleton_id,
                        pullable: Vec::new(),
                    }
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking: true,
                    has_join: child.has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            LogicalPlan::Union(union) => {
                if union.inputs.is_empty() {
                    return None;
                }
                let mut input_ids = Vec::with_capacity(union.inputs.len());
                let mut child_skels: Option<Vec<SkeletonInfo>> =
                    Some(Vec::with_capacity(union.inputs.len()));
                let mut has_blocking = false;
                let mut has_join = false;
                let mut all_analyzed = true;
                for input in &union.inputs {
                    if let Some(child) = self.analyze_plan(input) {
                        input_ids.push(child.exact_id);
                        has_blocking |= child.has_blocking;
                        has_join |= child.has_join;
                        if let (Some(skels), Some(sk)) =
                            (child_skels.as_mut(), child.skeleton)
                        {
                            skels.push(sk);
                        } else {
                            child_skels = None;
                        }
                    } else {
                        all_analyzed = false;
                    }
                }
                if !all_analyzed {
                    return None;
                }
                let output_types = schema_types(&union.schema);
                let exact_id = self.intern_exact(ExactNode::Union {
                    inputs: input_ids,
                    output_types: output_types.clone(),
                });
                let skeleton = child_skels.and_then(|skels| {
                    if skels.len() > u16::MAX as usize {
                        return None;
                    }
                    // A conjunct can be pulled across a Union iff EVERY branch
                    // has the exact same canonical output-coordinate conjunct.
                    let mut common_exprs: Vec<Expr> = Vec::new();
                    for pc in &skels[0].pullable {
                        if !common_exprs.contains(&pc.canon_expr)
                            && skels[1..].iter().all(|sk| {
                                sk.pullable.iter().any(|p| p.canon_expr == pc.canon_expr)
                            })
                        {
                            common_exprs.push(pc.canon_expr.clone());
                        }
                    }
                    let mut pulled: Vec<PullableConjunct> = common_exprs
                        .iter()
                        .map(|e| PullableConjunct {
                            canon_expr: e.clone(),
                            origins: Vec::new(),
                        })
                        .collect();
                    let mut input_skel_ids = Vec::with_capacity(skels.len());
                    let mut branch_pinned = Vec::with_capacity(skels.len());
                    for (branch_idx, sk) in skels.into_iter().enumerate() {
                        input_skel_ids.push(sk.skeleton_id);
                        let mut pinned = Vec::new();
                        for pc in sk.pullable {
                            if let Some(pos) =
                                common_exprs.iter().position(|e| *e == pc.canon_expr)
                            {
                                let shifted = push_slot_child(pc, branch_idx as u16);
                                pulled[pos].origins.extend(shifted.origins);
                            } else {
                                pinned.push(pc.canon_expr);
                            }
                        }
                        branch_pinned.push(sort_and_dedup_exprs(pinned));
                    }
                    let skeleton_id = self.intern_skeleton(SkeletonNode::Union {
                        inputs: input_skel_ids,
                        output_types,
                        branch_pinned,
                    });
                    Some(SkeletonInfo {
                        skeleton_id,
                        pullable: pulled,
                    })
                });
                NodeAnalysis {
                    exact_id,
                    has_blocking,
                    has_join,
                    join_rel: None,
                    skeleton,
                }
            }
            _ => return None,
        };

        self.nodes.insert(ptr, analysis.clone());
        Some(analysis)
    }

    /// Analyze a join subtree stripping `SubqueryAlias`, column-only
    /// `Projection`, and `TableScan.projection`, returning
    /// `(JoinRelId, output_provenance)`.
    fn analyze_join_rel(
        &mut self,
        plan: &'plan LogicalPlan,
        next_leaf: &mut usize,
    ) -> Option<(JoinRelId, Vec<ColOrigin>)> {
        match plan {
            LogicalPlan::SubqueryAlias(alias) => {
                self.analyze_join_rel(&alias.input, next_leaf)
            }
            LogicalPlan::Projection(proj) if is_column_only_projection(proj) => {
                let (child_rel, child_prov) =
                    self.analyze_join_rel(&proj.input, next_leaf)?;
                let in_schema = proj.input.schema();
                let mut out_prov = Vec::with_capacity(proj.expr.len());
                for e in &proj.expr {
                    let Expr::Column(col) = strip_alias(e) else {
                        return None;
                    };
                    let idx = in_schema.index_of_column(col).ok()?;
                    out_prov.push(*child_prov.get(idx)?);
                }
                Some((child_rel, out_prov))
            }
            LogicalPlan::TableScan(scan) => {
                if !scan.statistics_requests.is_empty() {
                    return None;
                }
                let provider = source_as_provider(&scan.source).ok()?;
                let provider_ptr = Arc::as_ptr(&provider).cast::<()>().addr();
                let leaf_idx = *next_leaf;
                *next_leaf += 1;
                let full_schema = DFSchema::try_from_qualified_schema(
                    scan.table_name.clone(),
                    &scan.source.schema(),
                )
                .ok()?;
                let mut filters = Vec::with_capacity(scan.filters.len());
                for f in &scan.filters {
                    let cf = self.canonicalize_expr(f, &|col| {
                        full_schema
                            .index_of_column(col)
                            .ok()
                            .map(|src_col| format!("@p_{leaf_idx}_{src_col}"))
                    })?;
                    filters.push(cf);
                }
                let rel_id = self.intern_join_rel(JoinRelNode::TableScan {
                    leaf_idx,
                    provider_ptr,
                    table_name: scan.table_name.clone(),
                    filters,
                    fetch: scan.fetch,
                    skip: scan.skip,
                });
                let num_cols = scan.source.schema().fields().len();
                let out_prov: Vec<ColOrigin> = match &scan.projection {
                    Some(proj) => proj
                        .iter()
                        .map(|&src_col| ColOrigin { leaf_idx, src_col })
                        .collect(),
                    None => (0..num_cols)
                        .map(|src_col| ColOrigin { leaf_idx, src_col })
                        .collect(),
                };
                Some((rel_id, out_prov))
            }
            LogicalPlan::Filter(filter) => {
                let (child_rel, child_prov) =
                    self.analyze_join_rel(&filter.input, next_leaf)?;
                let in_schema = filter.input.schema();
                let predicate = self.canonicalize_expr(&filter.predicate, &|col| {
                    let idx = in_schema.index_of_column(col).ok()?;
                    let orig = child_prov.get(idx)?;
                    Some(format!("@p_{}_{}", orig.leaf_idx, orig.src_col))
                })?;
                let rel_id = self.intern_join_rel(JoinRelNode::Filter {
                    input: child_rel,
                    predicate,
                });
                Some((rel_id, child_prov))
            }
            LogicalPlan::Join(join) => {
                let (left_rel, left_prov) =
                    self.analyze_join_rel(&join.left, next_leaf)?;
                let (right_rel, right_prov) =
                    self.analyze_join_rel(&join.right, next_leaf)?;
                let left_schema = join.left.schema();
                let right_schema = join.right.schema();
                let mut on = Vec::with_capacity(join.on.len());
                for (l, r) in &join.on {
                    let cl = self.canonicalize_expr(l, &|col| {
                        let idx = left_schema.index_of_column(col).ok()?;
                        let orig = left_prov.get(idx)?;
                        Some(format!("@p_{}_{}", orig.leaf_idx, orig.src_col))
                    })?;
                    let cr = self.canonicalize_expr(r, &|col| {
                        let idx = right_schema.index_of_column(col).ok()?;
                        let orig = right_prov.get(idx)?;
                        Some(format!("@p_{}_{}", orig.leaf_idx, orig.src_col))
                    })?;
                    on.push((cl, cr));
                }
                let filter = match &join.filter {
                    Some(f) => Some(self.canonicalize_expr(f, &|col| match (
                        left_schema.index_of_column(col).ok(),
                        right_schema.index_of_column(col).ok(),
                    ) {
                        (Some(idx), None) => {
                            let orig = left_prov.get(idx)?;
                            Some(format!("@p_{}_{}", orig.leaf_idx, orig.src_col))
                        }
                        (None, Some(idx)) => {
                            let orig = right_prov.get(idx)?;
                            Some(format!("@p_{}_{}", orig.leaf_idx, orig.src_col))
                        }
                        _ => None,
                    })?),
                    None => None,
                };
                let out_prov = match join.join_type {
                    JoinType::Inner
                    | JoinType::Left
                    | JoinType::Right
                    | JoinType::Full => {
                        let mut v =
                            Vec::with_capacity(left_prov.len() + right_prov.len());
                        v.extend_from_slice(&left_prov);
                        v.extend_from_slice(&right_prov);
                        v
                    }
                    JoinType::LeftSemi | JoinType::LeftAnti => left_prov,
                    JoinType::RightSemi | JoinType::RightAnti => right_prov,
                    JoinType::LeftMark | JoinType::RightMark => return None,
                };
                let rel_id = self.intern_join_rel(JoinRelNode::Join {
                    left: left_rel,
                    right: right_rel,
                    join_type: join.join_type,
                    join_constraint: join.join_constraint,
                    null_equality: join.null_equality,
                    null_aware: join.null_aware,
                    on,
                    filter,
                });
                Some((rel_id, out_prov))
            }
            other => {
                let info = self.nodes.get(&plan_ptr(other))?;
                let leaf_idx = *next_leaf;
                *next_leaf += 1;
                let exact_id = info.exact_id;
                let rel_id =
                    self.intern_join_rel(JoinRelNode::OpaqueLeaf { leaf_idx, exact_id });
                let num_cols = other.schema().fields().len();
                let out_prov = (0..num_cols)
                    .map(|src_col| ColOrigin { leaf_idx, src_col })
                    .collect();
                Some((rel_id, out_prov))
            }
        }
    }

    /// Iteratively select maximal CSE groups top-down (handling nested multi-level
    /// CSE cleanly by re-counting through each already-selected group's
    /// representative exactly once per round), then detect multi-consumer shared
    /// table scans among the remaining unshadowed scans.
    fn select_cse_groups(
        &self,
        root: &'plan LogicalPlan,
    ) -> HashMap<usize, CseOccurrence<'plan>> {
        let mut selected: HashMap<usize, CseOccurrence<'plan>> = HashMap::new();
        let mut skipped_skeletons: HashSet<SkeletonId> = HashSet::new();
        let mut next_group_id = 0usize;

        loop {
            let mut round = RoundCounter::default();
            round.walk(root, self, &selected, false, false, LimitContext::None);

            let mut exact_eligible: HashSet<ExactId> = HashSet::new();
            for (&exact_id, occs) in &round.exact_occs {
                if occs.len() < 2 {
                    continue;
                }
                let first_info = &self.nodes[&plan_ptr(occs[0].plan)];
                if !(first_info.has_blocking || first_info.has_join) {
                    continue;
                }
                exact_eligible.insert(exact_id);
            }

            let mut join_rel_eligible: HashSet<JoinRelId> = HashSet::new();
            for (&rel_id, occs) in &round.join_rel_occs {
                if occs.len() < 2 {
                    continue;
                }
                let first_exact = self.nodes[&plan_ptr(occs[0].plan)].exact_id;
                if occs
                    .iter()
                    .all(|o| self.nodes[&plan_ptr(o.plan)].exact_id == first_exact)
                    && exact_eligible.contains(&first_exact)
                {
                    continue;
                }
                join_rel_eligible.insert(rel_id);
            }

            let mut skeleton_eligible: HashSet<SkeletonId> = HashSet::new();
            for (&skel_id, occs) in &round.skeleton_occs {
                if occs.len() < 2 || skipped_skeletons.contains(&skel_id) {
                    continue;
                }
                let first_info = &self.nodes[&plan_ptr(occs[0].plan)];
                if !(first_info.has_blocking || first_info.has_join) {
                    continue;
                }
                let first_exact = first_info.exact_id;
                if occs
                    .iter()
                    .all(|o| self.nodes[&plan_ptr(o.plan)].exact_id == first_exact)
                    && exact_eligible.contains(&first_exact)
                {
                    continue;
                }
                if occs
                    .iter()
                    .any(|o| can_early_stop_under_limit(o.plan, o.limit_ctx))
                {
                    continue;
                }
                skeleton_eligible.insert(skel_id);
            }

            if exact_eligible.is_empty()
                && join_rel_eligible.is_empty()
                && skeleton_eligible.is_empty()
            {
                break;
            }

            // Collect ONLY unshadowed maximal occurrences (stopping at the first
            // eligible ancestor) so partially-overlapping nested subplans wait
            // until the next round when their outer parent is resolved.
            let mut maximal = MaximalCollector {
                analyzer: self,
                already_selected: &selected,
                exact_eligible: &exact_eligible,
                join_rel_eligible: &join_rel_eligible,
                skeleton_eligible: &skeleton_eligible,
                exact_maximal: IndexMap::new(),
                join_rel_maximal: IndexMap::new(),
                skeleton_maximal: IndexMap::new(),
                visited_groups: HashSet::new(),
                visited_subqueries: HashSet::new(),
            };
            maximal.walk(root, &[], false, LimitContext::None);
            let exact_maximal = maximal.exact_maximal;
            let join_rel_maximal = maximal.join_rel_maximal;
            let skeleton_maximal = maximal.skeleton_maximal;

            let mut added_any = false;
            for occs in exact_maximal.values() {
                if occs.len() < 2 {
                    continue;
                }
                let group_id = next_group_id;
                next_group_id += 1;
                let rep = occs[0].plan;
                let consumer_count = occs.len();
                let any_under_filtered_outer_join =
                    occs.iter().any(|o| o.under_filtered_outer_join);
                let all_under_filtered_outer_join =
                    occs.iter().all(|o| o.under_filtered_outer_join);
                for occ in occs {
                    selected.insert(
                        plan_ptr(occ.plan),
                        CseOccurrence {
                            group_id,
                            representative: rep,
                            kind: CseKind::Structural { col_mapping: None },
                            consumer_count,
                            any_under_filtered_outer_join,
                            all_under_filtered_outer_join,
                        },
                    );
                }
                added_any = true;
            }

            for occs in join_rel_maximal.values() {
                if occs.len() < 2 {
                    continue;
                }
                let plans: Vec<&'plan LogicalPlan> =
                    occs.iter().map(|o| o.plan).collect();
                let Some((rep, mappings)) = self.find_join_rel_superset(&plans) else {
                    continue;
                };
                let group_id = next_group_id;
                next_group_id += 1;
                let consumer_count = occs.len();
                let any_under_filtered_outer_join =
                    occs.iter().any(|o| o.under_filtered_outer_join);
                let all_under_filtered_outer_join =
                    occs.iter().all(|o| o.under_filtered_outer_join);
                for occ in occs {
                    let ptr = plan_ptr(occ.plan);
                    selected.insert(
                        ptr,
                        CseOccurrence {
                            group_id,
                            representative: rep,
                            kind: CseKind::Structural {
                                col_mapping: mappings.get(&ptr).cloned().flatten(),
                            },
                            consumer_count,
                            any_under_filtered_outer_join,
                            all_under_filtered_outer_join,
                        },
                    );
                }
                added_any = true;
            }

            for (&skel_id, occs) in &skeleton_maximal {
                if occs.len() < 2 {
                    continue;
                }
                let Some(built) = self.build_filter_factored_group(occs) else {
                    if skipped_skeletons.insert(skel_id) {
                        added_any = true;
                    }
                    continue;
                };
                let group_id = next_group_id;
                next_group_id += 1;
                let rep = occs[0].plan;
                let consumer_count = occs.len();
                let any_under_filtered_outer_join =
                    occs.iter().any(|o| o.under_filtered_outer_join);
                let all_under_filtered_outer_join =
                    occs.iter().all(|o| o.under_filtered_outer_join);
                for (occ, residual_filter) in occs.iter().zip(built.residual_filters) {
                    selected.insert(
                        plan_ptr(occ.plan),
                        CseOccurrence {
                            group_id,
                            representative: rep,
                            kind: CseKind::FilterFactored {
                                shared_plan: Arc::clone(&built.shared_plan),
                                residual_filter,
                                widened_to_unfiltered: built.widened_to_unfiltered,
                            },
                            consumer_count,
                            any_under_filtered_outer_join,
                            all_under_filtered_outer_join,
                        },
                    );
                }
                added_any = true;
            }

            if !added_any {
                break;
            }
        }

        // Tier 4: multi-consumer shared table scans among remaining unshadowed
        // scans.
        self.select_shared_scans(root, &mut selected, &mut next_group_id);

        selected
    }

    fn build_filter_factored_group(
        &self,
        occs: &[OccEntry<'plan>],
    ) -> Option<BuiltFilterFactored> {
        if occs
            .iter()
            .any(|o| can_early_stop_under_limit(o.plan, o.limit_ctx))
        {
            return None;
        }
        let rep = occs[0].plan;
        let k = occs.len();

        // Collect each occurrence's pulled conjuncts (both at the root output
        // and grouped by slot_path).
        let mut root_conjuncts: Vec<Vec<Expr>> = Vec::with_capacity(k);
        let mut per_occ_slots: Vec<HashMap<Vec<u16>, Vec<Expr>>> = Vec::with_capacity(k);
        let mut all_slot_paths: BTreeSet<Vec<u16>> = BTreeSet::new();

        for occ in occs {
            let info = self.nodes.get(&plan_ptr(occ.plan))?;
            let skel = info.skeleton.as_ref()?;
            let mut root_set = Vec::new();
            let mut slot_map: HashMap<Vec<u16>, Vec<Expr>> = HashMap::new();
            for pc in &skel.pullable {
                if !root_set.contains(&pc.canon_expr) {
                    root_set.push(pc.canon_expr.clone());
                }
                for orig in &pc.origins {
                    let mut top_down_path = orig.slot_path.clone();
                    top_down_path.reverse();
                    all_slot_paths.insert(top_down_path.clone());
                    let entry = slot_map.entry(top_down_path).or_default();
                    if !entry.contains(&orig.slot_canon_expr) {
                        entry.push(orig.slot_canon_expr.clone());
                    }
                }
            }
            root_conjuncts.push(root_set);
            per_occ_slots.push(slot_map);
        }

        if all_slot_paths.is_empty() {
            return None;
        }

        // Build per-slot rewrite specifications (in top-down path coordinates).
        let mut slot_rewrites: HashMap<Vec<u16>, SlotRewrite> = HashMap::new();
        let mut widened_to_unfiltered = false;
        let mut varying_slots: Vec<Vec<u16>> = Vec::new();

        for path in &all_slot_paths {
            let rep_pulled = per_occ_slots[0].get(path).cloned().unwrap_or_default();
            let mut branches: Vec<Vec<Expr>> = Vec::with_capacity(k);
            let mut any_empty = false;
            for occ_slots in &per_occ_slots {
                match occ_slots.get(path) {
                    Some(conjs) if !conjs.is_empty() => branches.push(conjs.clone()),
                    _ => {
                        any_empty = true;
                        branches.push(Vec::new());
                    }
                }
            }
            let all_same = branches[1..]
                .iter()
                .all(|b| expr_sets_equal(&branches[0], b));
            if all_same {
                // Identical across every occurrence: leave this slot untouched.
                continue;
            }
            varying_slots.push(path.clone());
            if any_empty {
                widened_to_unfiltered = true;
                slot_rewrites.insert(
                    path.clone(),
                    SlotRewrite {
                        rep_pulled,
                        branches: None,
                    },
                );
            } else {
                slot_rewrites.insert(
                    path.clone(),
                    SlotRewrite {
                        rep_pulled,
                        branches: Some(branches),
                    },
                );
            }
        }

        if slot_rewrites.is_empty() {
            // All pulled conjuncts were actually identical across every slot
            // (e.g. differing only in AND order or TableScan.filters hints).
            return Some(BuiltFilterFactored {
                shared_plan: Arc::new(rep.clone()),
                residual_filters: vec![None; k],
                widened_to_unfiltered: false,
            });
        }

        // Only omit a root conjunct from per-consumer residual filters when it
        // is provably enforced by `shared_plan`: every origin `(path, slot_expr)`
        // of that conjunct in `rep` must appear at the EXACT SAME `path` in
        // every occurrence `0..k` (so `path` is either unchanged or factors
        // `slot_expr` out as a top-level common conjunct in the shared plan).
        let rep_skel = self.nodes.get(&plan_ptr(rep))?.skeleton.as_ref()?;
        let mut guaranteed_common_root: Vec<Expr> = Vec::new();
        for pc in &rep_skel.pullable {
            if pc.origins.is_empty() || guaranteed_common_root.contains(&pc.canon_expr) {
                continue;
            }
            let enforced_at_same_slots = pc.origins.iter().all(|orig| {
                let mut top_down_path = orig.slot_path.clone();
                top_down_path.reverse();
                per_occ_slots.iter().all(|occ_slots| {
                    occ_slots
                        .get(&top_down_path)
                        .is_some_and(|conjs| conjs.contains(&orig.slot_canon_expr))
                })
            });
            if enforced_at_same_slots {
                guaranteed_common_root.push(pc.canon_expr.clone());
            }
        }
        let mut residual_filters: Vec<Option<Expr>> = Vec::with_capacity(k);
        for set in &root_conjuncts {
            let varying: Vec<Expr> = set
                .iter()
                .filter(|c| !guaranteed_common_root.contains(c))
                .cloned()
                .collect();
            residual_filters.push(conjunction_expr(varying));
        }

        // Never select a non-blocking (Open) filter-factored candidate that
        // widens a filtered branch to unfiltered: `should_share_cse_node`
        // always rejects it, and selecting it here would shadow inner exact
        // CSE candidates (e.g. a duplicated selective dimension subquery).
        if widened_to_unfiltered && !is_blocking_root(rep) {
            return None;
        }

        // Guard against cross-combinations when 2+ varying slots feed different
        // sides of the SAME Join inside `rep`: check if any Join has varying
        // slots in BOTH its left and right subtrees. If so, bail cleanly unless
        // every varying slot lives under a Union's separate branches.
        if has_multi_slot_join_cross_variation(rep, &varying_slots, &[]) {
            return None;
        }

        let shared_plan = rewrite_plan_slots(rep, &slot_rewrites, &[])?;
        Some(BuiltFilterFactored {
            shared_plan: Arc::new(shared_plan),
            residual_filters,
            widened_to_unfiltered,
        })
    }

    fn select_shared_scans(
        &self,
        root: &'plan LogicalPlan,
        selected: &mut HashMap<usize, CseOccurrence<'plan>>,
        next_group_id: &mut usize,
    ) {
        let mut collector = SharedScanCollector {
            analyzer: self,
            already_selected: selected,
            sites_by_table: IndexMap::new(),
            visited_groups: HashSet::new(),
            visited_subqueries: HashSet::new(),
        };
        collector.walk(root, &[], false, false, false);

        for sites in collector.sites_by_table.into_values() {
            if sites.len() < 2 {
                continue;
            }
            // Partition eligible sites into filtered vs unfiltered (never
            // merging selective filtered scans with unfiltered scans, and never
            // fusing scans sitting under filtered outer joins that benefit from
            // dynamic join filter pushdown).
            let mut filtered_sites: Vec<ScanSite<'plan>> = Vec::new();
            let mut unfiltered_sites: Vec<ScanSite<'plan>> = Vec::new();
            for site in sites {
                if site.under_filtered_outer_join || site.directly_under_join {
                    continue;
                }
                if site.pred_conjuncts.is_empty() {
                    if !site.is_mem_table {
                        unfiltered_sites.push(site);
                    }
                } else {
                    filtered_sites.push(site);
                }
            }

            for group_sites in [filtered_sites, unfiltered_sites] {
                self.try_register_shared_scan_group(group_sites, selected, next_group_id);
            }
        }
    }

    fn try_register_shared_scan_group(
        &self,
        sites: Vec<ScanSite<'plan>>,
        selected: &mut HashMap<usize, CseOccurrence<'plan>>,
        next_group_id: &mut usize,
    ) {
        if sites.len() < 2 {
            return;
        }
        // Projection bloat guard: avoid fusing a very narrow scan (e.g. 2 cols)
        // with a very wide scan (e.g. 50 cols) into a wide shared stage.
        let min_cols = sites
            .iter()
            .map(|s| s.required_cols.len())
            .min()
            .unwrap_or(0);
        let union_col_set: BTreeSet<usize> = sites
            .iter()
            .flat_map(|s| s.required_cols.iter().copied())
            .collect();
        let union_cols: Vec<usize> = union_col_set.into_iter().collect();
        if union_cols.is_empty() || union_cols.len() > (min_cols.saturating_mul(4)).max(8)
        {
            return;
        }

        let first_scan = sites[0].scan;
        let is_mem_table = sites[0].is_mem_table;
        let Ok(full_schema) = DFSchema::try_from_qualified_schema(
            first_scan.table_name.clone(),
            &first_scan.source.schema(),
        ) else {
            return;
        };

        // Build combined scan predicate (in full source-table `@src_col`
        // coordinates), then remap into `union_cols` coordinates for the
        // `LogicalPlan::Filter` above the shared `TableScan`.
        let mut src_to_union: HashMap<usize, usize> =
            HashMap::with_capacity(union_cols.len());
        for (u_idx, &src_col) in union_cols.iter().enumerate() {
            src_to_union.insert(src_col, u_idx);
        }

        let all_filtered = sites.iter().all(|s| !s.pred_conjuncts.is_empty());
        let all_preds_identical = all_filtered
            && sites[1..]
                .iter()
                .all(|s| expr_sets_equal(&sites[0].pred_conjuncts, &s.pred_conjuncts));

        let combined_src_conjuncts: Vec<Expr> = if all_filtered {
            let branches: Vec<Vec<Expr>> =
                sites.iter().map(|s| s.pred_conjuncts.clone()).collect();
            combine_disjunction_conjuncts(&branches, &full_schema)
        } else {
            Vec::new()
        };

        let table_scan_filters: Vec<Expr> = if !is_mem_table {
            combined_src_conjuncts
                .iter()
                .filter_map(|c| resolve_canon_expr_to_dfschema(c, &full_schema))
                .collect()
        } else {
            Vec::new()
        };

        let Ok(shared_table_scan) = TableScanBuilder::from(first_scan.clone())
            .with_projection(Some(union_cols.clone()))
            .with_filters(table_scan_filters)
            .build()
        else {
            return;
        };

        let shared_scan_plan =
            if let Some(combined_src_expr) = conjunction_expr(combined_src_conjuncts) {
                let Some(in_union_coords) =
                    remap_canon_expr(&combined_src_expr, &|src_col| {
                        src_to_union.get(&src_col).copied()
                    })
                else {
                    return;
                };
                let Some(filter_pred) = resolve_canon_expr_to_dfschema(
                    &in_union_coords,
                    &shared_table_scan.projected_schema,
                ) else {
                    return;
                };
                let Ok(filter_node) = Filter::try_new(
                    filter_pred,
                    Arc::new(LogicalPlan::TableScan(shared_table_scan)),
                ) else {
                    return;
                };
                Arc::new(LogicalPlan::Filter(filter_node))
            } else {
                Arc::new(LogicalPlan::TableScan(shared_table_scan))
            };

        let branch_specs: Arc<Vec<SharedScanBranchSpec>> = Arc::new(
            sites
                .iter()
                .map(|s| SharedScanBranchSpec {
                    projection: s.required_cols.clone(),
                    predicate: conjunction_expr(s.pred_conjuncts.clone()),
                })
                .collect(),
        );

        let group_id = *next_group_id;
        *next_group_id += 1;
        let rep = sites[0].scan_plan;
        let consumer_count = sites.len();
        for site in sites {
            let col_mapping: Vec<usize> = site
                .required_cols
                .iter()
                .map(|src_col| src_to_union[src_col])
                .collect();
            let redundant_filter_ptrs: HashSet<usize> = if all_preds_identical {
                site.filter_ptrs.into_iter().collect()
            } else {
                HashSet::new()
            };
            selected.insert(
                plan_ptr(site.scan_plan),
                CseOccurrence {
                    group_id,
                    representative: rep,
                    kind: CseKind::SharedScan {
                        shared_scan_plan: Arc::clone(&shared_scan_plan),
                        col_mapping,
                        branch_specs: Arc::clone(&branch_specs),
                        redundant_filter_ptrs,
                        is_mem_table,
                    },
                    consumer_count,
                    any_under_filtered_outer_join: false,
                    all_under_filtered_outer_join: false,
                },
            );
        }
    }

    fn find_join_rel_superset(
        &self,
        occs: &[&'plan LogicalPlan],
    ) -> Option<JoinRelSuperset<'plan>> {
        let mut candidates: Vec<usize> = (0..occs.len()).collect();
        candidates.sort_by(|&a, &b| {
            let la = self.nodes[&plan_ptr(occs[a])]
                .join_rel
                .as_ref()
                .unwrap()
                .provenance
                .len();
            let lb = self.nodes[&plan_ptr(occs[b])]
                .join_rel
                .as_ref()
                .unwrap()
                .provenance
                .len();
            lb.cmp(&la)
        });

        for rep_idx in candidates {
            let rep_plan = occs[rep_idx];
            let rep_rel = self.nodes[&plan_ptr(rep_plan)].join_rel.as_ref()?;
            let mut rep_col_lookup: HashMap<ColOrigin, usize> =
                HashMap::with_capacity(rep_rel.provenance.len());
            for (idx, &orig) in rep_rel.provenance.iter().enumerate() {
                rep_col_lookup.entry(orig).or_insert(idx);
            }

            let mut mappings: HashMap<usize, Option<Vec<usize>>> =
                HashMap::with_capacity(occs.len());
            let mut all_covered = true;
            for &occ_plan in occs {
                let occ_ptr = plan_ptr(occ_plan);
                let occ_rel = self.nodes[&occ_ptr].join_rel.as_ref()?;
                let mut col_map = Vec::with_capacity(occ_rel.provenance.len());
                let mut is_identity =
                    occ_rel.provenance.len() == rep_rel.provenance.len();
                for (out_idx, (&orig, occ_ty)) in occ_rel
                    .provenance
                    .iter()
                    .zip(occ_rel.output_types.iter())
                    .enumerate()
                {
                    let Some(&src_idx) = rep_col_lookup.get(&orig) else {
                        all_covered = false;
                        break;
                    };
                    if rep_rel.output_types[src_idx] != *occ_ty {
                        all_covered = false;
                        break;
                    }
                    if src_idx != out_idx {
                        is_identity = false;
                    }
                    col_map.push(src_idx);
                }
                if !all_covered {
                    break;
                }
                mappings.insert(occ_ptr, (!is_identity).then_some(col_map));
            }
            if all_covered {
                return Some((rep_plan, mappings));
            }
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum LimitContext {
    #[default]
    None,
    /// Directly beneath `Limit(fetch=Some)` or `Sort { fetch: Some }` through
    /// pass-through `Projection`/`Filter`/`SubqueryAlias`/`Union` (can fold
    /// into `LimitedAggregateSink`, `LimitedDistinctSink`, `Sink::Limit`, or
    /// `TopNSink`).
    Direct,
    /// Below a `Join` sitting under a streaming `Limit` (can early-stop a
    /// non-blocking inner `Join`, but cannot fold into a blocking `Aggregate`
    /// or `Distinct` inside the join).
    ThroughJoin,
}

fn can_early_stop_under_limit(plan: &LogicalPlan, limit_ctx: LimitContext) -> bool {
    match limit_ctx {
        LimitContext::None => false,
        LimitContext::ThroughJoin => !is_blocking_root(plan),
        LimitContext::Direct => {
            if !is_blocking_root(plan) {
                return true;
            }
            let mut cur = plan;
            loop {
                match cur {
                    LogicalPlan::SubqueryAlias(a) => cur = &a.input,
                    LogicalPlan::Projection(p) => cur = &p.input,
                    LogicalPlan::Filter(f) => cur = &f.input,
                    LogicalPlan::Distinct(Distinct::All(_)) => return true,
                    LogicalPlan::Aggregate(agg) => {
                        return !agg.group_expr.is_empty()
                            && !matches!(
                                agg.group_expr.as_slice(),
                                [Expr::GroupingSet(_)]
                            );
                    }
                    _ => return false,
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct OccEntry<'plan> {
    plan: &'plan LogicalPlan,
    under_filtered_outer_join: bool,
    limit_ctx: LimitContext,
}

#[derive(Default)]
#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
struct RoundCounter<'plan> {
    exact_occs: HashMap<ExactId, Vec<OccEntry<'plan>>>,
    join_rel_occs: HashMap<JoinRelId, Vec<OccEntry<'plan>>>,
    skeleton_occs: HashMap<SkeletonId, Vec<OccEntry<'plan>>>,
    visited_groups: HashSet<usize>,
    visited_subqueries: HashSet<Subquery>,
}

impl<'plan> RoundCounter<'plan> {
    fn walk(
        &mut self,
        plan: &'plan LogicalPlan,
        analyzer: &Analyzer<'plan>,
        already_selected: &HashMap<usize, CseOccurrence<'plan>>,
        under_filtered_outer_join: bool,
        in_join_rel_chain: bool,
        limit_ctx: LimitContext,
    ) {
        if let LogicalPlan::SubqueryAlias(alias) = plan {
            self.walk(
                &alias.input,
                analyzer,
                already_selected,
                under_filtered_outer_join,
                in_join_rel_chain,
                limit_ctx,
            );
            return;
        }
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan {
            if cte.scans().is_ok_and(|s| !s.is_empty()) {
                self.walk(
                    cte.body(),
                    analyzer,
                    already_selected,
                    false,
                    false,
                    LimitContext::None,
                );
            }
            self.walk(
                cte.continuation(),
                analyzer,
                already_selected,
                under_filtered_outer_join,
                false,
                limit_ctx,
            );
            return;
        }

        let ptr = plan_ptr(plan);
        if let Some(occ) = already_selected.get(&ptr) {
            if matches!(occ.kind, CseKind::Structural { .. })
                && self.visited_groups.insert(occ.group_id)
            {
                self.walk_children_with_chain(
                    occ.representative,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    LimitContext::None,
                );
            }
            return;
        }

        let mut next_in_join_rel_chain = false;
        if let Some(info) = analyzer.nodes.get(&ptr) {
            self.exact_occs
                .entry(info.exact_id)
                .or_default()
                .push(OccEntry {
                    plan,
                    under_filtered_outer_join,
                    limit_ctx,
                });
            if !in_join_rel_chain && let Some(jr) = &info.join_rel {
                self.join_rel_occs
                    .entry(jr.rel_id)
                    .or_default()
                    .push(OccEntry {
                        plan,
                        under_filtered_outer_join,
                        limit_ctx,
                    });
                if matches!(plan, LogicalPlan::Projection(_)) {
                    next_in_join_rel_chain = true;
                }
            } else if in_join_rel_chain && matches!(plan, LogicalPlan::Projection(_)) {
                next_in_join_rel_chain = true;
            }
            if !matches!(plan, LogicalPlan::Filter(_))
                && let Some(skel) = &info.skeleton
            {
                self.skeleton_occs
                    .entry(skel.skeleton_id)
                    .or_default()
                    .push(OccEntry {
                        plan,
                        under_filtered_outer_join,
                        limit_ctx,
                    });
            }
        }

        self.walk_children_with_chain(
            plan,
            analyzer,
            already_selected,
            under_filtered_outer_join,
            next_in_join_rel_chain,
            limit_ctx,
        );
    }

    fn walk_children_with_chain(
        &mut self,
        plan: &'plan LogicalPlan,
        analyzer: &Analyzer<'plan>,
        already_selected: &HashMap<usize, CseOccurrence<'plan>>,
        under_filtered_outer_join: bool,
        next_in_join_rel_chain: bool,
        limit_ctx: LimitContext,
    ) {
        let mut sqs: Vec<&'plan Subquery> = Vec::new();
        for_each_scalar_subquery(plan, |sq| sqs.push(sq));
        for sq in sqs {
            if self.visited_subqueries.insert(sq.clone())
                && let Some(&sub_root) = analyzer.subquery_roots.get(sq)
            {
                self.walk(
                    sub_root,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    LimitContext::None,
                );
            }
        }

        match plan {
            LogicalPlan::Join(join) => {
                let next_limit = match limit_ctx {
                    LimitContext::None => LimitContext::None,
                    LimitContext::Direct | LimitContext::ThroughJoin => {
                        LimitContext::ThroughJoin
                    }
                };
                self.walk(
                    &join.left,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    next_limit,
                );
                self.walk(
                    &join.right,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    next_limit,
                );
            }
            LogicalPlan::Aggregate(agg) => {
                // #206 pushes dynamic join filters through plain grouped aggregates;
                // ungrouped scalar aggregates and grouping sets block outer filter pushdown.
                let propagate = !agg.group_expr.is_empty()
                    && !matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)])
                    && under_filtered_outer_join;
                let next_limit = if agg.group_expr.is_empty() {
                    LimitContext::None
                } else {
                    limit_ctx
                };
                self.walk(
                    &agg.input,
                    analyzer,
                    already_selected,
                    propagate,
                    false,
                    next_limit,
                );
            }
            LogicalPlan::Window(window) => {
                self.walk(
                    &window.input,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    LimitContext::None,
                );
            }
            LogicalPlan::Distinct(Distinct::All(input)) => {
                self.walk(
                    input,
                    analyzer,
                    already_selected,
                    under_filtered_outer_join,
                    false,
                    limit_ctx,
                );
            }
            LogicalPlan::Sort(sort) => {
                let propagate = sort.fetch.is_none() && under_filtered_outer_join;
                let next_limit = if sort.fetch.is_some() {
                    LimitContext::Direct
                } else {
                    limit_ctx
                };
                self.walk(
                    &sort.input,
                    analyzer,
                    already_selected,
                    propagate,
                    false,
                    next_limit,
                );
            }
            LogicalPlan::Limit(limit) => {
                let has_fetch =
                    !matches!(limit.get_fetch_type(), Ok(FetchType::Literal(None)));
                let next_limit = if has_fetch {
                    LimitContext::Direct
                } else {
                    limit_ctx
                };
                self.walk(
                    &limit.input,
                    analyzer,
                    already_selected,
                    false,
                    false,
                    next_limit,
                );
            }
            LogicalPlan::Projection(proj) => {
                self.walk(
                    &proj.input,
                    analyzer,
                    already_selected,
                    under_filtered_outer_join,
                    next_in_join_rel_chain,
                    limit_ctx,
                );
            }
            LogicalPlan::Filter(filter) => {
                self.walk(
                    &filter.input,
                    analyzer,
                    already_selected,
                    under_filtered_outer_join,
                    false,
                    limit_ctx,
                );
            }
            LogicalPlan::Union(union) => {
                for input in &union.inputs {
                    self.walk(
                        input,
                        analyzer,
                        already_selected,
                        under_filtered_outer_join,
                        false,
                        limit_ctx,
                    );
                }
            }
            _ => {}
        }
    }
}

#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
struct MaximalCollector<'a, 'plan> {
    analyzer: &'a Analyzer<'plan>,
    already_selected: &'a HashMap<usize, CseOccurrence<'plan>>,
    exact_eligible: &'a HashSet<ExactId>,
    join_rel_eligible: &'a HashSet<JoinRelId>,
    skeleton_eligible: &'a HashSet<SkeletonId>,
    exact_maximal: IndexMap<ExactId, Vec<OccEntry<'plan>>>,
    join_rel_maximal: IndexMap<JoinRelId, Vec<OccEntry<'plan>>>,
    skeleton_maximal: IndexMap<SkeletonId, Vec<OccEntry<'plan>>>,
    visited_groups: HashSet<usize>,
    visited_subqueries: HashSet<Subquery>,
}

impl<'plan> MaximalCollector<'_, 'plan> {
    fn walk(
        &mut self,
        plan: &'plan LogicalPlan,
        outer_join_siblings: &[&'plan LogicalPlan],
        in_join_rel_chain: bool,
        limit_ctx: LimitContext,
    ) {
        if let LogicalPlan::SubqueryAlias(alias) = plan {
            self.walk(
                &alias.input,
                outer_join_siblings,
                in_join_rel_chain,
                limit_ctx,
            );
            return;
        }
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan {
            if cte.scans().is_ok_and(|s| !s.is_empty()) {
                self.walk(cte.body(), &[], false, LimitContext::None);
            }
            self.walk(cte.continuation(), outer_join_siblings, false, limit_ctx);
            return;
        }

        let ptr = plan_ptr(plan);
        if let Some(occ) = self.already_selected.get(&ptr) {
            if matches!(occ.kind, CseKind::Structural { .. })
                && self.visited_groups.insert(occ.group_id)
            {
                self.walk_children(occ.representative, &[], false, LimitContext::None);
            }
            return;
        }

        let mut next_in_join_rel_chain = false;
        if let Some(info) = self.analyzer.nodes.get(&ptr) {
            if self.exact_eligible.contains(&info.exact_id) {
                let under_filtered_outer_join = outer_join_siblings.iter().any(|sib| {
                    subtree_has_filter_excluding_candidate(
                        sib,
                        self.analyzer,
                        info.exact_id,
                        None,
                        None,
                    )
                });
                self.exact_maximal
                    .entry(info.exact_id)
                    .or_default()
                    .push(OccEntry {
                        plan,
                        under_filtered_outer_join,
                        limit_ctx,
                    });
                return;
            }
            if !in_join_rel_chain
                && let Some(jr) = &info.join_rel
                && self.join_rel_eligible.contains(&jr.rel_id)
            {
                let under_filtered_outer_join = outer_join_siblings.iter().any(|sib| {
                    subtree_has_filter_excluding_candidate(
                        sib,
                        self.analyzer,
                        info.exact_id,
                        Some(jr.rel_id),
                        None,
                    )
                });
                self.join_rel_maximal
                    .entry(jr.rel_id)
                    .or_default()
                    .push(OccEntry {
                        plan,
                        under_filtered_outer_join,
                        limit_ctx,
                    });
                return;
            }
            if !matches!(plan, LogicalPlan::Filter(_))
                && let Some(skel) = &info.skeleton
                && self.skeleton_eligible.contains(&skel.skeleton_id)
            {
                let under_filtered_outer_join = outer_join_siblings.iter().any(|sib| {
                    subtree_has_filter_excluding_candidate(
                        sib,
                        self.analyzer,
                        info.exact_id,
                        None,
                        Some(skel.skeleton_id),
                    )
                });
                self.skeleton_maximal
                    .entry(skel.skeleton_id)
                    .or_default()
                    .push(OccEntry {
                        plan,
                        under_filtered_outer_join,
                        limit_ctx,
                    });
                return;
            }
            if matches!(plan, LogicalPlan::Projection(_))
                && (in_join_rel_chain || info.join_rel.is_some())
            {
                next_in_join_rel_chain = true;
            }
        }

        self.walk_children(plan, outer_join_siblings, next_in_join_rel_chain, limit_ctx);
    }

    fn walk_children(
        &mut self,
        plan: &'plan LogicalPlan,
        outer_join_siblings: &[&'plan LogicalPlan],
        next_in_join_rel_chain: bool,
        limit_ctx: LimitContext,
    ) {
        let mut sqs: Vec<&'plan Subquery> = Vec::new();
        for_each_scalar_subquery(plan, |sq| sqs.push(sq));
        for sq in sqs {
            if self.visited_subqueries.insert(sq.clone())
                && let Some(&sub_root) = self.analyzer.subquery_roots.get(sq)
            {
                self.walk(sub_root, &[], false, LimitContext::None);
            }
        }

        match plan {
            LogicalPlan::Join(join) => {
                let next_limit = match limit_ctx {
                    LimitContext::None => LimitContext::None,
                    LimitContext::Direct | LimitContext::ThroughJoin => {
                        LimitContext::ThroughJoin
                    }
                };
                let mut left_sibs = Vec::with_capacity(outer_join_siblings.len() + 1);
                left_sibs.extend_from_slice(outer_join_siblings);
                left_sibs.push(&join.right);
                self.walk(&join.left, &left_sibs, false, next_limit);

                let mut right_sibs = Vec::with_capacity(outer_join_siblings.len() + 1);
                right_sibs.extend_from_slice(outer_join_siblings);
                right_sibs.push(&join.left);
                self.walk(&join.right, &right_sibs, false, next_limit);
            }
            LogicalPlan::Aggregate(agg) => {
                let sibs = if agg.group_expr.is_empty()
                    || matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)])
                {
                    &[]
                } else {
                    outer_join_siblings
                };
                let next_limit = if agg.group_expr.is_empty() {
                    LimitContext::None
                } else {
                    limit_ctx
                };
                self.walk(&agg.input, sibs, false, next_limit);
            }
            LogicalPlan::Window(window) => {
                self.walk(&window.input, &[], false, LimitContext::None);
            }
            LogicalPlan::Distinct(Distinct::All(input)) => {
                self.walk(input, outer_join_siblings, false, limit_ctx);
            }
            LogicalPlan::Sort(sort) => {
                let sibs = if sort.fetch.is_none() {
                    outer_join_siblings
                } else {
                    &[]
                };
                let next_limit = if sort.fetch.is_some() {
                    LimitContext::Direct
                } else {
                    limit_ctx
                };
                self.walk(&sort.input, sibs, false, next_limit);
            }
            LogicalPlan::Limit(limit) => {
                let has_fetch =
                    !matches!(limit.get_fetch_type(), Ok(FetchType::Literal(None)));
                let next_limit = if has_fetch {
                    LimitContext::Direct
                } else {
                    limit_ctx
                };
                self.walk(&limit.input, &[], false, next_limit);
            }
            LogicalPlan::Projection(proj) => self.walk(
                &proj.input,
                outer_join_siblings,
                next_in_join_rel_chain,
                limit_ctx,
            ),
            LogicalPlan::Filter(filter) => {
                self.walk(&filter.input, outer_join_siblings, false, limit_ctx)
            }
            LogicalPlan::Union(union) => {
                for input in &union.inputs {
                    self.walk(input, outer_join_siblings, false, limit_ctx);
                }
            }
            _ => {}
        }
    }
}

struct BuiltFilterFactored {
    shared_plan: Arc<LogicalPlan>,
    residual_filters: Vec<Option<Expr>>,
    widened_to_unfiltered: bool,
}

struct SlotRewrite {
    /// Pulled conjuncts from `rep` at this slot (in slot `@idx` coordinates)
    /// that are being replaced by `branches`. Any other conjunct at this slot
    /// was pinned higher up and must be preserved.
    rep_pulled: Vec<Expr>,
    /// Per-occurrence pulled conjunct lists to combine via disjunction, or
    /// `None` if at least one occurrence had no filter at this slot (unfiltered).
    branches: Option<Vec<Vec<Expr>>>,
}

fn conjunction_expr(exprs: Vec<Expr>) -> Option<Expr> {
    exprs.into_iter().reduce(|acc, e| {
        Expr::BinaryExpr(BinaryExpr::new(Box::new(acc), Operator::And, Box::new(e)))
    })
}

fn disjunction_expr(exprs: Vec<Expr>) -> Option<Expr> {
    exprs.into_iter().reduce(|acc, e| {
        Expr::BinaryExpr(BinaryExpr::new(Box::new(acc), Operator::Or, Box::new(e)))
    })
}

fn expr_sets_equal(a: &[Expr], b: &[Expr]) -> bool {
    a.len() == b.len() && a.iter().all(|e| b.contains(e))
}

fn scalar_as_i128(s: &ScalarValue) -> Option<i128> {
    match s {
        ScalarValue::Int8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::Int64(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt8(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt16(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt32(Some(v)) => Some(i128::from(*v)),
        ScalarValue::UInt64(Some(v)) => Some(i128::from(*v)),
        _ => None,
    }
}

fn scalar_from_i128_like(template: &ScalarValue, val: i128) -> Option<ScalarValue> {
    match template {
        ScalarValue::Int8(_) => {
            i8::try_from(val).ok().map(|v| ScalarValue::Int8(Some(v)))
        }
        ScalarValue::Int16(_) => {
            i16::try_from(val).ok().map(|v| ScalarValue::Int16(Some(v)))
        }
        ScalarValue::Int32(_) => {
            i32::try_from(val).ok().map(|v| ScalarValue::Int32(Some(v)))
        }
        ScalarValue::Int64(_) => {
            i64::try_from(val).ok().map(|v| ScalarValue::Int64(Some(v)))
        }
        ScalarValue::UInt8(_) => {
            u8::try_from(val).ok().map(|v| ScalarValue::UInt8(Some(v)))
        }
        ScalarValue::UInt16(_) => u16::try_from(val)
            .ok()
            .map(|v| ScalarValue::UInt16(Some(v))),
        ScalarValue::UInt32(_) => u32::try_from(val)
            .ok()
            .map(|v| ScalarValue::UInt32(Some(v))),
        ScalarValue::UInt64(_) => u64::try_from(val)
            .ok()
            .map(|v| ScalarValue::UInt64(Some(v))),
        _ => None,
    }
}

/// Extract `(col_idx, op, literal)` from a simple binary comparison between a
/// canonical `@idx` column and a non-null literal (normalizing literal-on-left).
fn extract_col_lit_cmp(expr: &Expr) -> Option<(usize, Operator, &ScalarValue)> {
    let Expr::BinaryExpr(bin) = strip_alias(expr) else {
        return None;
    };
    let op = bin.op;
    if !matches!(
        op,
        Operator::Eq | Operator::GtEq | Operator::LtEq | Operator::Gt | Operator::Lt
    ) {
        return None;
    }
    match (strip_alias(&bin.left), strip_alias(&bin.right)) {
        (Expr::Column(col), Expr::Literal(lit, _)) if !lit.is_null() => {
            Some((parse_canon_col_idx(col)?, op, lit))
        }
        (Expr::Literal(lit, _), Expr::Column(col)) if !lit.is_null() => {
            let flipped = match op {
                Operator::Eq => Operator::Eq,
                Operator::GtEq => Operator::LtEq,
                Operator::LtEq => Operator::GtEq,
                Operator::Gt => Operator::Lt,
                Operator::Lt => Operator::Gt,
                _ => return None,
            };
            Some((parse_canon_col_idx(col)?, flipped, lit))
        }
        _ => None,
    }
}

/// Extract closed inclusive integer bounds `(col_idx -> (lo, hi, template, count_consumed))`
/// implied by a branch's conjunct list.
fn extract_closed_int_bounds(
    conjuncts: &[Expr],
    schema: &DFSchema,
) -> HashMap<usize, (i128, i128, ScalarValue, usize)> {
    let mut bounds: HashMap<usize, (Option<i128>, Option<i128>, ScalarValue, usize)> =
        HashMap::new();
    for c in conjuncts {
        let Some((col_idx, op, lit)) = extract_col_lit_cmp(c) else {
            continue;
        };
        if col_idx >= schema.fields().len()
            || !schema.field(col_idx).data_type().is_integer()
        {
            continue;
        }
        let Some(val) = scalar_as_i128(lit) else {
            continue;
        };
        let entry = bounds
            .entry(col_idx)
            .or_insert_with(|| (None, None, lit.clone(), 0));
        match op {
            Operator::Eq => {
                entry.0 = Some(entry.0.map_or(val, |prev| prev.max(val)));
                entry.1 = Some(entry.1.map_or(val, |prev| prev.min(val)));
                entry.3 += 1;
            }
            Operator::GtEq => {
                entry.0 = Some(entry.0.map_or(val, |prev| prev.max(val)));
                entry.3 += 1;
            }
            Operator::LtEq => {
                entry.1 = Some(entry.1.map_or(val, |prev| prev.min(val)));
                entry.3 += 1;
            }
            Operator::Gt => {
                if let Some(v) = val.checked_add(1) {
                    entry.0 = Some(entry.0.map_or(v, |prev| prev.max(v)));
                    entry.3 += 1;
                }
            }
            Operator::Lt => {
                if let Some(v) = val.checked_sub(1) {
                    entry.1 = Some(entry.1.map_or(v, |prev| prev.min(v)));
                    entry.3 += 1;
                }
            }
            _ => {}
        }
    }
    bounds
        .into_iter()
        .filter_map(|(col_idx, (lo, hi, tmpl, used))| {
            let (lo, hi) = (lo?, hi?);
            (lo <= hi).then_some((col_idx, (lo, hi, tmpl, used)))
        })
        .collect()
}

fn make_canon_cmp(col_idx: usize, op: Operator, lit: ScalarValue) -> Expr {
    Expr::BinaryExpr(BinaryExpr::new(
        Box::new(Expr::Column(Column::new_unqualified(format!("@{col_idx}")))),
        op,
        Box::new(Expr::Literal(lit, None)),
    ))
}

/// Combine per-branch conjunct lists `(AND(B_0)) OR (AND(B_1)) OR ...` into a
/// simplified, 3VL-exact list of top-level conjuncts (in canonical `@idx`
/// coordinates):
/// 1. Factors out conjuncts common to ALL branches,
/// 2. Deduplicates identical varying branches,
/// 3. Coalesces adjacent/overlapping closed integer ranges on a single column
///    into minimal disjoint intervals,
/// 4. Extracts closed integer range envelopes when compound varying branches
///    all bound the same column (enabling single-column Parquet late
///    materialization and min/max row-group pruning).
fn combine_disjunction_conjuncts(branches: &[Vec<Expr>], schema: &DFSchema) -> Vec<Expr> {
    if branches.is_empty() || branches.iter().any(Vec::is_empty) {
        return Vec::new();
    }

    // 1. Common conjunct factoring.
    let mut common: Vec<Expr> = Vec::new();
    for c in &branches[0] {
        if !common.contains(c) && branches[1..].iter().all(|b| b.contains(c)) {
            common.push(c.clone());
        }
    }

    let mut varying_unique: Vec<Vec<Expr>> = Vec::new();
    for b in branches {
        let v: Vec<Expr> = b.iter().filter(|c| !common.contains(c)).cloned().collect();
        if v.is_empty() {
            // One branch has no varying conjunct beyond `common` -> disjunction
            // of varying parts is TRUE.
            return common;
        }
        if !varying_unique.iter().any(|prev| expr_sets_equal(prev, &v)) {
            varying_unique.push(v);
        }
    }

    if varying_unique.len() == 1 {
        common.extend(varying_unique.into_iter().next().unwrap());
        return common;
    }

    // 2. Try pure single-column integer interval coalescing across all varying
    // branches (e.g. `yr = 2001 OR yr = 2002` -> `yr >= 2001 AND yr <= 2002`,
    // or `[1..20] OR [21..40] OR ... OR [81..100]` -> `[1..100]`).
    let per_branch_bounds: Vec<HashMap<usize, (i128, i128, ScalarValue, usize)>> =
        varying_unique
            .iter()
            .map(|v| extract_closed_int_bounds(v, schema))
            .collect();

    if per_branch_bounds.iter().all(|m| m.len() == 1) {
        let first_col = *per_branch_bounds[0].keys().next().unwrap();
        let all_pure_same_col =
            per_branch_bounds
                .iter()
                .zip(varying_unique.iter())
                .all(|(m, v)| {
                    m.get(&first_col)
                        .is_some_and(|(_, _, _, used)| *used == v.len())
                });
        if all_pure_same_col {
            let tmpl = per_branch_bounds[0][&first_col].2.clone();
            let mut intervals: Vec<(i128, i128)> = per_branch_bounds
                .iter()
                .map(|m| {
                    let (lo, hi, _, _) = m[&first_col];
                    (lo, hi)
                })
                .collect();
            intervals.sort_unstable();
            let mut merged: Vec<(i128, i128)> = Vec::with_capacity(intervals.len());
            for (lo, hi) in intervals {
                if let Some(last) = merged.last_mut()
                    && lo <= last.1.saturating_add(1)
                {
                    last.1 = last.1.max(hi);
                    continue;
                }
                merged.push((lo, hi));
            }
            if merged.len() == 1 {
                let (lo, hi) = merged[0];
                if let (Some(lo_s), Some(hi_s)) = (
                    scalar_from_i128_like(&tmpl, lo),
                    scalar_from_i128_like(&tmpl, hi),
                ) {
                    if lo == hi {
                        common.push(make_canon_cmp(first_col, Operator::Eq, lo_s));
                    } else {
                        common.push(make_canon_cmp(first_col, Operator::GtEq, lo_s));
                        common.push(make_canon_cmp(first_col, Operator::LtEq, hi_s));
                    }
                    return common;
                }
            } else if merged.len() < varying_unique.len() {
                let mut disjuncts = Vec::with_capacity(merged.len());
                let mut all_ok = true;
                for (lo, hi) in merged {
                    let (Some(lo_s), Some(hi_s)) = (
                        scalar_from_i128_like(&tmpl, lo),
                        scalar_from_i128_like(&tmpl, hi),
                    ) else {
                        all_ok = false;
                        break;
                    };
                    if lo == hi {
                        disjuncts.push(make_canon_cmp(first_col, Operator::Eq, lo_s));
                    } else {
                        disjuncts.push(
                            conjunction_expr(vec![
                                make_canon_cmp(first_col, Operator::GtEq, lo_s),
                                make_canon_cmp(first_col, Operator::LtEq, hi_s),
                            ])
                            .unwrap(),
                        );
                    }
                }
                if all_ok && let Some(or_expr) = disjunction_expr(disjuncts) {
                    common.push(or_expr);
                    return common;
                }
            }
        }
    }

    // 3. Range envelope extraction for compound varying branches: if every
    // varying branch bounds the same integer column `c` within `[lo_i, hi_i]`
    // AND has additional predicates beyond `c`, prepend `c >= min(lo_i)` and
    // `c <= max(hi_i)` so Parquet RowFilter & PruningPredicate evaluate the
    // narrow bounding column first.
    let mut envelope_cols: Vec<usize> = per_branch_bounds[0].keys().copied().collect();
    envelope_cols.sort_unstable();
    for col_idx in envelope_cols {
        if !per_branch_bounds[1..]
            .iter()
            .all(|m| m.contains_key(&col_idx))
        {
            continue;
        }
        let any_extra_pred = per_branch_bounds
            .iter()
            .zip(varying_unique.iter())
            .any(|(m, v)| m[&col_idx].3 < v.len());
        if !any_extra_pred {
            continue;
        }
        let tmpl = per_branch_bounds[0][&col_idx].2.clone();
        let min_lo = per_branch_bounds
            .iter()
            .map(|m| m[&col_idx].0)
            .min()
            .unwrap();
        let max_hi = per_branch_bounds
            .iter()
            .map(|m| m[&col_idx].1)
            .max()
            .unwrap();
        if let (Some(lo_s), Some(hi_s)) = (
            scalar_from_i128_like(&tmpl, min_lo),
            scalar_from_i128_like(&tmpl, max_hi),
        ) {
            common.push(make_canon_cmp(col_idx, Operator::GtEq, lo_s));
            common.push(make_canon_cmp(col_idx, Operator::LtEq, hi_s));
        }
    }

    let disjuncts: Vec<Expr> = varying_unique
        .into_iter()
        .filter_map(conjunction_expr)
        .collect();
    if let Some(or_expr) = disjunction_expr(disjuncts) {
        common.push(or_expr);
    }
    common
}

fn is_blocking_root(mut plan: &LogicalPlan) -> bool {
    loop {
        match plan {
            LogicalPlan::SubqueryAlias(alias) => plan = &alias.input,
            LogicalPlan::Projection(p) => plan = &p.input,
            LogicalPlan::Filter(f) => plan = &f.input,
            LogicalPlan::Aggregate(_)
            | LogicalPlan::Window(_)
            | LogicalPlan::Distinct(_)
            | LogicalPlan::Sort(_)
            | LogicalPlan::Limit(_) => return true,
            _ => return false,
        }
    }
}

fn has_multi_slot_join_cross_variation(
    plan: &LogicalPlan,
    varying_slots: &[Vec<u16>],
    cur_path: &[u16],
) -> bool {
    match plan {
        LogicalPlan::SubqueryAlias(alias) => {
            has_multi_slot_join_cross_variation(&alias.input, varying_slots, cur_path)
        }
        LogicalPlan::Filter(filter) => {
            has_multi_slot_join_cross_variation(&filter.input, varying_slots, cur_path)
        }
        LogicalPlan::Join(join) => {
            let mut left_prefix = cur_path.to_vec();
            left_prefix.push(0);
            let mut right_prefix = cur_path.to_vec();
            right_prefix.push(1);
            let left_has = varying_slots
                .iter()
                .any(|p| p.starts_with(left_prefix.as_slice()));
            let right_has = varying_slots
                .iter()
                .any(|p| p.starts_with(right_prefix.as_slice()));
            if left_has && right_has {
                return true;
            }
            (left_has
                && has_multi_slot_join_cross_variation(
                    &join.left,
                    varying_slots,
                    &left_prefix,
                ))
                || (right_has
                    && has_multi_slot_join_cross_variation(
                        &join.right,
                        varying_slots,
                        &right_prefix,
                    ))
        }
        LogicalPlan::Union(union) => {
            for (idx, input) in union.inputs.iter().enumerate() {
                let mut child_prefix = cur_path.to_vec();
                child_prefix.push(idx as u16);
                if varying_slots
                    .iter()
                    .any(|p| p.starts_with(child_prefix.as_slice()))
                    && has_multi_slot_join_cross_variation(
                        input,
                        varying_slots,
                        &child_prefix,
                    )
                {
                    return true;
                }
            }
            false
        }
        LogicalPlan::Projection(p) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(&p.input, varying_slots, &cp)
        }
        LogicalPlan::Aggregate(a) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(&a.input, varying_slots, &cp)
        }
        LogicalPlan::Window(w) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(&w.input, varying_slots, &cp)
        }
        LogicalPlan::Distinct(Distinct::All(input)) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(input, varying_slots, &cp)
        }
        LogicalPlan::Sort(s) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(&s.input, varying_slots, &cp)
        }
        LogicalPlan::Limit(l) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            has_multi_slot_join_cross_variation(&l.input, varying_slots, &cp)
        }
        _ => false,
    }
}

fn any_path_under(
    slot_rewrites: &HashMap<Vec<u16>, SlotRewrite>,
    prefix: &[u16],
) -> bool {
    slot_rewrites
        .keys()
        .any(|k| k.len() >= prefix.len() && k.starts_with(prefix))
}

fn rewrite_plan_slots(
    plan: &LogicalPlan,
    slot_rewrites: &HashMap<Vec<u16>, SlotRewrite>,
    cur_path: &[u16],
) -> Option<LogicalPlan> {
    // Handle a slot rewrite anchored directly at `cur_path` (which sits on top
    // of a contiguous `Filter` chain above a skeleton node).
    if let Some(rewrite) = slot_rewrites.get(cur_path) {
        // Peel contiguous Filter / SubqueryAlias layers to collect all
        // existing conjuncts at this slot and locate the underlying base node.
        let mut alias_stack: Vec<TableReference> = Vec::new();
        let mut raw_preds: Vec<&Expr> = Vec::new();
        let mut cur = plan;
        loop {
            match cur {
                LogicalPlan::SubqueryAlias(alias) => {
                    alias_stack.push(alias.alias.clone());
                    cur = &alias.input;
                }
                LogicalPlan::Filter(filter) => {
                    split_logical_conjuncts(&filter.predicate, &mut raw_preds);
                    cur = &filter.input;
                }
                _ => break,
            }
        }

        // Fail closed if `cur` is a transparent `MaterializedCte(Cte)` wrapper
        // whose continuation may hold the actual slot's `Filter` / `TableScan`.
        if matches!(
            cur,
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(_))
        ) {
            return None;
        }

        // First rewrite any deeper slots below `cur` (if any exist).
        let base_has_deeper = slot_rewrites
            .keys()
            .any(|k| k.len() > cur_path.len() && k.starts_with(cur_path));
        let mut base = if base_has_deeper {
            rewrite_skeleton_node(cur, slot_rewrites, cur_path)?
        } else {
            cur.clone()
        };

        let base_schema = Arc::clone(base.schema());
        // Preserve any conjunct at this slot that was NOT in `rewrite.rep_pulled`
        // (i.e. pinned conjuncts).
        let mut final_canon_conjuncts: Vec<Expr> = Vec::new();
        for raw in raw_preds {
            if is_trivially_true_filter(raw) {
                continue;
            }
            let canon = canonicalize_pure_filter_expr(raw, &|col| {
                base_schema.index_of_column(col).ok()
            })?;
            if !rewrite.rep_pulled.contains(&canon)
                && !final_canon_conjuncts.contains(&canon)
            {
                final_canon_conjuncts.push(canon);
            }
        }

        // Append the combined disjunctive predicate for the pulled conjuncts
        // (or nothing if widened to unfiltered).
        if let Some(ref branches) = rewrite.branches {
            let combined = combine_disjunction_conjuncts(branches, &base_schema);
            for c in combined {
                if !final_canon_conjuncts.contains(&c) {
                    final_canon_conjuncts.push(c);
                }
            }
        }

        let resolved_conjuncts: Vec<Expr> = final_canon_conjuncts
            .iter()
            .map(|c| resolve_canon_expr_to_dfschema(c, &base_schema))
            .collect::<Option<Vec<_>>>()?;

        // CRITICAL: when `base` is a `TableScan`, update `TableScan.filters` so
        // Parquet row-group pruning hints match the widened disjunctive
        // predicate (never keeping the stale single-branch filter!).
        if let LogicalPlan::TableScan(scan) = base {
            let provider = source_as_provider(&scan.source).ok()?;
            let is_mem_table = provider.downcast_ref::<MemTable>().is_some();
            let new_scan_filters = if is_mem_table {
                Vec::new()
            } else {
                resolved_conjuncts.clone()
            };
            let rebuilt_scan = TableScanBuilder::from(scan)
                .with_filters(new_scan_filters)
                .build()
                .ok()?;
            base = LogicalPlan::TableScan(rebuilt_scan);
        }

        let mut out = if let Some(pred) = conjunction_expr(resolved_conjuncts) {
            LogicalPlan::Filter(Filter::try_new(pred, Arc::new(base)).ok()?)
        } else {
            base
        };

        for alias in alias_stack.into_iter().rev() {
            out = LogicalPlan::SubqueryAlias(
                SubqueryAlias::try_new(Arc::new(out), alias).ok()?,
            );
        }
        return Some(out);
    }

    match plan {
        LogicalPlan::SubqueryAlias(alias) => {
            let new_in = rewrite_plan_slots(&alias.input, slot_rewrites, cur_path)?;
            Some(LogicalPlan::SubqueryAlias(
                SubqueryAlias::try_new(Arc::new(new_in), alias.alias.clone()).ok()?,
            ))
        }
        LogicalPlan::Filter(filter) => {
            let new_in = rewrite_plan_slots(&filter.input, slot_rewrites, cur_path)?;
            Some(LogicalPlan::Filter(
                Filter::try_new(filter.predicate.clone(), Arc::new(new_in)).ok()?,
            ))
        }
        _ => rewrite_skeleton_node(plan, slot_rewrites, cur_path),
    }
}

fn rewrite_skeleton_node(
    plan: &LogicalPlan,
    slot_rewrites: &HashMap<Vec<u16>, SlotRewrite>,
    cur_path: &[u16],
) -> Option<LogicalPlan> {
    match plan {
        LogicalPlan::Projection(proj) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(&proj.input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Projection(
                Projection::try_new_with_schema(
                    proj.expr.clone(),
                    Arc::new(new_in),
                    Arc::clone(&proj.schema),
                )
                .ok()?,
            ))
        }
        LogicalPlan::Aggregate(agg) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(&agg.input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Aggregate(
                Aggregate::try_new_with_schema(
                    Arc::new(new_in),
                    agg.group_expr.clone(),
                    agg.aggr_expr.clone(),
                    Arc::clone(&agg.schema),
                )
                .ok()?,
            ))
        }
        LogicalPlan::Window(window) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(&window.input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Window(Window {
                input: Arc::new(new_in),
                window_expr: window.window_expr.clone(),
                schema: Arc::clone(&window.schema),
            }))
        }
        LogicalPlan::Distinct(Distinct::All(input)) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Distinct(Distinct::All(Arc::new(new_in))))
        }
        LogicalPlan::Sort(sort) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(&sort.input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Sort(Sort {
                expr: sort.expr.clone(),
                input: Arc::new(new_in),
                fetch: sort.fetch,
            }))
        }
        LogicalPlan::Limit(limit) => {
            let mut cp = cur_path.to_vec();
            cp.push(0);
            if !any_path_under(slot_rewrites, &cp) {
                return Some(plan.clone());
            }
            let new_in = rewrite_plan_slots(&limit.input, slot_rewrites, &cp)?;
            Some(LogicalPlan::Limit(Limit {
                skip: limit.skip.clone(),
                fetch: limit.fetch.clone(),
                input: Arc::new(new_in),
            }))
        }
        LogicalPlan::Join(join) => {
            let mut lp = cur_path.to_vec();
            lp.push(0);
            let mut rp = cur_path.to_vec();
            rp.push(1);
            let new_left = if any_path_under(slot_rewrites, &lp) {
                Arc::new(rewrite_plan_slots(&join.left, slot_rewrites, &lp)?)
            } else {
                Arc::clone(&join.left)
            };
            let new_right = if any_path_under(slot_rewrites, &rp) {
                Arc::new(rewrite_plan_slots(&join.right, slot_rewrites, &rp)?)
            } else {
                Arc::clone(&join.right)
            };
            Some(LogicalPlan::Join(Join {
                left: new_left,
                right: new_right,
                ..join.clone()
            }))
        }
        LogicalPlan::Union(union) => {
            let mut new_inputs = Vec::with_capacity(union.inputs.len());
            for (idx, input) in union.inputs.iter().enumerate() {
                let mut cp = cur_path.to_vec();
                cp.push(idx as u16);
                if any_path_under(slot_rewrites, &cp) {
                    new_inputs.push(Arc::new(rewrite_plan_slots(
                        input,
                        slot_rewrites,
                        &cp,
                    )?));
                } else {
                    new_inputs.push(Arc::clone(input));
                }
            }
            Some(LogicalPlan::Union(Union {
                inputs: new_inputs,
                schema: Arc::clone(&union.schema),
            }))
        }
        _ => {
            // Fail closed if deeper slot rewrites remain under an unhandled or
            // transparent wrapper node (e.g. `MaterializedCte(Cte)`).
            if slot_rewrites
                .keys()
                .any(|k| k.len() > cur_path.len() && k.starts_with(cur_path))
            {
                None
            } else {
                Some(plan.clone())
            }
        }
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct SharedScanKey {
    provider_ptr: usize,
    table_name: TableReference,
}

struct ScanSite<'plan> {
    scan_plan: &'plan LogicalPlan,
    scan: &'plan TableScan,
    required_cols: Vec<usize>,
    /// Pure filter conjuncts directly attached to this scan, in full source
    /// table column coordinates (`@src_col`).
    pred_conjuncts: Vec<Expr>,
    filter_ptrs: Vec<usize>,
    under_filtered_outer_join: bool,
    /// True when this scan feeds directly into a `Join` (with only transparent
    /// `Filter` / `Projection` / `SubqueryAlias` in between), rather than an
    /// `Aggregate` / `Window` / `Distinct` / `Union` / root.
    directly_under_join: bool,
    is_mem_table: bool,
}

#[allow(clippy::allow_attributes, clippy::mutable_key_type)]
struct SharedScanCollector<'a, 'plan> {
    analyzer: &'a Analyzer<'plan>,
    already_selected: &'a HashMap<usize, CseOccurrence<'plan>>,
    sites_by_table: IndexMap<SharedScanKey, Vec<ScanSite<'plan>>>,
    visited_groups: HashSet<usize>,
    visited_subqueries: HashSet<Subquery>,
}

fn is_potentially_metadata_foldable_aggregate(agg: &Aggregate) -> bool {
    if !agg.group_expr.is_empty() || agg.aggr_expr.is_empty() {
        return false;
    }
    agg.aggr_expr.iter().all(|expr| {
        let Expr::AggregateFunction(af) = strip_alias(expr) else {
            return false;
        };
        if af.params.distinct
            || af.params.filter.is_some()
            || !af.params.order_by.is_empty()
            || af.params.null_treatment.is_some()
        {
            return false;
        }
        matches!(af.func.name(), "count" | "min" | "max")
    })
}

impl<'plan> SharedScanCollector<'_, 'plan> {
    fn walk(
        &mut self,
        plan: &'plan LogicalPlan,
        outer_join_siblings: &[&'plan LogicalPlan],
        directly_under_join: bool,
        under_fetch_limit: bool,
        under_metadata_foldable_agg: bool,
    ) {
        if let LogicalPlan::SubqueryAlias(alias) = plan {
            self.walk(
                &alias.input,
                outer_join_siblings,
                directly_under_join,
                under_fetch_limit,
                under_metadata_foldable_agg,
            );
            return;
        }
        if let LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(cte)) = plan {
            if cte.scans().is_ok_and(|s| !s.is_empty()) {
                self.walk(cte.body(), &[], false, false, false);
            }
            self.walk(
                cte.continuation(),
                outer_join_siblings,
                false,
                under_fetch_limit,
                false,
            );
            return;
        }

        let ptr = plan_ptr(plan);
        if let Some(occ) = self.already_selected.get(&ptr) {
            if matches!(occ.kind, CseKind::Structural { .. })
                && self.visited_groups.insert(occ.group_id)
            {
                self.walk_children(occ.representative, &[], false, false, false);
            }
            return;
        }

        // Check if `plan` is the top of a contiguous `Filter* -> TableScan`
        // chain (allowing transparent `SubqueryAlias` layers).
        if matches!(plan, LogicalPlan::Filter(_) | LogicalPlan::TableScan(_))
            && let Some(handled) = self.try_collect_scan_chain(
                plan,
                outer_join_siblings,
                directly_under_join,
                under_fetch_limit,
                under_metadata_foldable_agg,
            )
            && handled
        {
            return;
        }

        self.walk_children(
            plan,
            outer_join_siblings,
            directly_under_join,
            under_fetch_limit,
            under_metadata_foldable_agg,
        );
    }

    /// Returns `Some(true)` if `plan` terminates in a `TableScan` and was
    /// fully handled (either recorded as a candidate or cleanly skipped).
    #[inline(never)]
    fn try_collect_scan_chain(
        &mut self,
        plan: &'plan LogicalPlan,
        outer_join_siblings: &[&'plan LogicalPlan],
        directly_under_join: bool,
        under_fetch_limit: bool,
        under_metadata_foldable_agg: bool,
    ) -> Option<bool> {
        let mut filter_nodes: Vec<&'plan Filter> = Vec::new();
        let mut filter_ptrs: Vec<usize> = Vec::new();
        let mut cur = plan;
        loop {
            match cur {
                LogicalPlan::SubqueryAlias(alias) => cur = &alias.input,
                LogicalPlan::Filter(f) => {
                    if self.already_selected.contains_key(&plan_ptr(cur)) {
                        return Some(false);
                    }
                    filter_nodes.push(f);
                    filter_ptrs.push(plan_ptr(cur));
                    cur = &f.input;
                }
                LogicalPlan::TableScan(scan) => {
                    // Always visit scalar subqueries inside any filters on this chain.
                    for f in &filter_nodes {
                        let mut sqs: Vec<&'plan Subquery> = Vec::new();
                        let _ = f.predicate.apply(|e| {
                            if let Expr::ScalarSubquery(sq) = e
                                && sq.outer_ref_columns.is_empty()
                            {
                                sqs.push(sq);
                            }
                            Ok(TreeNodeRecursion::Continue)
                        });
                        for sq in sqs {
                            if self.visited_subqueries.insert(sq.clone())
                                && let Some(&sub_root) =
                                    self.analyzer.subquery_roots.get(sq)
                            {
                                self.walk(sub_root, &[], false, false, false);
                            }
                        }
                    }

                    // Do not fuse scans beneath a streaming `Limit` or
                    // `Sort { fetch: Some(_) }` (TopN): materializing the full
                    // scan loses early termination and TopN dynamic-filter pruning.
                    if under_fetch_limit {
                        return Some(true);
                    }
                    if self.already_selected.contains_key(&plan_ptr(cur)) {
                        return Some(true);
                    }
                    if !scan.statistics_requests.is_empty()
                        || scan.fetch.is_some()
                        || scan.skip.is_some()
                    {
                        return Some(true);
                    }
                    let Ok(provider) = source_as_provider(&scan.source) else {
                        return Some(true);
                    };
                    let is_mem_table = provider.downcast_ref::<MemTable>().is_some();
                    #[cfg(feature = "parquet")]
                    let is_listing_table = provider
                        .downcast_ref::<crate::datasource::listing::ListingTable>()
                        .is_some();
                    #[cfg(not(feature = "parquet"))]
                    let is_listing_table = false;
                    if !(is_listing_table || is_mem_table && scan.filters.is_empty()) {
                        return Some(true);
                    }

                    let num_cols = scan.source.schema().fields().len();
                    let required_cols: Vec<usize> = match &scan.projection {
                        Some(p) => p.clone(),
                        None => (0..num_cols).collect(),
                    };
                    let mut pred_conjuncts: Vec<Expr> = Vec::new();
                    for f in &filter_nodes {
                        let mut raw = Vec::new();
                        split_logical_conjuncts(&f.predicate, &mut raw);
                        let in_schema = f.input.schema();
                        for c in raw {
                            if is_trivially_true_filter(c) {
                                continue;
                            }
                            // Pure filter check: rejects volatile functions
                            // (e.g. `random()`), subqueries, outer refs, etc.
                            let Some(canon) = canonicalize_pure_filter_expr(c, &|col| {
                                let proj_idx = in_schema.index_of_column(col).ok()?;
                                required_cols.get(proj_idx).copied()
                            }) else {
                                return Some(true);
                            };
                            if !pred_conjuncts.contains(&canon) {
                                pred_conjuncts.push(canon);
                            }
                        }
                    }

                    // Preserve zero-byte Parquet metadata-only aggregate folding
                    // (`MIN`/`MAX`/`COUNT` over an unfiltered Parquet scan).
                    if !is_mem_table
                        && under_metadata_foldable_agg
                        && pred_conjuncts.is_empty()
                        && scan.filters.is_empty()
                    {
                        return Some(true);
                    }

                    let provider_ptr = Arc::as_ptr(&provider).cast::<()>().addr();
                    let under_filtered_outer_join = outer_join_siblings
                        .iter()
                        .any(|sib| subtree_has_other_table_filter(sib, provider_ptr));
                    let key = SharedScanKey {
                        provider_ptr,
                        table_name: scan.table_name.clone(),
                    };
                    self.sites_by_table.entry(key).or_default().push(ScanSite {
                        scan_plan: cur,
                        scan,
                        required_cols,
                        pred_conjuncts,
                        filter_ptrs,
                        under_filtered_outer_join,
                        directly_under_join,
                        is_mem_table,
                    });
                    return Some(true);
                }
                _ => return Some(false),
            }
        }
    }

    fn walk_children(
        &mut self,
        plan: &'plan LogicalPlan,
        outer_join_siblings: &[&'plan LogicalPlan],
        directly_under_join: bool,
        under_fetch_limit: bool,
        under_metadata_foldable_agg: bool,
    ) {
        let mut sqs: Vec<&'plan Subquery> = Vec::new();
        for_each_scalar_subquery(plan, |sq| sqs.push(sq));
        for sq in sqs {
            if self.visited_subqueries.insert(sq.clone())
                && let Some(&sub_root) = self.analyzer.subquery_roots.get(sq)
            {
                self.walk(sub_root, &[], false, false, false);
            }
        }

        match plan {
            LogicalPlan::Join(join) => {
                let mut left_sibs = Vec::with_capacity(outer_join_siblings.len() + 1);
                left_sibs.extend_from_slice(outer_join_siblings);
                left_sibs.push(&join.right);
                self.walk(&join.left, &left_sibs, true, under_fetch_limit, false);

                let mut right_sibs = Vec::with_capacity(outer_join_siblings.len() + 1);
                right_sibs.extend_from_slice(outer_join_siblings);
                right_sibs.push(&join.left);
                self.walk(&join.right, &right_sibs, true, under_fetch_limit, false);
            }
            LogicalPlan::Aggregate(agg) => {
                // An ungrouped scalar aggregate always consumes 100% of its
                // input regardless of an enclosing `LIMIT k` (`k >= 1`), whereas
                // a grouped aggregate under `LIMIT` can early-stop via
                // `LimitedAggregateSink` / `LimitedDistinctSink`.
                let (sibs, next_limit) = if agg.group_expr.is_empty() {
                    (&[][..], false)
                } else if matches!(agg.group_expr.as_slice(), [Expr::GroupingSet(_)]) {
                    (&[][..], under_fetch_limit)
                } else {
                    (outer_join_siblings, under_fetch_limit)
                };
                let foldable = is_potentially_metadata_foldable_aggregate(agg);
                self.walk(&agg.input, sibs, false, next_limit, foldable);
            }
            LogicalPlan::Window(window) => {
                self.walk(&window.input, &[], false, false, false);
            }
            LogicalPlan::Distinct(Distinct::All(input)) => {
                self.walk(input, outer_join_siblings, false, under_fetch_limit, false);
            }
            LogicalPlan::Sort(sort) => {
                let (sibs, next_limit) = if sort.fetch.is_none() {
                    (outer_join_siblings, under_fetch_limit)
                } else {
                    (&[][..], true)
                };
                self.walk(&sort.input, sibs, false, next_limit, false);
            }
            LogicalPlan::Limit(limit) => {
                let is_zero_fetch =
                    matches!(limit.get_fetch_type(), Ok(FetchType::Literal(Some(0))));
                if is_zero_fetch {
                    return;
                }
                let has_fetch =
                    !matches!(limit.get_fetch_type(), Ok(FetchType::Literal(None)));
                self.walk(
                    &limit.input,
                    &[],
                    false,
                    under_fetch_limit || has_fetch,
                    false,
                );
            }
            LogicalPlan::Projection(proj) => self.walk(
                &proj.input,
                outer_join_siblings,
                directly_under_join,
                under_fetch_limit,
                under_metadata_foldable_agg,
            ),
            LogicalPlan::Filter(filter) => self.walk(
                &filter.input,
                outer_join_siblings,
                directly_under_join,
                under_fetch_limit,
                false,
            ),
            LogicalPlan::Union(union) => {
                for input in &union.inputs {
                    self.walk(
                        input,
                        outer_join_siblings,
                        false,
                        under_fetch_limit,
                        false,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Returns true if `plan` contains a non-trivial filter outside scans of
/// `self_provider_ptr` (so sibling filtered scans of the same table do not
/// prevent shared-scan fusion, while selective dimension joins still guard
/// `#176`/`#206` dynamic filter pushdown).
fn subtree_has_other_table_filter(plan: &LogicalPlan, self_provider_ptr: usize) -> bool {
    fn is_self_scan_chain(mut node: &LogicalPlan, self_provider_ptr: usize) -> bool {
        loop {
            match node {
                LogicalPlan::SubqueryAlias(alias) => node = &alias.input,
                LogicalPlan::Filter(f) => node = &f.input,
                LogicalPlan::TableScan(scan) => {
                    return source_as_provider(&scan.source).is_ok_and(|p| {
                        Arc::as_ptr(&p).cast::<()>().addr() == self_provider_ptr
                    });
                }
                _ => return false,
            }
        }
    }

    let mut found = false;
    let _ = plan.apply(|node| {
        if matches!(node, LogicalPlan::Filter(_) | LogicalPlan::TableScan(_))
            && is_self_scan_chain(node, self_provider_ptr)
        {
            return Ok(TreeNodeRecursion::Jump);
        }
        match node {
            LogicalPlan::Filter(filter)
                if !is_trivially_true_filter(&filter.predicate) =>
            {
                found = true;
                return Ok(TreeNodeRecursion::Stop);
            }
            LogicalPlan::TableScan(scan)
                if scan.filters.iter().any(|f| !is_trivially_true_filter(f)) =>
            {
                found = true;
                return Ok(TreeNodeRecursion::Stop);
            }
            LogicalPlan::Join(join)
                if join
                    .filter
                    .as_ref()
                    .is_some_and(|f| !is_trivially_true_filter(f)) =>
            {
                found = true;
                return Ok(TreeNodeRecursion::Stop);
            }
            LogicalPlan::MaterializedCte(MaterializedCtePlan::Cte(_)) => {
                return Ok(TreeNodeRecursion::Jump);
            }
            _ => {}
        }
        Ok(TreeNodeRecursion::Continue)
    });
    found
}
