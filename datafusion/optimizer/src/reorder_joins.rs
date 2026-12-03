// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! General-purpose logical join optimization rules:
//!
//! 1. [`PushDownSemiJoin`]: cost-guided algebraic pushdown of `LeftSemi` joins
//!    through `Inner` (and preserved-side `Left`) joins when the semi-join keys
//!    belong to a single side and the semi-join reduces cardinality.
//! 2. [`ReorderJoins`]: DPsize cost-based multi-way `Inner` join reordering
//!    over table statistics (`TableSource::statistics`) and predicate selectivity
//!    estimates, minimizing hash-join build + probe cost.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use datafusion_common::tree_node::Transformed;
use datafusion_common::{Column, DFSchemaRef, JoinConstraint, JoinType, NullEquality, Result};
use datafusion_expr::logical_plan::{Join, LogicalPlan, Projection};
use datafusion_expr::utils::split_conjunction;
use datafusion_expr::{Expr, Operator, and, build_join_schema};

use crate::{ApplyOrder, OptimizerConfig, OptimizerRule};

const MAX_DP_TABLES: usize = 12;
const BUILD_COST_WEIGHT: f64 = 2.5;
const PROBE_COST_WEIGHT: f64 = 1.0;
const MIN_IMPROVEMENT_RATIO: f64 = 0.99;

/// Estimated `(base_rows, est_rows)` for a subplan.
///
/// `base_rows` tracks the unfiltered base domain size of the driving table (used
/// for FK-PK containment join selectivity `1 / min(base_a, base_b)`), while
/// `est_rows` is the estimated post-filter/post-join row count.
#[derive(Debug, Clone, Copy)]
struct CardEstimate {
    base_rows: f64,
    est_rows: f64,
    has_stats: bool,
}

impl CardEstimate {
    fn unknown() -> Self {
        Self {
            base_rows: 1_000_000.0,
            est_rows: 1_000_000.0,
            has_stats: false,
        }
    }

    fn from_rows(rows: f64) -> Self {
        let r = rows.max(1.0);
        Self {
            base_rows: r,
            est_rows: r,
            has_stats: true,
        }
    }

    fn apply_selectivity(self, sel: f64) -> Self {
        Self {
            base_rows: self.base_rows,
            est_rows: (self.est_rows * sel).max(1.0),
            has_stats: self.has_stats,
        }
    }
}

/// Standard predicate selectivity heuristic (System-R / Selinger style).
fn expr_selectivity(expr: &Expr) -> f64 {
    match expr {
        Expr::BinaryExpr(bin) => match bin.op {
            Operator::And => (expr_selectivity(&bin.left) * expr_selectivity(&bin.right))
                .max(0.001),
            Operator::Or => {
                let s1 = expr_selectivity(&bin.left);
                let s2 = expr_selectivity(&bin.right);
                (1.0 - (1.0 - s1) * (1.0 - s2)).clamp(0.001, 0.95)
            }
            Operator::Eq => 0.1,
            Operator::NotEq => 0.9,
            Operator::Lt | Operator::LtEq | Operator::Gt | Operator::GtEq => 0.3,
            _ => 0.5,
        },
        Expr::Between(b) => {
            if b.negated {
                0.75
            } else {
                0.15
            }
        }
        Expr::InList(in_list) => {
            let k = in_list.list.len().max(1) as f64;
            let sel = (0.1 * k).min(0.5);
            if in_list.negated { 1.0 - sel } else { sel }
        }
        Expr::Like(like) => {
            if like.negated {
                0.9
            } else {
                0.1
            }
        }
        Expr::IsNull(_) => 0.05,
        Expr::IsNotNull(_) => 0.95,
        Expr::Not(inner) => (1.0 - expr_selectivity(inner)).clamp(0.05, 0.95),
        _ => 0.5,
    }
}

fn filters_selectivity(filters: &[Expr]) -> f64 {
    let mut sel = 1.0_f64;
    for f in filters {
        for conj in split_conjunction(f) {
            sel *= expr_selectivity(conj);
        }
    }
    sel.max(0.001)
}

fn join_cardinality_with_domain(
    a: CardEstimate,
    b: CardEstimate,
    key_domain: f64,
    filter: Option<&Expr>,
) -> CardEstimate {
    let has_stats = a.has_stats || b.has_stats;
    let domain = key_domain.max(1.0);
    let mut est = ((a.est_rows * b.est_rows) / domain).clamp(1.0, a.est_rows * b.est_rows);
    if let Some(f) = filter {
        est = (est * expr_selectivity(f)).max(1.0);
    }
    CardEstimate {
        base_rows: a.base_rows.max(b.base_rows),
        est_rows: est,
        has_stats,
    }
}

fn join_cardinality(a: CardEstimate, b: CardEstimate, filter: Option<&Expr>) -> CardEstimate {
    let domain = a.base_rows.min(b.base_rows).max(1.0);
    join_cardinality_with_domain(a, b, domain, filter)
}

fn hash_join_step_cost(a: CardEstimate, b: CardEstimate) -> f64 {
    let small = a.est_rows.min(b.est_rows);
    let large = a.est_rows.max(b.est_rows);
    BUILD_COST_WEIGHT * small + PROBE_COST_WEIGHT * large
}

fn estimate_plan_card(plan: &LogicalPlan) -> CardEstimate {
    match plan {
        LogicalPlan::TableScan(scan) => {
            let base = scan
                .source
                .statistics()
                .and_then(|s| s.num_rows.get_value().copied())
                .map(|n| CardEstimate::from_rows(n as f64))
                .unwrap_or_else(CardEstimate::unknown);
            let mut est = base.apply_selectivity(filters_selectivity(&scan.filters));
            if let Some(fetch) = scan.fetch {
                est.est_rows = est.est_rows.min((fetch as f64).max(1.0));
            }
            est
        }
        LogicalPlan::Filter(filter) => {
            let input = estimate_plan_card(&filter.input);
            input.apply_selectivity(filters_selectivity(std::slice::from_ref(
                &filter.predicate,
            )))
        }
        LogicalPlan::Projection(p) => estimate_plan_card(&p.input),
        LogicalPlan::SubqueryAlias(a) => estimate_plan_card(&a.input),
        LogicalPlan::Sort(s) => {
            let mut est = estimate_plan_card(&s.input);
            if let Some(fetch) = s.fetch {
                est.est_rows = est.est_rows.min((fetch as f64).max(1.0));
            }
            est
        }
        LogicalPlan::Limit(l) => {
            let mut est = estimate_plan_card(&l.input);
            if let Some(fetch) = l.fetch.as_ref().and_then(|e| match e.as_ref() {
                Expr::Literal(s, _) => s.to_string().parse::<f64>().ok(),
                _ => None,
            }) {
                est.est_rows = est.est_rows.min(fetch.max(1.0));
            }
            est
        }
        LogicalPlan::Aggregate(agg) => {
            let input = estimate_plan_card(&agg.input);
            if agg.group_expr.is_empty() {
                CardEstimate {
                    base_rows: 1.0,
                    est_rows: 1.0,
                    has_stats: input.has_stats,
                }
            } else {
                // Grouped aggregate reduces cardinality; keep base_rows bounded.
                let reduced = (input.est_rows * 0.2).max(1.0);
                CardEstimate {
                    base_rows: input.base_rows.min(reduced * 5.0),
                    est_rows: reduced,
                    has_stats: input.has_stats,
                }
            }
        }
        LogicalPlan::Join(join) => {
            let l = estimate_plan_card(&join.left);
            let r = estimate_plan_card(&join.right);
            match join.join_type {
                JoinType::Inner => join_cardinality(l, r, join.filter.as_ref()),
                JoinType::LeftSemi | JoinType::LeftMark => {
                    let est = l.est_rows.min(r.est_rows).max(1.0);
                    CardEstimate {
                        base_rows: l.base_rows,
                        est_rows: est,
                        has_stats: l.has_stats || r.has_stats,
                    }
                }
                JoinType::RightSemi | JoinType::RightMark => {
                    let est = l.est_rows.min(r.est_rows).max(1.0);
                    CardEstimate {
                        base_rows: r.base_rows,
                        est_rows: est,
                        has_stats: l.has_stats || r.has_stats,
                    }
                }
                JoinType::LeftAnti => CardEstimate {
                    base_rows: l.base_rows,
                    est_rows: (l.est_rows * 0.5).max(1.0),
                    has_stats: l.has_stats || r.has_stats,
                },
                JoinType::RightAnti => CardEstimate {
                    base_rows: r.base_rows,
                    est_rows: (r.est_rows * 0.5).max(1.0),
                    has_stats: l.has_stats || r.has_stats,
                },
                JoinType::Left => l,
                JoinType::Right => r,
                JoinType::Full => CardEstimate {
                    base_rows: l.base_rows + r.base_rows,
                    est_rows: l.est_rows + r.est_rows,
                    has_stats: l.has_stats || r.has_stats,
                },
            }
        }
        LogicalPlan::EmptyRelation(e) => CardEstimate::from_rows(if e.produce_one_row {
            1.0
        } else {
            0.0
        }),
        LogicalPlan::Values(v) => CardEstimate::from_rows(v.values.len() as f64),
        _ => CardEstimate::unknown(),
    }
}

/// Returns true if a `Projection` selects a plain subset/reordering of input
/// columns without renaming or computing new expressions.
fn is_plain_column_projection(proj: &Projection) -> bool {
    proj.expr.iter().all(|e| match e {
        Expr::Column(c) => proj.input.schema().has_column(c),
        _ => false,
    })
}

fn expr_cols_in_schema(expr: &Expr, schema: &DFSchemaRef) -> bool {
    expr.column_refs().into_iter().all(|c| schema.has_column(c))
}

fn filter_cols_in_schemas(
    filter: Option<&Expr>,
    left_schema: &DFSchemaRef,
    right_schema: &DFSchemaRef,
) -> bool {
    let Some(expr) = filter else {
        return true;
    };
    expr.column_refs()
        .into_iter()
        .all(|c| left_schema.has_column(c) || right_schema.has_column(c))
}

/// Cost-guided algebraic pushdown of `LeftSemi` joins through `Inner` (and
/// preserved-side `Left`) joins.
///
/// Rewrites `(A ⋈ B) ⋉ S` to `(A ⋉ S) ⋈ B` (or `A ⋈ (B ⋉ S)`) when:
/// - `S`'s left keys and residual filter reference only one child (`A` or `B`),
/// - `S` is expected to shrink that child (`est(S) < est(target)`), and
/// - pushing is estimated to reduce intermediate cardinality (`est(target ⋉ S) < est(A ⋈ B)`).
#[derive(Default, Debug)]
pub struct PushDownSemiJoin {}

impl PushDownSemiJoin {
    pub fn new() -> Self {
        Self {}
    }
}

impl OptimizerRule for PushDownSemiJoin {
    fn name(&self) -> &str {
        "push_down_semi_join"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if !config.options().optimizer.join_reordering {
            return Ok(Transformed::no(plan));
        }
        let LogicalPlan::Join(semi) = plan else {
            return Ok(Transformed::no(plan));
        };
        if semi.join_type != JoinType::LeftSemi
            || semi.join_constraint != JoinConstraint::On
            || semi.null_aware
            || semi.on.is_empty()
        {
            return Ok(Transformed::no(LogicalPlan::Join(semi)));
        }

        // Unwrap an intervening pure column-subset Projection if present.
        let (outer_proj_exprs, inner_plan): (Option<Vec<Expr>>, &LogicalPlan) =
            match semi.left.as_ref() {
                LogicalPlan::Projection(p) if is_plain_column_projection(p) => {
                    (Some(p.expr.clone()), p.input.as_ref())
                }
                other => (None, other),
            };

        let LogicalPlan::Join(child_join) = inner_plan else {
            return Ok(Transformed::no(LogicalPlan::Join(semi)));
        };
        if !matches!(child_join.join_type, JoinType::Inner | JoinType::Left) {
            return Ok(Transformed::no(LogicalPlan::Join(semi)));
        }

        let left_schema = child_join.left.schema();
        let right_schema = child_join.right.schema();
        let semi_right_schema = semi.right.schema();

        let keys_in_left = semi
            .on
            .iter()
            .all(|(l, _)| expr_cols_in_schema(l, left_schema))
            && filter_cols_in_schemas(semi.filter.as_ref(), left_schema, semi_right_schema);
        let keys_in_right = child_join.join_type == JoinType::Inner
            && semi
                .on
                .iter()
                .all(|(l, _)| expr_cols_in_schema(l, right_schema))
            && filter_cols_in_schemas(
                semi.filter.as_ref(),
                right_schema,
                semi_right_schema,
            );

        // Require unambiguous single-side ownership.
        let push_to_left = match (keys_in_left, keys_in_right) {
            (true, false) => true,
            (false, true) => false,
            _ => return Ok(Transformed::no(LogicalPlan::Join(semi))),
        };

        let target_card = if push_to_left {
            estimate_plan_card(&child_join.left)
        } else {
            estimate_plan_card(&child_join.right)
        };
        let semi_card = estimate_plan_card(&semi.right);
        let child_join_card = estimate_plan_card(inner_plan);

        // Require real stats and a clear cardinality win before pushing.
        // Avoid pushing a large semi-join (e.g. an unfiltered fact-table self-join)
        // below a selective join that already shrinks the stream.
        if !(target_card.has_stats && semi_card.has_stats) {
            return Ok(Transformed::no(LogicalPlan::Join(semi)));
        }
        let pushed_target_est = target_card.est_rows.min(semi_card.est_rows);
        if semi_card.est_rows >= target_card.est_rows * 0.5
            || pushed_target_est >= child_join_card.est_rows
        {
            return Ok(Transformed::no(LogicalPlan::Join(semi)));
        }

        let mut new_child_join = child_join.clone();
        if push_to_left {
            let new_semi = LogicalPlan::Join(Join {
                left: Arc::clone(&child_join.left),
                right: Arc::clone(&semi.right),
                on: semi.on,
                filter: semi.filter,
                join_type: JoinType::LeftSemi,
                join_constraint: JoinConstraint::On,
                schema: Arc::clone(child_join.left.schema()),
                null_equality: semi.null_equality,
                null_aware: false,
            });
            new_child_join.left = Arc::new(new_semi);
        } else {
            let new_semi = LogicalPlan::Join(Join {
                left: Arc::clone(&child_join.right),
                right: Arc::clone(&semi.right),
                on: semi.on,
                filter: semi.filter,
                join_type: JoinType::LeftSemi,
                join_constraint: JoinConstraint::On,
                schema: Arc::clone(child_join.right.schema()),
                null_equality: semi.null_equality,
                null_aware: false,
            });
            new_child_join.right = Arc::new(new_semi);
        }

        let rebuilt = LogicalPlan::Join(new_child_join);
        let final_plan = if let Some(exprs) = outer_proj_exprs {
            LogicalPlan::Projection(Projection::try_new(exprs, Arc::new(rebuilt))?)
        } else {
            rebuilt
        };
        Ok(Transformed::yes(final_plan))
    }
}

/// Cost-based multi-way `Inner` join reordering using DPsize over table
/// statistics (`TableSource::statistics`) and predicate selectivity estimates.
#[derive(Default, Debug)]
pub struct ReorderJoins {}

impl ReorderJoins {
    pub fn new() -> Self {
        Self {}
    }
}

#[derive(Debug, Clone)]
struct EquiEdge {
    left_expr: Expr,
    right_expr: Expr,
    left_mask: u32,
    right_mask: u32,
    /// Estimated domain size of this equi-join key from its join-key equivalence
    /// class (the minimum `base_rows` among all tables participating in the
    /// transitive closure of this join key). Prevents many-to-many FK-FK edges
    /// (e.g. `c_nationkey = s_nationkey` when `nation` has 25 rows) from being
    /// mistaken for high-cardinality unique-key joins.
    key_domain: f64,
}

#[derive(Debug, Clone)]
struct ResidualPred {
    expr: Expr,
    mask: u32,
}

struct CollectedGraph {
    leaves: Vec<LogicalPlan>,
    leaf_cards: Vec<CardEstimate>,
    equi_edges: Vec<EquiEdge>,
    residual_preds: Vec<ResidualPred>,
    orig_cost: f64,
}

fn is_reorderable_inner_join(join: &Join) -> bool {
    join.join_type == JoinType::Inner
        && join.join_constraint == JoinConstraint::On
        && join.null_equality == NullEquality::NullEqualsNothing
        && !join.null_aware
}

/// Collect a maximal contiguous `Inner` join tree into leaves, equi-edges, and
/// residual predicates, while also computing the original join tree's cost under
/// the exact same model.
fn collect_inner_join_graph(plan: &LogicalPlan) -> Option<CollectedGraph> {
    let mut leaves: Vec<LogicalPlan> = Vec::new();
    let mut raw_on: Vec<(Expr, Expr)> = Vec::new();
    let mut raw_filters: Vec<Expr> = Vec::new();

    fn walk(
        node: &LogicalPlan,
        leaves: &mut Vec<LogicalPlan>,
        raw_on: &mut Vec<(Expr, Expr)>,
        raw_filters: &mut Vec<Expr>,
    ) -> Option<(CardEstimate, f64)> {
        let target = match node {
            LogicalPlan::Projection(p) if is_plain_column_projection(p) => {
                p.input.as_ref()
            }
            other => other,
        };
        if let LogicalPlan::Join(join) = target
            && is_reorderable_inner_join(join)
        {
            let (l_card, l_cost) = walk(&join.left, leaves, raw_on, raw_filters)?;
            let (r_card, r_cost) = walk(&join.right, leaves, raw_on, raw_filters)?;
            raw_on.extend(join.on.iter().cloned());
            if let Some(f) = &join.filter {
                for conj in split_conjunction(f) {
                    raw_filters.push(conj.clone());
                }
            }
            let step_cost = hash_join_step_cost(l_card, r_card);
            let out_card = join_cardinality(l_card, r_card, join.filter.as_ref());
            return Some((out_card, l_cost + r_cost + step_cost));
        }
        let card = estimate_plan_card(node);
        leaves.push(node.clone());
        Some((card, 0.0))
    }

    let (_, orig_cost) = walk(plan, &mut leaves, &mut raw_on, &mut raw_filters)?;
    let n = leaves.len();
    if !(3..=MAX_DP_TABLES).contains(&n) {
        return None;
    }

    let leaf_cards: Vec<CardEstimate> = leaves.iter().map(estimate_plan_card).collect();
    let stats_count = leaf_cards.iter().filter(|c| c.has_stats).count();
    if stats_count < 2 {
        return None;
    }

    // Ensure leaf schemas have disjoint qualified columns so reordered joins
    // never collide on column resolution.
    let mut col_to_leaf: HashMap<Column, usize> = HashMap::new();
    for (idx, leaf) in leaves.iter().enumerate() {
        let schema = leaf.schema();
        for i in 0..schema.fields().len() {
            let (qual, field) = schema.qualified_field(i);
            let col = Column::new(qual.cloned(), field.name());
            if col_to_leaf.insert(col, idx).is_some() {
                return None;
            }
        }
    }

    let mask_for_expr = |expr: &Expr| -> Option<u32> {
        let mut mask = 0u32;
        for col in expr.column_refs() {
            if let Some(&idx) = col_to_leaf.get(col) {
                mask |= 1u32 << idx;
            } else {
                // Fallback: match by field lookup in leaf schemas.
                let mut found = None;
                for (idx, leaf) in leaves.iter().enumerate() {
                    if leaf.schema().has_column(col) {
                        if found.is_some() {
                            return None;
                        }
                        found = Some(idx);
                    }
                }
                mask |= 1u32 << found?;
            }
        }
        Some(mask)
    };

    let mut equi_edges = Vec::with_capacity(raw_on.len());
    let mut residual_preds = Vec::with_capacity(raw_filters.len());

    // Union-Find over column expressions in equi-join predicates to compute each
    // key equivalence class's minimum base_rows (the true FK/PK key domain).
    let mut expr_ids: HashMap<Expr, usize> = HashMap::new();
    let mut uf_parent: Vec<usize> = Vec::new();
    let mut uf_min_base: Vec<f64> = Vec::new();

    fn uf_find(parent: &mut [usize], mut x: usize) -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    }
    let intern_expr = |expr: &Expr,
                       mask: u32,
                       expr_ids: &mut HashMap<Expr, usize>,
                       uf_parent: &mut Vec<usize>,
                       uf_min_base: &mut Vec<f64>|
     -> usize {
        if let Some(&id) = expr_ids.get(expr) {
            return id;
        }
        let id = uf_parent.len();
        expr_ids.insert(expr.clone(), id);
        uf_parent.push(id);
        let mut min_b = f64::INFINITY;
        for i in 0..leaves.len() {
            if (mask & (1u32 << i)) != 0 {
                min_b = min_b.min(leaf_cards[i].base_rows);
            }
        }
        uf_min_base.push(if min_b.is_finite() { min_b.max(1.0) } else { 1.0 });
        id
    };

    for (l_expr, r_expr) in raw_on {
        let lm = mask_for_expr(&l_expr)?;
        let rm = mask_for_expr(&r_expr)?;
        if lm == 0 || rm == 0 || (lm & rm) != 0 {
            residual_preds.push(ResidualPred {
                expr: l_expr.eq(r_expr),
                mask: lm | rm,
            });
        } else {
            let lid = intern_expr(&l_expr, lm, &mut expr_ids, &mut uf_parent, &mut uf_min_base);
            let rid = intern_expr(&r_expr, rm, &mut expr_ids, &mut uf_parent, &mut uf_min_base);
            let rl = uf_find(&mut uf_parent, lid);
            let rr = uf_find(&mut uf_parent, rid);
            if rl != rr {
                uf_parent[rr] = rl;
                uf_min_base[rl] = uf_min_base[rl].min(uf_min_base[rr]);
            }
            equi_edges.push(EquiEdge {
                left_expr: l_expr,
                right_expr: r_expr,
                left_mask: lm,
                right_mask: rm,
                key_domain: 1.0,
            });
        }
    }
    for e in &mut equi_edges {
        let lid = expr_ids[&e.left_expr];
        let root = uf_find(&mut uf_parent, lid);
        e.key_domain = uf_min_base[root].max(1.0);
    }
    for f in raw_filters {
        let m = mask_for_expr(&f)?;
        residual_preds.push(ResidualPred { expr: f, mask: m });
    }

    Some(CollectedGraph {
        leaves,
        leaf_cards,
        equi_edges,
        residual_preds,
        orig_cost,
    })
}

#[derive(Clone)]
struct DpEntry {
    card: CardEstimate,
    cost: f64,
    split: Option<(u32, u32)>,
}

fn solve_dp(graph: &CollectedGraph) -> Option<(Vec<Option<DpEntry>>, f64)> {
    let n = graph.leaves.len();
    let full: u32 = (1u32 << n) - 1;
    let mut dp: Vec<Option<DpEntry>> = vec![None; (full as usize) + 1];

    for i in 0..n {
        dp[1usize << i] = Some(DpEntry {
            card: graph.leaf_cards[i],
            cost: 0.0,
            split: None,
        });
    }

    // Group masks by popcount (DPsize).
    let mut by_size: Vec<Vec<u32>> = vec![Vec::new(); n + 1];
    for m in 1..=full {
        by_size[m.count_ones() as usize].push(m);
    }

    for size in 2..=n {
        for &mask in &by_size[size] {
            let mut best: Option<DpEntry> = None;
            // Enumerate non-empty proper subsets sub of mask with sub < (mask ^ sub).
            let mut sub = (mask - 1) & mask;
            while sub > 0 {
                let other = mask ^ sub;
                if sub < other
                    && let (Some(a), Some(b)) = (&dp[sub as usize], &dp[other as usize])
                {
                    let mut combined_domain = 1.0_f64;
                    let mut edge_count = 0usize;
                    for e in &graph.equi_edges {
                        let connects = ((e.left_mask & sub) == e.left_mask
                            && (e.right_mask & other) == e.right_mask)
                            || ((e.left_mask & other) == e.left_mask
                                && (e.right_mask & sub) == e.right_mask);
                        if connects {
                            combined_domain *= e.key_domain;
                            edge_count += 1;
                        }
                    }
                    if edge_count > 0 {
                        // A join's composite key domain cannot exceed the smaller
                        // participating relation's base row count: a table with N
                        // rows has at most N distinct key tuples.
                        let max_domain = a.card.base_rows.min(b.card.base_rows).max(1.0);
                        let effective_domain = combined_domain.min(max_domain);
                        let mut res_sel = 1.0_f64;
                        for rp in &graph.residual_preds {
                            if (rp.mask & mask) == rp.mask
                                && (rp.mask & sub) != rp.mask
                                && (rp.mask & other) != rp.mask
                            {
                                res_sel *= expr_selectivity(&rp.expr);
                            }
                        }
                        let mut out_card = join_cardinality_with_domain(
                            a.card,
                            b.card,
                            effective_domain,
                            None,
                        );
                        if res_sel < 1.0 {
                            out_card = out_card.apply_selectivity(res_sel);
                        }
                        let total_cost =
                            a.cost + b.cost + hash_join_step_cost(a.card, b.card);
                        if best.as_ref().is_none_or(|cur| total_cost < cur.cost) {
                            // Prefer putting larger (probe) side on left, smaller (build) side on right.
                            let (left_m, right_m) = if a.card.est_rows >= b.card.est_rows {
                                (sub, other)
                            } else {
                                (other, sub)
                            };
                            best = Some(DpEntry {
                                card: out_card,
                                cost: total_cost,
                                split: Some((left_m, right_m)),
                            });
                        }
                    }
                }
                sub = (sub - 1) & mask;
            }
            dp[mask as usize] = best;
        }
    }

    let final_cost = dp[full as usize].as_ref()?.cost;
    Some((dp, final_cost))
}

fn build_plan_from_dp(
    mask: u32,
    dp: &[Option<DpEntry>],
    graph: &CollectedGraph,
    used_equi: &mut HashSet<usize>,
    used_res: &mut HashSet<usize>,
) -> Result<LogicalPlan> {
    let entry = dp[mask as usize].as_ref().expect("solved DP entry");
    let Some((left_m, right_m)) = entry.split else {
        let idx = mask.trailing_zeros() as usize;
        return Ok(graph.leaves[idx].clone());
    };

    let left_plan = build_plan_from_dp(left_m, dp, graph, used_equi, used_res)?;
    let right_plan = build_plan_from_dp(right_m, dp, graph, used_equi, used_res)?;

    let mut on = Vec::new();
    for (idx, e) in graph.equi_edges.iter().enumerate() {
        if used_equi.contains(&idx) {
            continue;
        }
        if (e.left_mask & left_m) == e.left_mask
            && (e.right_mask & right_m) == e.right_mask
        {
            on.push((e.left_expr.clone(), e.right_expr.clone()));
            used_equi.insert(idx);
        } else if (e.left_mask & right_m) == e.left_mask
            && (e.right_mask & left_m) == e.right_mask
        {
            on.push((e.right_expr.clone(), e.left_expr.clone()));
            used_equi.insert(idx);
        }
    }

    let mut filter: Option<Expr> = None;
    for (idx, rp) in graph.residual_preds.iter().enumerate() {
        if used_res.contains(&idx) {
            continue;
        }
        if (rp.mask & mask) == rp.mask {
            filter = Some(match filter {
                Some(prev) => and(prev, rp.expr.clone()),
                None => rp.expr.clone(),
            });
            used_res.insert(idx);
        }
    }

    let schema = Arc::new(build_join_schema(
        left_plan.schema(),
        right_plan.schema(),
        &JoinType::Inner,
    )?);

    Ok(LogicalPlan::Join(Join {
        left: Arc::new(left_plan),
        right: Arc::new(right_plan),
        on,
        filter,
        join_type: JoinType::Inner,
        join_constraint: JoinConstraint::On,
        schema,
        null_equality: NullEquality::NullEqualsNothing,
        null_aware: false,
    }))
}

impl OptimizerRule for ReorderJoins {
    fn name(&self) -> &str {
        "reorder_joins"
    }

    fn apply_order(&self) -> Option<ApplyOrder> {
        Some(ApplyOrder::TopDown)
    }

    fn rewrite(
        &self,
        plan: LogicalPlan,
        config: &dyn OptimizerConfig,
    ) -> Result<Transformed<LogicalPlan>> {
        if !config.options().optimizer.join_reordering {
            return Ok(Transformed::no(plan));
        }
        let LogicalPlan::Join(ref root_join) = plan else {
            return Ok(Transformed::no(plan));
        };
        if !is_reorderable_inner_join(root_join) {
            return Ok(Transformed::no(plan));
        }

        let Some(graph) = collect_inner_join_graph(&plan) else {
            return Ok(Transformed::no(plan));
        };
        let Some((dp, best_cost)) = solve_dp(&graph) else {
            return Ok(Transformed::no(plan));
        };

        if best_cost >= graph.orig_cost * MIN_IMPROVEMENT_RATIO {
            return Ok(Transformed::no(plan));
        }

        let full: u32 = (1u32 << graph.leaves.len()) - 1;
        let mut used_equi = HashSet::new();
        let mut used_res = HashSet::new();
        let rebuilt = build_plan_from_dp(full, &dp, &graph, &mut used_equi, &mut used_res)?;

        // Safety check: every equi-edge and residual predicate must be placed.
        if used_equi.len() != graph.equi_edges.len()
            || used_res.len() != graph.residual_preds.len()
        {
            return Ok(Transformed::no(plan));
        }

        // Restore the original join root's exact output column order.
        let orig_schema = plan.schema();
        let proj_exprs: Vec<Expr> = (0..orig_schema.fields().len())
            .map(|i| {
                let (qual, field) = orig_schema.qualified_field(i);
                Expr::Column(Column::new(qual.cloned(), field.name()))
            })
            .collect();
        let projected = LogicalPlan::Projection(Projection::try_new(
            proj_exprs,
            Arc::new(rebuilt),
        )?);
        Ok(Transformed::yes(projected))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptimizerContext;
    use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
    use datafusion_common::stats::Precision;
    use datafusion_common::{ColumnStatistics, Statistics};
    use datafusion_expr::{LogicalPlanBuilder, TableSource, TableType, col, lit};

    struct StatsTableSource {
        schema: SchemaRef,
        rows: usize,
    }

    impl TableSource for StatsTableSource {
        fn schema(&self) -> SchemaRef {
            Arc::clone(&self.schema)
        }

        fn table_type(&self) -> TableType {
            TableType::Base
        }

        fn statistics(&self) -> Option<Statistics> {
            Some(Statistics {
                num_rows: Precision::Exact(self.rows),
                total_byte_size: Precision::Absent,
                column_statistics: vec![
                    ColumnStatistics::new_unknown();
                    self.schema.fields().len()
                ],
            })
        }
    }

    fn scan_with_rows(name: &str, cols: &[&str], rows: usize) -> LogicalPlan {
        let fields: Vec<Field> = cols
            .iter()
            .map(|c| Field::new(*c, DataType::Int64, false))
            .collect();
        let source: Arc<dyn TableSource> = Arc::new(StatsTableSource {
            schema: Arc::new(Schema::new(fields)),
            rows,
        });
        LogicalPlanBuilder::scan(name, source, None)
            .unwrap()
            .build()
            .unwrap()
    }

    #[test]
    fn reorders_late_filtered_dimension_before_fact_join() -> Result<()> {
        // Syntactic order: ((supplier ⋈ lineitem) ⋈ orders) ⋈ (nation WHERE n_id = 1)
        let supplier = scan_with_rows("supplier", &["s_id", "s_nat"], 1_000_000);
        let lineitem = scan_with_rows("lineitem", &["l_ord", "l_sup"], 600_000_000);
        let orders = scan_with_rows("orders", &["o_id"], 150_000_000);
        let nation = LogicalPlanBuilder::from(scan_with_rows("nation", &["n_id"], 25))
            .filter(col("nation.n_id").eq(lit(1i64)))?
            .build()?;

        let plan = LogicalPlanBuilder::from(supplier)
            .join(
                lineitem,
                JoinType::Inner,
                (vec!["supplier.s_id"], vec!["lineitem.l_sup"]),
                None,
            )?
            .join(
                orders,
                JoinType::Inner,
                (vec!["lineitem.l_ord"], vec!["orders.o_id"]),
                None,
            )?
            .join(
                nation,
                JoinType::Inner,
                (vec!["supplier.s_nat"], vec!["nation.n_id"]),
                None,
            )?
            .build()?;

        let rule = ReorderJoins::new();
        let ctx = OptimizerContext::new();
        let result = rule.rewrite(plan, &ctx)?;
        assert!(result.transformed, "expected join tree to be reordered");
        let rendered = format!("{}", result.data.display_indent());
        // nation must be joined with supplier before lineitem/orders.
        assert!(
            rendered.contains("supplier.s_nat = nation.n_id")
                || rendered.contains("nation.n_id = supplier.s_nat"),
            "unexpected plan:\n{rendered}"
        );
        // Verify supplier ⋈ nation sits deeper than lineitem ⋈ orders.
        let sup_nat_pos = rendered.find("n_id").unwrap();
        let ord_pos = rendered.find("o_id").unwrap();
        assert!(
            sup_nat_pos > ord_pos,
            "supplier ⋈ nation should sit deeper than orders join:\n{rendered}"
        );
        Ok(())
    }

    #[test]
    fn pushes_selective_semi_join_down_to_owning_child() -> Result<()> {
        let customer = scan_with_rows("customer", &["c_id"], 15_000_000);
        let orders = scan_with_rows("orders", &["o_id", "o_cust"], 150_000_000);
        let small_keys = scan_with_rows("small_keys", &["k_ord"], 600);

        let plan = LogicalPlanBuilder::from(customer)
            .join(
                orders,
                JoinType::Inner,
                (vec!["customer.c_id"], vec!["orders.o_cust"]),
                None,
            )?
            .join(
                small_keys,
                JoinType::LeftSemi,
                (vec!["orders.o_id"], vec!["small_keys.k_ord"]),
                None,
            )?
            .build()?;

        let rule = PushDownSemiJoin::new();
        let ctx = OptimizerContext::new();
        let result = rule.rewrite(plan, &ctx)?;
        assert!(result.transformed, "expected selective semi-join pushdown");
        let rendered = format!("{}", result.data.display_indent());
        // Outer join should now be Inner Join (customer ⋈ (orders ⋉ small_keys)).
        assert!(
            rendered.starts_with("Inner Join:"),
            "expected Inner Join at root:\n{rendered}"
        );
        Ok(())
    }

    #[test]
    fn does_not_push_huge_semi_join_below_selective_inner_join() -> Result<()> {
        let filtered_sup =
            LogicalPlanBuilder::from(scan_with_rows("supplier", &["s_id"], 40_000))
                .filter(col("supplier.s_id").eq(lit(1i64)))?
                .build()?;
        let l1 = scan_with_rows("l1", &["l_ord", "l_sup"], 300_000_000);
        let l2 = scan_with_rows("l2", &["l2_ord"], 600_000_000);

        let plan = LogicalPlanBuilder::from(filtered_sup)
            .join(
                l1,
                JoinType::Inner,
                (vec!["supplier.s_id"], vec!["l1.l_sup"]),
                None,
            )?
            .join(
                l2,
                JoinType::LeftSemi,
                (vec!["l1.l_ord"], vec!["l2.l2_ord"]),
                None,
            )?
            .build()?;

        let rule = PushDownSemiJoin::new();
        let ctx = OptimizerContext::new();
        let result = rule.rewrite(plan, &ctx)?;
        assert!(
            !result.transformed,
            "should not push huge semi-join below selective inner join"
        );
        Ok(())
    }

    #[test]
    fn avoids_many_to_many_fk_fk_join_on_cyclic_graph() -> Result<()> {
        // Cyclic star join (like Q05): customer (15M) and supplier (1M) share
        // a 25-value nationkey FK via nation (25 rows). DP must NOT join
        // customer directly to supplier on nationkey (600B rows).
        let customer = scan_with_rows("customer", &["c_cust", "c_nat"], 15_000_000);
        let orders = LogicalPlanBuilder::from(scan_with_rows(
            "orders",
            &["o_ord", "o_cust"],
            150_000_000,
        ))
        .filter(col("orders.o_ord").gt(lit(1i64)))?
        .build()?;
        let lineitem = scan_with_rows("lineitem", &["l_ord", "l_sup"], 600_000_000);
        let supplier = scan_with_rows("supplier", &["s_sup", "s_nat"], 1_000_000);
        let nation = LogicalPlanBuilder::from(scan_with_rows("nation", &["n_nat"], 25))
            .filter(col("nation.n_nat").eq(lit(1i64)))?
            .build()?;

        let plan = LogicalPlanBuilder::from(customer)
            .join(
                orders,
                JoinType::Inner,
                (vec!["customer.c_cust"], vec!["orders.o_cust"]),
                None,
            )?
            .join(
                lineitem,
                JoinType::Inner,
                (vec!["orders.o_ord"], vec!["lineitem.l_ord"]),
                None,
            )?
            .join(
                supplier,
                JoinType::Inner,
                (
                    vec!["lineitem.l_sup", "customer.c_nat"],
                    vec!["supplier.s_sup", "supplier.s_nat"],
                ),
                None,
            )?
            .join(
                nation,
                JoinType::Inner,
                (vec!["supplier.s_nat"], vec!["nation.n_nat"]),
                None,
            )?
            .build()?;

        let rule = ReorderJoins::new();
        let ctx = OptimizerContext::new();
        let result = rule.rewrite(plan, &ctx)?;
        let rendered = format!("{}", result.data.display_indent());
        // Must NEVER join customer and supplier solely on c_nat = s_nat.
        for line in rendered.lines() {
            if line.contains("Inner Join:") {
                let is_bare_nat_join = (line.contains("customer.c_nat = supplier.s_nat")
                    || line.contains("supplier.s_nat = customer.c_nat"))
                    && !line.contains("l_sup")
                    && !line.contains("o_cust");
                assert!(
                    !is_bare_nat_join,
                    "DP chose catastrophic many-to-many customer ⋈ supplier join:\n{rendered}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn composite_key_domain_is_capped_by_relation_base_rows() -> Result<()> {
        // Joining partsupp (80M) with lineitem (600M) on composite PK
        // (partkey, suppkey) must NOT multiply domains (20M * 1M = 20T) to
        // underestimate the result as ~2400 rows; it must cap domain at 80M so
        // filtered part (2M/20M) joins before lineitem ⋈ partsupp.
        let part = LogicalPlanBuilder::from(scan_with_rows("part", &["p_part"], 20_000_000))
            .filter(col("part.p_part").lt(lit(10i64)))?
            .build()?;
        let supplier = scan_with_rows("supplier", &["s_supp"], 1_000_000);
        let partsupp =
            scan_with_rows("partsupp", &["ps_part", "ps_supp"], 80_000_000);
        let lineitem =
            scan_with_rows("lineitem", &["l_part", "l_supp"], 600_000_000);

        let plan = LogicalPlanBuilder::from(part)
            .join(
                partsupp,
                JoinType::Inner,
                (vec!["part.p_part"], vec!["partsupp.ps_part"]),
                None,
            )?
            .join(
                supplier,
                JoinType::Inner,
                (vec!["partsupp.ps_supp"], vec!["supplier.s_supp"]),
                None,
            )?
            .join(
                lineitem,
                JoinType::Inner,
                (
                    vec!["partsupp.ps_part", "partsupp.ps_supp"],
                    vec!["lineitem.l_part", "lineitem.l_supp"],
                ),
                None,
            )?
            .build()?;

        let graph = collect_inner_join_graph(&plan).unwrap();
        let (dp, _) = solve_dp(&graph).unwrap();
        // Mask for partsupp (idx 1) + lineitem (idx 3) = 0b1010 = 10.
        let ps_li = dp[0b1010].as_ref().unwrap();
        assert!(
            ps_li.card.est_rows >= 500_000_000.0,
            "expected partsupp ⋈ lineitem est >= 500M, got {}",
            ps_li.card.est_rows
        );
        Ok(())
    }
}
