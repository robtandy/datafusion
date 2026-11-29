<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #237: Dynamic TopN Threshold Pushdown into `NativeParquet` (ClickBench `q23`, `q24`, `q26`)

## Problem

Native `TopNSink` (`ORDER BY ... LIMIT K [OFFSET O]`) previously did not publish its running `(K + O)`-th sort-key threshold back into an underlying `NativeParquet` scan. As a result, ClickBench `q23`, `q24`, and `q26` scanned all 61 row groups across `hits_0.parquet`..`hits_19.parquet` and fetched Phase-2 payload columns for rows that could never enter the Top-10 (`2,673.6 MB` / `926.8 ms` on `q23`; `143.8 MB` / `130.0 ms` on `q24`; `143.8 MB` / `116.5 ms` on `q26`).

## Changes Implemented (`#237`)

- **Immutable plan-time prefix binding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`):**
  When `enable_dynamic_filter_pushdown` and `enable_topk_dynamic_filter_pushdown` are enabled and a `TopNSink` (`fetch > 0`) sits directly over a native `ParquetScan` (optionally through pass-through `Filter` / `Projection` operators), `bind_dag_dynamic_topn_filters` extracts the longest contiguous prefix of sort keys that map directly to non-nested, non-floating-point physical Parquet columns (stopping before any `Float16`/`Float32`/`Float64` key because Parquet min/max statistics exclude `NaN`) and attaches an immutable `TopNFilterBinding` (for both root pipelines and DAG stages) carrying zero per-run state.
- **Strictly per-run lexicographic monotonic threshold (`datafusion/core/src/morsel/sort.rs`, `datafusion/core/src/morsel.rs`):**
  Each execution of a bound `TopN` pipeline creates a fresh `Arc<SharedTopNThreshold>` owning a live `Arc<DynamicFilterPhysicalExpr>`:
  - For `K + O <= 4096`, tracks the global `(K + O)`-th mapped sort-key prefix across all workers in a bounded max-heap keyed by Arrow `RowConverter` sort-key bytes; above `4096`, tracks the tightest full worker-heap boundary in O(1) memory.
  - Publishes a lexicographic threshold across the mapped prefix (`k1 < T1 OR (k1 = T1 AND k2 < T2) ...`) with exact per-key `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` handling, using strict inequality on the final mapped key when the prefix covers the full `TopNSink` ordering and non-strict (`<=` / `>=`) when unmapped trailing sort keys exist so ties always reach trailing sort keys.
  - Workers sync the tightened leading bound into `FirstColFastPath` via an atomic generation check, and `Drop` marks the `DynamicFilterPhysicalExpr` complete on finish, error, or early cancellation.
- **Live row-group pruning, `RowFilter` ordering, and payload-gated seeding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/adaptive_filter.rs`, `datafusion/datasource-parquet/src/opener/mod.rs`, `datafusion/datasource-parquet/src/opener/buffered.rs`):**
  - Pushes the live `DynamicFilterPhysicalExpr` into `ParquetSource` alongside `try_pushdown_sort` (`sort_order_for_reorder`) and `reorder_files` so best-min files and row groups open first.
  - Wires `RowGroupPruner` into the `buffered == true` morsel readers (`FilteredBufferedReaders`, `FilteredRowGroupPlanner`, `PlainBufferedReaders`, and `SplitPlainBufferedReaders`) without changing stock `FileStream` (`buffered == false`), recording pruned row groups in `row_groups_pruned_dynamic_filter` and `topn_dynamic_filters_pushed`.
  - Recognizes `DynamicFilterPhysicalExpr` as infallible/low-cost in `adaptive_filter.rs` so `RowFilter` evaluates narrow sort-key bounds before wide string predicates.
  - Restricts `skip_bulk_probe` and 2-lane seed gating to `pushdown_filters = true` scans that actually project at least one non-predicate payload column (outside `exact_filter()` and mapped TopN key columns) and have intra-RG splitting disabled — avoiding unnecessary `RowFilter` forcing on `q24`/`q26` and `ready_wait` stalls on narrow or `pushdown_filters = false` scans while preserving wide-payload savings on `q23`.

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1`, 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 58abf34b7`, `after = issue #237`), warm page cache, `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `96–100%` idle before, `99%` idle after).

### ClickBench 20-File Subset (`hits_20`, 20M rows, 105 columns) — Core TopN Queries

| Query | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `rf_rgs` | `bulk_rgs` | `decode_cpu` (ms) | `process_cpu` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 926.8 | 908.7 | 2,673,595,281 | 61 | 61 | 0 | 5,031.7 | 9.3 |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **269.6** (−70.9%, 3.44×) | **251.0** | **325,113,552** (−87.8%) | **21** | **21** | **0** | **587.6** (−88.3%) | **1.2** |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 261.8 | 240.3 | 479,069,642 | — | — | — | — | — |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 130.0 | 113.9 | 143,838,727 | 61 | 15 | 46 | 671.8 | 30.5 |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **67.8** (−47.8%, 1.92×) | **51.3** | **58,409,832** (−59.4%) | **22** | **2** | **20** | **271.8** (−59.5%) | **12.3** |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 71.7 | 54.2 | 53,167,714 | — | — | — | — | — |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_before` | 116.5 | 99.7 | 143,838,727 | 61 | 2 | 59 | 553.3 | 48.6 |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_after` | **70.7** (−39.3%, 1.65×) | **54.6** | **56,481,721** (−60.7%) | **21** | **2** | **19** | **269.8** (−51.2%) | **15.0** |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `stock_pushdown` | 87.5 | 70.4 | 57,584,080 | — | — | — | — | — |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_before` | 83.5 | 67.3 | 66,601,870 | 61 | 0 | 61 | 326.4 | 64.9 |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_after` | **84.3** (+1.0%) | **68.1** | **66,601,870** | **61** | **0** | **61** | **344.9** | **61.3** |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `stock_pushdown` | 118.0 | 101.0 | 66,601,870 | — | — | — | — | — |

### Multi-Key Leading-Tie Queries & Untouched Non-TopN Control (`hits_20`)

| Query & Profile | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `ready_wait` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `morsel_before` | 377.1 | 360.9 | 378,975,777 | 61 | 23.2 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `morsel_after` | **273.9** (−27.4%, 1.38×) | **257.4** | **264,697,842** (−30.2%) | **41** | 46.1 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `stock_pushdown` | 287.4 | 270.1 | 264,281,831 | — | — |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `morsel_before` | 374.1 | 358.4 | 378,975,777 | 61 | 22.1 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `morsel_after` | **270.9** (−27.6%, 1.38×) | **254.8** | **264,697,842** (−30.2%) | **41** | 49.8 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `stock_pruning` | 226.1 | 208.8 | 266,929,379 | — | — |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `morsel_before` | 497.7 | 481.5 | 699,412,739 | 61 | 48.1 |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `morsel_after` | **205.1** (−58.8%, 2.43×) | **188.7** | **257,649,365** (−63.2%) | **28** | 200.2 |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `stock_pushdown` | 183.9 | 166.3 | 211,540,147 | — | — |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `morsel_before` | 111.5 | 95.9 | 47,699,265 | 61 | 5.7 |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `morsel_after` | **60.1** (−46.1%, 1.86×) | **44.2** | **23,983,699** (−49.7%) | **24** | 16.9 |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `stock_pushdown` | 39.4 | 23.0 | 16,770,102 | — | — |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, untouched non-TopN) (`pushdown`) | `morsel_before` | 21.3 | 5.6 | 9,838 | 61 | 2.3 |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, untouched non-TopN) (`pushdown`) | `morsel_after` | **21.6** (+1.4%) | **5.7** | **9,838** | **61** | 2.5 |

Deterministic primary-key tie-broken parity (`ORDER BY ..., "WatchID"`) verified byte-identical Arrow IPC output against `stock_pushdown` across `q23`, `q24`, `q26`, and all three leading-tie multi-key queries.
