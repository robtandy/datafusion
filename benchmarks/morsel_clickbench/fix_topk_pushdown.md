<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #237: Dynamic TopN Threshold Pushdown into `NativeParquet` (ClickBench `q23`, `q24`, `q26`)

## Problem

Native `TopNSink` (`ORDER BY ... LIMIT K [OFFSET O]`) previously did not publish its running `(K + O)`-th sort-key threshold back into an underlying `NativeParquet` scan. As a result, ClickBench `q23`, `q24`, and `q26` scanned all 61 row groups across `hits_0.parquet`..`hits_19.parquet` and fetched Phase-2 payload columns for rows that could never enter the Top-10 (`2,673.6 MB` / `945.2 ms` on `q23`; `143.8 MB` / `113.1 ms` on `q24`; `143.8 MB` / `115.0 ms` on `q26`).

## Changes Implemented (`#237`)

- **Immutable plan-time prefix binding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`):**
  When `enable_dynamic_filter_pushdown` and `enable_topk_dynamic_filter_pushdown` are enabled and a `TopNSink` (`fetch > 0`) sits directly over a native `ParquetScan` (optionally through pass-through `Filter` / `Projection` operators), `bind_dag_dynamic_topn_filters` extracts the longest contiguous prefix of sort keys that map directly to non-nested, non-floating-point physical Parquet columns (stopping before any `Float16`/`Float32`/`Float64` key because Parquet min/max statistics exclude `NaN`) and attaches an immutable `TopNFilterBinding` (for both root pipelines and DAG stages) carrying zero per-run state.
- **Strictly per-run lexicographic monotonic threshold (`datafusion/core/src/morsel/sort.rs`, `datafusion/core/src/morsel.rs`):**
  Each execution of a bound `TopN` pipeline creates a fresh `Arc<SharedTopNThreshold>` owning a live `Arc<DynamicFilterPhysicalExpr>`:
  - For `K + O <= 4096`, tracks the global `(K + O)`-th mapped sort-key prefix across all workers in a bounded max-heap keyed by Arrow `RowConverter` sort-key bytes; above `4096`, tracks the tightest full worker-heap boundary in O(1) memory.
  - Publishes a lexicographic threshold across the mapped prefix (`k1 < T1 OR (k1 = T1 AND k2 < T2) ...`) with exact per-key `ASC`/`DESC` and `NULLS FIRST`/`NULLS LAST` handling, using strict inequality on the final mapped key when the prefix covers the full `TopNSink` ordering and non-strict (`<=` / `>=`) when unmapped trailing sort keys exist so ties always reach trailing sort keys.
  - Workers sync the tightened leading bound into `FirstColFastPath` via an atomic generation check, and `Drop` marks the `DynamicFilterPhysicalExpr` complete on finish, error, or early cancellation.
- **Live row-group pruning, `RowFilter` retention & ordering, and conditional seeding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/adaptive_filter.rs`, `datafusion/datasource-parquet/src/row_filter.rs`, `datafusion/datasource-parquet/src/opener/mod.rs`, `datafusion/datasource-parquet/src/opener/buffered.rs`):**
  - Pushes the live `DynamicFilterPhysicalExpr` into `ParquetSource` alongside `try_pushdown_sort` (`sort_order_for_reorder`) and `reorder_files` so best-min files and row groups open first.
  - Wires `RowGroupPruner` into the `buffered == true` morsel readers (`FilteredBufferedReaders`, `FilteredRowGroupPlanner`, `PlainBufferedReaders`, and `SplitPlainBufferedReaders`) without changing stock `FileStream` (`buffered == false`), recording pruned row groups in `row_groups_pruned_dynamic_filter` and `topn_dynamic_filters_pushed`.
  - Prevents `conjunct_is_always_true` in `row_filter.rs` from eliding conjuncts that contain a not-yet-complete dynamic filter (`DynamicFilterTracking::Watching(_)`) at file-open time, ensuring single-file scans and early seed files retain the live TopN predicate in their `RowFilter`.
  - Recognizes `DynamicFilterPhysicalExpr` as infallible/low-cost in `adaptive_filter.rs` so `RowFilter` evaluates narrow sort-key bounds before wide string predicates.
  - Preserves base `ready_capacity` and `num_lanes`, restricts `skip_bulk_probe` to scans projecting at least one non-predicate payload column, and enables 2-lane seed gating (releasing as soon as the first threshold is published) only when `pushdown_filters && topn_has_non_pred_payload && !split_enabled && num_lanes > seed_lanes && files.len() > num_lanes`.

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1`, 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 58abf34b7`, `after = issue #237`), warm page cache, `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `95–100%` idle before and after).

### ClickBench 20-File Subset (`hits_20`, 20M rows, 105 columns) — Core TopN Queries

| Query | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `decode_cpu` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 945.2 | 926.9 | 2,673,595,281 | 61 | 5,000.2 |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **217.0** (−77.0%, 4.36×) | **197.7** | **215,585,945** (−91.9%) | **21** | **419.3** (−91.6%) |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 267.4 | 245.5 | 479,069,642 | — | — |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 113.1 | 96.5 | 143,838,727 | 61 | 572.3 |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **63.3** (−44.0%, 1.79×) | **47.0** | **57,130,542** (−60.3%) | **21** | **256.3** (−55.2%) |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 73.4 | 56.0 | 53,167,714 | — | — |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_before` | 115.0 | 98.6 | 143,838,727 | 61 | 556.9 |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_after` | **73.9** (−35.7%, 1.56×) | **56.6** | **56,481,721** (−60.7%) | **21** | **295.0** (−47.0%) |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `stock_pushdown` | 92.8 | 74.7 | 57,584,080 | — | — |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_before` | 84.4 | 67.5 | 66,601,870 | 61 | 340.6 |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_after` | **86.2** (+2.1%) | **69.7** | **66,601,870** | **61** | **335.3** |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `stock_pushdown` | 124.2 | 107.6 | 66,601,870 | — | — |

### Few-File Wide-Payload Non-Regression Check (1, 4, and 8 ClickBench Files, `pushdown`)

| Subset & Query | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `decode_cpu` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 file (`hits_17.parquet`, 3 RGs): `q23` | `morsel_before` | 187.5 | 178.5 | 116,799,522 | 3 | 260.1 |
| 1 file (`hits_17.parquet`, 3 RGs): `q23` | `morsel_after` | **193.4** | **184.3** | 116,799,522 | 3 | 267.2 |
| 1 file (`hits_17.parquet`, 3 RGs): `q23` | `stock_pushdown` | 194.2 | 181.4 | 116,799,522 | — | — |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_before` | 318.8 | 310.3 | 116,799,522 | 3 | 493.6 |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_after` | **322.0** | **313.4** | 116,799,522 | 3 | 499.7 |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `stock_pushdown` | 331.3 | 319.8 | 116,799,522 | — | — |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits WHERE "Title"<>'' ORDER BY "UserID" LIMIT 10` | `morsel_before` | 438.0 | 428.6 | 116,799,522 | 3 | 635.8 |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits WHERE "Title"<>'' ORDER BY "UserID" LIMIT 10` | `morsel_after` | **432.4** (−1.3%) | **423.1** | 116,799,522 | 3 | 632.9 |
| 1 file (`hits_17.parquet`, 3 RGs): `SELECT * FROM hits WHERE "Title"<>'' ORDER BY "UserID" LIMIT 10` | `stock_pushdown` | 456.3 | 442.9 | 116,799,522 | — | — |
| 4 files (`hits_0..3.parquet`, 13 RGs): `q23` | `morsel_before` | 444.7 | 433.9 | 719,170,369 | 13 | 1,712.5 |
| 4 files (`hits_0..3.parquet`, 13 RGs): `q23` | `morsel_after` | **409.0** (−8.0%) | **398.0** | **656,262,667** (−8.7%) | **12** | 1,753.0 |
| 4 files (`hits_0..3.parquet`, 13 RGs): `q23` | `stock_pushdown` | 424.7 | 410.4 | 648,139,281 | — | — |
| 4 files (`hits_0..3.parquet`, 13 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_before` | 554.6 | 544.2 | 720,215,776 | 13 | 2,710.0 |
| 4 files (`hits_0..3.parquet`, 13 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_after` | **496.2** (−10.5%) | **485.9** | **705,177,567** (−2.1%) | **12** | 2,559.6 |
| 4 files (`hits_0..3.parquet`, 13 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `stock_pushdown` | 476.8 | 463.5 | 710,885,209 | — | — |
| 8 files (`hits_0..7.parquet`, 23 RGs): `q23` | `morsel_before` | 610.2 | 597.5 | 1,228,976,503 | 23 | 2,752.1 |
| 8 files (`hits_0..7.parquet`, 23 RGs): `q23` | `morsel_after` | **456.3** (−25.2%) | **443.6** | **948,479,103** (−22.8%) | **21** | **2,111.7** |
| 8 files (`hits_0..7.parquet`, 23 RGs): `q23` | `stock_pushdown` | 519.9 | 503.7 | 1,023,066,423 | — | — |
| 8 files (`hits_0..7.parquet`, 23 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_before` | 892.5 | 880.4 | 1,230,021,910 | 23 | 5,320.0 |
| 8 files (`hits_0..7.parquet`, 23 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `morsel_after` | **618.0** (−30.8%) | **605.9** | **1,007,019,992** (−18.1%) | **20** | **3,155.9** |
| 8 files (`hits_0..7.parquet`, 23 RGs): `SELECT * FROM hits ORDER BY "WatchID" LIMIT 10` | `stock_pushdown` | 573.5 | 558.6 | 1,205,243,245 | — | — |

### Multi-Key Leading-Tie Queries & Untouched Non-TopN Control (`hits_20`)

| Query & Profile | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `ready_wait` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `morsel_before` | 376.9 | 359.9 | 378,975,777 | 61 | 24.9 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `morsel_after` | **276.3** (−26.7%, 1.36×) | **259.9** | **265,505,938** (−29.9%) | **42** | 158.1 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pushdown`) | `stock_pushdown` | 278.3 | 260.8 | 264,281,831 | — | — |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `morsel_before` | 371.2 | 354.8 | 378,975,777 | 61 | 22.4 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `morsel_after` | **268.7** (−27.6%, 1.38×) | **252.3** | **264,281,831** (−30.3%) | **40** | 43.8 |
| `SELECT "DontCountHits","URL" ... WHERE "URL"<>'' ORDER BY "DontCountHits","URL" LIMIT 10` (`pruning`, `pushdown_filters=false`) | `stock_pruning` | 229.3 | 211.8 | 266,929,379 | — | — |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `morsel_before` | 518.6 | 501.6 | 699,412,739 | 61 | 58.2 |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `morsel_after` | **217.1** (−58.1%, 2.39×) | **201.0** | **264,006,698** (−62.3%) | **28** | 119.9 |
| `SELECT "IsRefresh","Title","EventTime" ... WHERE "Title"<>'' ORDER BY "IsRefresh","EventTime" DESC LIMIT 10` (`pushdown`) | `stock_pushdown` | 185.6 | 168.3 | 200,250,827 | — | — |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `morsel_before` | 110.2 | 94.7 | 47,699,265 | 61 | 5.7 |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `morsel_after` | **43.6** (−60.4%, 2.53×) | **27.8** | **23,468,824** (−50.8%) | **23** | 54.4 |
| `SELECT "IsRefresh","UserID" FROM hits ORDER BY "IsRefresh","UserID" LIMIT 10` (`pushdown`) | `stock_pushdown` | 39.6 | 23.1 | 16,770,102 | — | — |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, untouched non-TopN) (`pushdown`) | `morsel_before` | 21.7 | 6.0 | 9,838 | 61 | 3.0 |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, untouched non-TopN) (`pushdown`) | `morsel_after` | **21.9** (+0.9%) | **6.0** | **9,838** | **61** | 3.5 |

Deterministic primary-key tie-broken parity (`ORDER BY ..., "WatchID"`) verified byte-identical Arrow IPC output against `stock_pushdown` across `q23`, `q24`, `q26`, and all three leading-tie multi-key queries.
