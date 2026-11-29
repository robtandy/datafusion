<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #237: Dynamic TopN Threshold Pushdown into `NativeParquet` (ClickBench `q23`, `q24`, `q26`)

## Problem

Native `TopNSink` (`ORDER BY ... LIMIT K [OFFSET O]`) previously did not publish its running `(K + O)`-th sort-key threshold back into an underlying `NativeParquet` scan. As a result, ClickBench `q23`, `q24`, and `q26` scanned all 61 row groups across `hits_0.parquet`..`hits_19.parquet` and fetched Phase-2 payload columns for rows that could never enter the Top-10 (`2,673.6 MB` / `914.0 ms` on `q23`; `143.8 MB` / `115.7 ms` on `q24`; `143.8 MB` / `117.0 ms` on `q26`).

## Changes Implemented (`#237`)

- **Immutable plan-time binding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`):**
  When `enable_dynamic_filter_pushdown` and `enable_topk_dynamic_filter_pushdown` are enabled and a `TopNSink` (`fetch > 0`) sits directly over a native `ParquetScan` (optionally through pass-through `Filter` / `Projection` operators) with a non-nested, non-floating-point leading sort key resolving to a physical Parquet column (skipping `Float16`/`Float32`/`Float64` leading keys because Parquet min/max statistics exclude `NaN`), `bind_dag_dynamic_topn_filters` attaches an immutable `TopNFilterBinding` (for both root pipelines and DAG stages) carrying zero per-run state.
- **Strictly per-run shared monotonic threshold (`datafusion/core/src/morsel/sort.rs`, `datafusion/core/src/morsel.rs`):**
  Each execution of a bound `TopN` pipeline creates a fresh `Arc<SharedTopNThreshold>` owning a live `Arc<DynamicFilterPhysicalExpr>`:
  - For `K + O <= 4096`, tracks the global `(K + O)`-th leading sort key across all workers in a bounded max-heap keyed by Arrow `RowConverter` sort-key bytes; above `4096`, tracks the tightest full worker-heap boundary in O(1) memory.
  - Preserves exact SQL tie & NULL semantics: strict `<` / `>` for single-key sorts, non-strict `<=` / `>=` for multi-key sorts so leading-key ties always reach secondary sort comparison, and exact `NULLS FIRST` / `NULLS LAST` handling (`col IS NULL OR cmp`, `col IS NULL`, `col IS NOT NULL`, `lit(false)`, and `NaN` guard).
  - Workers sync the tightened global threshold into `FirstColFastPath` via an atomic generation check, and `Drop` marks the `DynamicFilterPhysicalExpr` complete on finish, error, or early cancellation.
- **Live row-group pruning, file/RG reordering, and `RowFilter` integration (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/adaptive_filter.rs`, `datafusion/datasource-parquet/src/opener/mod.rs`, `datafusion/datasource-parquet/src/opener/buffered.rs`):**
  - Pushes the live `DynamicFilterPhysicalExpr` into `ParquetSource` alongside `sort_order_for_reorder` (`try_pushdown_sort`) and `reorder_files` so lowest/highest-min files and row groups open first.
  - Wires `RowGroupPruner` into the `buffered == true` morsel readers (`FilteredBufferedReaders`, `FilteredRowGroupPlanner`, `PlainBufferedReaders`, and `SplitPlainBufferedReaders`) without modifying stock `FileStream` (`buffered == false`), recording pruned row groups in `row_groups_pruned_dynamic_filter` and `topn_dynamic_filters_pushed`.
  - Recognizes `DynamicFilterPhysicalExpr` as infallible/low-cost in `adaptive_filter.rs` so `RowFilter` evaluates narrow `EventTime` bounds before wide `URL` / `SearchPhrase` predicates, skips `BulkDecode` probing on multi-column TopN scans, and (when intra-RG splitting is disabled) seeds up to 2 best-min lanes before launching the remaining file lanes so wave-1 wide payload reads do not flood before the initial threshold is set.

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1`, 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 899971323`, `after = issue #237`), warm page cache, `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `99–100%` idle before and after).

### ClickBench 20-File Subset (`hits_20`, 20M rows, 105 columns)

| Query | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rgs_claimed` | `rf_rgs` | `bulk_rgs` | `decode_cpu` (ms) | `process_cpu` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 914.0 | 896.0 | 2,673,595,281 | 61 | 61 | 0 | 4,941.1 | 8.5 |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **270.2** (−70.4%, 3.38×) | **251.8** | **325,113,552** (−87.8%) | **21** | **21** | **0** | **595.2** (−88.0%) | **1.2** |
| `q23` (`SELECT * ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 260.6 | 239.2 | 479,069,642 | — | — | — | — | — |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_before` | 115.7 | 99.2 | 143,838,727 | 61 | 2 | 59 | 562.7 | 42.8 |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `morsel_after` | **78.9** (−31.8%, 1.47×) | **63.1** | **52,452,691** (−63.5%) | **19** | **19** | **0** | **302.5** (−46.2%) | **1.3** |
| `q24` (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`) | `stock_pushdown` | 70.8 | 53.3 | 53,167,714 | — | — | — | — | — |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_before` | 117.0 | 100.7 | 143,838,727 | 61 | 2 | 59 | 559.1 | 45.6 |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `morsel_after` | **78.5** (−32.9%, 1.49×) | **61.9** | **53,167,714** (−63.0%) | **19** | **19** | **0** | **297.4** (−46.8%) | **1.9** |
| `q26` (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `stock_pushdown` | 87.9 | 70.0 | 57,584,080 | — | — | — | — | — |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_before` | 83.8 | 67.0 | 66,601,870 | 61 | 0 | 61 | 336.6 | 66.6 |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `morsel_after` | **84.0** (+0.2%) | **68.2** | **66,601,870** | **61** | **0** | **61** | **326.7** | **58.4** |
| `q25` (`SELECT SearchPhrase ... ORDER BY SearchPhrase LIMIT 10`) | `stock_pushdown` | 118.3 | 101.6 | 66,601,870 | — | — | — | — | — |

Non-TopN untouched query check (`q6`, `SELECT MIN("EventDate"), MAX("EventDate") FROM hits`): `morsel_before` `22.4 ms` (`9,838` bytes) vs. `morsel_after` `23.2 ms` (`9,838` bytes).

Deterministic primary-key tie-broken parity (`ORDER BY EventTime, WatchID` for `q23`/`q24`, `ORDER BY EventTime, SearchPhrase, WatchID` for `q26`) verified byte-identical Arrow IPC output against `stock_pushdown`.
