<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #236: Wide-Projection `RowFilter` Bypass & Offset-Index Loading (ClickBench `q23`)

## Root-Cause Diagnosis on ClickBench `q23`

`q23` (`SELECT * FROM hits WHERE "URL" LIKE '%google%' ORDER BY "EventTime" LIMIT 10`) over the 20-file official ClickBench subset (`hits_0.parquet`..`hits_19.parquet`: `20,000,000` rows, `61` row groups, `105` columns, `2,711,471,866` bytes) exhibited two distinct causes behind the `2,673,595,281` vs. `479,069,642` bytes gap and wall-time regression relative to `stock_pushdown`:

1. **Adaptive `BulkDecode` probing & wave-1 overflow on wide projections (`18–24` `BulkDecode` RGs):**
   Because `q23` has no dynamic join filter and `URL LIKE '%google%'` is not an interval-analyzable predicate, `AdaptiveRowFilterContext` entered `InitialProbe` and defaulted concurrent wave-1 row groups to `BulkDecode` while the initial probes were in flight. That eagerly decoded all **105 columns** across `13–24` row groups (~4–8M rows) before filtering, wasting `~2.6–3.3 s` of decode + filter CPU and adding `~265–390 ms` of wall-time latency with high variance.
2. **Exact decomposition of the remaining `2,673,595,281` vs. `479,069,642` `bytes_scanned` gap:**
   - All `6,405` column chunks across `hits_0.parquet`..`hits_19.parquet` have **zero Parquet page/offset indexes** (`has_offset_index = false`, `has_column_index = false`, `bloom_filter_offset = None`).
   - `58 / 61` row groups contain at least one row matching `"URL" LIKE '%google%'` (`1,278` total matches out of `20,000,000` rows, `0.0064%`). Without an offset index, any Parquet reader must fetch all `104` non-predicate column chunks for every row group with `>= 1` surviving row (`2,673,595,281` bytes — skipping only the `3` zero-match row groups).
   - **Verification on `stock_pushdown` without TopK (`SELECT * FROM hits WHERE "URL" LIKE '%google%'`):** `stock_pushdown` scans the **exact same `2,673,595,281` bytes** (`876.3 ms`).
   - On `q23` (`ORDER BY "EventTime" LIMIT 10`), `stock_pushdown` reduces `bytes_scanned` to `479,069,642` (`249.3 ms`) exclusively via `SortExec(TopK)` pushing `DynamicFilter [ EventTime < 1372720120 ]` + `sort_order_for_reorder = [EventTime ASC]` into `ParquetSource` (pruning `40 / 61` row groups by min/max stats and reducing `19 / 21` remaining row groups to 0 matching rows before Phase-2 payload fetches). Wiring `TopNSink` dynamic threshold pushdown into `NativeParquet` is tracked in follow-up issue `#237` (`depends-236`).
   - Separately, for Parquet files that **do** carry Offset Indexes, `should_load_page_index` previously skipped loading Offset Indexes whenever `page_pruning_predicate` was `None` (such as `LIKE`, modulo, or UDF predicates), causing Phase-2 `RowFilter` fetches to read full column chunks instead of only pages overlapping the post-`RowFilter` `RowSelection`.

## Changes Implemented (`#236`)

- **Wide non-predicate payload `BulkDecode` bypass (`datafusion/core/src/morsel/parquet.rs`, `datafusion/datasource-parquet/src/opener/buffered.rs`):**
  Bypass `BulkDecode` probing and go straight to `RowFilter` on RG 0 in `Adaptive` mode when a `pushdown_filters = true` scan has either:
  - `>= 8` non-predicate projected columns/leaves comprising at least `2/3` of projected columns (`non_pred >= 2 * pred`), or
  - `>= 4` non-predicate projected leaves accounting for `>= 90%` (`>= 9×` predicate) of projected compressed or uncompressed bytes in the Parquet row-group footer.
  Explicit `ForceBulk` / `AlternateForTest` overrides and deterministic test-cost configs remain unaffected.
- **Offset-index loading for buffered `RowFilter` scans (`datafusion/datasource-parquet/src/opener/mod.rs`):**
  When `buffered == true`, `enable_page_index == true`, `pushdown_filters == true`, and a non-fully-matched row group has an Offset Index on a skippable leaf column, load the Offset Index (skipping the Column Index when `page_pruning_predicate` is `None`) so `ParquetPushDecoder` skips unmatched data pages in Phase 2 even for non-min/max predicates like `LIKE`. Stock `FileStream` (`buffered == false`) is untouched.

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1`, 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 7be141d94`, `after = issue #236`), warm page cache, `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `97–100%` idle).

### ClickBench 20-File Subset (`hits_20`, 20M rows, 105 columns)

| Query | Arm | Median Total (ms) | Median Exec (ms) | `bytes_scanned` | `rf_rgs` | `bulk_rgs` | `decode_cpu` (ms) | `process_cpu` (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q23` (`ORDER BY EventTime LIMIT 10`) | `morsel_before` | 1,161.9 | 1,144.3 | 2,673,595,281 | 43 | 18 | 7,548.4 | 289.6 |
| `q23` (`ORDER BY EventTime LIMIT 10`) | `morsel_after` | **897.2** (−22.8%) | **880.1** | 2,673,595,281 | **61** | **0** | **4,945.6** (−34.5%) | **9.6** (−96.7%) |
| `q23` (`ORDER BY EventTime LIMIT 10`) | `stock_pushdown` (TopK dynamic filter) | 249.3 | 228.5 | 479,069,642 | — | — | — | — |
| `q23_no_topk` (`SELECT * WHERE URL LIKE '%google%'`) | `morsel_before` | 1,284.0 | 1,265.9 | 2,673,595,281 | 37 | 24 | 8,235.2 | 398.7 |
| `q23_no_topk` (`SELECT * WHERE URL LIKE '%google%'`) | `morsel_after` | **892.9** (−30.5%) | **876.2** | 2,673,595,281 | **61** | **0** | **4,915.1** (−40.3%) | **18.3** (−95.4%) |
| `q23_no_topk` (`SELECT * WHERE URL LIKE '%google%'`) | `stock_pushdown` | 876.3 | 857.4 | 2,673,595,281 | — | — | — | — |

Exact 105-column Arrow parity verified against `stock_pushdown` for both `q23` (`10` rows) and `q23_no_topk` (`1,278` rows).

### TPC-H SF=5 Non-Regression Check (`q6`, `q12`, `q15`)

| Query | `morsel_before` (ms) | `morsel_after` (ms) | `stock_pushdown` (ms) | `bytes_scanned` (before / after) | `rf_rgs` / `bulk_rgs` (after) |
| --- | ---: | ---: | ---: | --- | --- |
| `q6` | 334.9 | **328.8** | 503.7 | `238,671,437` / `238,671,437` | `4` / `236` |
| `q12` | 187.9 | **185.0** | 283.9 | `221,292,133` / `221,292,133` | `67` / `237` |
| `q15` | 355.0 | **342.8** | 882.8 | `303,522,165` / `303,522,165` | `4` / `236` |
