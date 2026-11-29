<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #238: Early-Stop `LimitedDistinct`, Frozen-Group `LimitedAggregate` (`q17`), & Exact Parquet Metadata Folding (`q0` & `q6`)

## Problem

Three ClickBench easy wins surfaced in `#230` remained after `#236` and `#237`:

1. **Unordered limited `GROUP BY` / `SELECT DISTINCT` (`q17` — `523.4 ms` vs. ClickHouse `142.0 ms`, `3.69×`):**
   - Official ClickBench `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) FROM hits GROUP BY "UserID", "SearchPhrase" LIMIT 10`) and pure distinct queries (`SELECT "UserID", "SearchPhrase" FROM hits GROUP BY "UserID", "SearchPhrase" LIMIT 10` / `SELECT DISTINCT ... LIMIT 10`) have **no `ORDER BY`** and **no `HAVING`**.
   - Previously, `MorselExec` lowered `Limit(10)` as a separate downstream stage over a full blocking `stage_0` (`AggregateSink`), scanning all `61` row groups (`112.9 MB`), hashing all `20M` rows (`1,168.7 ms` CPU), and materializing all `5M+` distinct groups into a stage store before `LimitSink[10]` discarded `99.9998%` of them.
2. **Metadata-only exact Parquet statistics folding (`q0` & `q6`):**
   - `q0` (`SELECT COUNT(*) FROM hits`) and `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, through the `hits` view's monotonic `CAST(CAST(EventDate AS Int32) AS Date32)`) have no filters and exact Parquet footer metadata.
   - Previously, `morsel_mode = required` scanned all `61` row groups (`1.89 ms` exec on `q0`, `6.22 ms` exec / `9,838` bytes on `q6`), whereas stock DataFusion's `AggregateStatistics` answered them from metadata in `< 0.1 ms` with `0` row groups scanned.

## Changes Implemented (`#238`)

- **Cooperative Parquet scan early cancellation (`datafusion/core/src/morsel/parquet/ready.rs`, `datafusion/core/src/morsel/parquet.rs`):**
  Added `ReadyReaders::cancel()` backed by an atomic flag and `tokio::sync::watch` cancellation channel so early-stopping sinks unblock waiting `Publisher` lanes, abort in-flight `FileWork` / Phase-2 I/O futures immediately, and drop buffered row groups without stalling or leaking tasks/memory.
- **Early-stop `LimitedDistinctSink` (`datafusion/core/src/morsel/aggregate.rs`, `datafusion/core/src/morsel.rs`, `datafusion/core/src/morsel/planner.rs`):**
  Folds unordered `Limit(skip=O, fetch=Some(K))` (peeling `Projection` / `SubqueryAlias`, stopping at `Filter`/`HAVING`, `Sort`, and CSE boundaries) over `LogicalPlan::Distinct` or zero-aggregate `LogicalPlan::Aggregate` into `Sink::LimitedDistinct`.
  - Uses DataFusion's `GroupValues` for exact deduplication (including NULLs and floats), micro-chunked batch interning, cross-worker deduplication via `SharedLimitedDistinct`, and a 1-RG Parquet seed gate (releasing all lanes immediately if RG 0 does not saturate `K + O`).
  - As soon as `K + O` distinct groups are collected, workers trigger `ReadyReaders::cancel()` and exit cleanly (`LIMIT 0` short-circuits with `0` RGs claimed).
- **Frozen-group `LimitedAggregateSink` + dynamic `IN` pushdown (`datafusion/core/src/morsel/aggregate.rs`, `datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`):**
  Folds unordered `Limit(skip=O, fetch=Some(K))` over grouped `Aggregate` with aggregate expressions (such as official ClickBench `q17` with `COUNT(*)`) when `K + O <= 4096` and keys are non-float `RowConverter`-compatible:
  - **Phase 1 (`Collecting`):** Workers accumulate all keys normally into local `GroupedState` until `K + O` distinct keys are observed (either locally or across workers).
  - **Phase 2 (`Frozen`):** The first `K + O` distinct keys are frozen into `FrozenKeySet` (with an L1-cache `FastFirstKeyFilter` for integer leading keys), Phase-1 states for matching keys are merged into `K + O`-slot sparse-initialized `FastGroupsAccumulator`s, and Phase-1 hash tables are dropped immediately. For all remaining rows, workers probe only the `K + O` frozen keys.
  - When sitting over `NativeParquet` (`K + O <= 64`), `bind_dag_dynamic_frozen_group_filters` attaches a per-run `DynamicFilterPhysicalExpr` (initialized to `true` and updated once upon freeze to `col IN (v_1, ..., v_k) [OR col IS NULL]`), enabling row-group pruning and Phase-1 `RowFilter` skipping of variable-length payload columns (e.g. `SearchPhrase` in `q17`).
- **Exact Parquet metadata statistics folding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`, `datafusion/core/src/morsel.rs`):**
  For unfiltered ungrouped aggregates over native `ParquetScan` (optionally through pass-through `Projection` operators whose statistics propagate via `ProjectionExprs::project_statistics_with_input_schema`, covering ClickBench `q6`'s `EventDate` cast), computes exact statistics via `ParquetScan::exact_statistics()` and evaluates each aggregate via `AggregateUDF::value_from_stats` (guarding non-empty floating-point `MIN`/`MAX` against Parquet's NaN-excluding stats). When every aggregate resolves exactly, emits a native `MorselExec` backed by `Source::MetadataValues` (`0` row groups claimed, `0` bytes scanned, strictly native in `morsel_mode = required`).

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1` (`aarch64`, kernel `7.0.0-1014-aws`), 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 05998f272`, `after = issue #238`), warm page cache (`mincore`: `661,990 / 661,990` pages resident), `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `98–99%` idle before and after).
- **Dataset:** ClickBench 20-file subset (`hits_20`: `20,000,000` rows, `61` row groups, `105` columns, `2,711,471,866` bytes).

### Paired Before/After Comparison (`morsel_pushdown` vs. `stock_pushdown`)

| Query                                                            | Arm              |              Median Total (ms) |       Median Exec (ms) |         `bytes_scanned` | `rgs_claimed` | `process_cpu` (ms) |   `decode_cpu` (ms) |
| ---------------------------------------------------------------- | ---------------- | -----------------------------: | ---------------------: | ----------------------: | ------------: | -----------------: | ------------------: |
| `q0` (`SELECT COUNT(*) FROM hits`)                               | `morsel_before`  |                          18.51 |                   1.89 |                       0 |            61 |               0.16 |                1.59 |
| `q0` (`SELECT COUNT(*) FROM hits`)                               | `morsel_after`   |             **16.10** (−13.0%) |        **0.23** (8.2×) |                   **0** |         **0** |           **0.00** |            **0.00** |
| `q0` (`SELECT COUNT(*) FROM hits`)                               | `stock_pushdown` |                          15.91 |                   0.05 |                       0 |             — |                  — |                   — |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`)     | `morsel_before`  |                          22.22 |                   6.22 |                   9,838 |            61 |              11.94 |               10.59 |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`)     | `morsel_after`   |             **16.06** (−27.7%) |       **0.23** (27.0×) |                   **0** |         **0** |           **0.00** |            **0.00** |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`)     | `stock_pushdown` |                          16.16 |                   0.06 |                       0 |             — |                  — |                   — |
| `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) ... LIMIT 10`) | `morsel_before`  |                         523.41 |                 507.06 |             112,942,503 |            61 |           1,168.66 |              445.90 |
| `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) ... LIMIT 10`) | `morsel_after`   |  **56.44** (−89.2%, **9.27×**) | **40.05** (**12.66×**) | **44,280,312** (−60.8%) |        **49** |  **5.34** (−99.5%) | **229.17** (−48.6%) |
| `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) ... LIMIT 10`) | `stock_pushdown` |                         463.64 |                 447.03 |             112,942,503 |             — |                  — |                   — |
| `q17_distinct` (`SELECT "UserID", "SearchPhrase" ... LIMIT 10`)  | `morsel_before`  |                         494.57 |                 477.28 |             112,942,503 |            61 |           1,117.06 |              436.53 |
| `q17_distinct` (`SELECT "UserID", "SearchPhrase" ... LIMIT 10`)  | `morsel_after`   | **20.35** (−95.9%, **24.30×**) |  **4.61** (**103.5×**) |  **1,084,706** (−99.0%) |         **1** | **0.16** (−99.99%) |   **2.72** (−99.4%) |
| `q17_distinct` (`SELECT "UserID", "SearchPhrase" ... LIMIT 10`)  | `stock_pushdown` |                          23.04 |                   5.99 |               4,824,407 |             — |                  — |                   — |
| `q16` (untouched control: `ORDER BY COUNT(*) DESC LIMIT 10`)     | `morsel_before`  |                         402.48 |                 386.02 |             112,942,503 |            61 |           1,169.01 |              447.04 |
| `q16` (untouched control: `ORDER BY COUNT(*) DESC LIMIT 10`)     | `morsel_after`   |             **396.21** (−1.6%) |             **379.39** |             112,942,503 |            61 |           1,181.46 |              444.71 |
| `q16` (untouched control: `ORDER BY COUNT(*) DESC LIMIT 10`)     | `stock_pushdown` |                         451.21 |                 434.50 |             112,942,503 |             — |                  — |                   — |

### 4-Way Warm-Cache Comparison (`harness.py bench --queries q0 q6 q17`, Exact 4-Way Parity Verified)

Engines: `morsel_pushdown` (after `#238`), `stock_default` / `stock_pushdown` (DataFusion), DuckDB `2.0.1`, ClickHouse `26.11.5.8`.

| Query             | Rows | `morsel_pushdown` ms | `stock_default` ms | `stock_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock-PD | Morsel / DuckDB | Morsel / ClickHouse |
| ----------------- | ---: | -------------------: | -----------------: | ------------------: | ------------------: | ----------------------: | ----------------: | --------------: | ------------------: |
| `q0`              |    1 |             **16.5** |               15.9 |                16.2 |                20.3 |                    42.0 |             1.02× |           0.81× |               0.39× |
| `q6`              |    1 |             **16.1** |               16.2 |                16.3 |                39.8 |                    40.0 |             0.99× |           0.40× |               0.40× |
| `q17`             |   10 |             **56.4** |              442.3 |               447.4 |               338.2 |                   142.0 |         **0.13×** |       **0.17×** |           **0.40×** |
| **GeoMean (3/3)** |    — |             **24.6** |               48.5 |                49.1 |                64.9 |                    62.0 |         **0.50×** |       **0.38×** |           **0.40×** |

All 3 queries passed `harness.py`'s full 4-way Arrow parity verification (including verifying every `(UserID, SearchPhrase, COUNT(*))` group returned by `q17` against DuckDB's full `GROUP BY` oracle) with `3/3` native `MorselExec` admission (`0` rejections). Note: the existing smoke check `test_harness.py:794` asserts `parquet_morsels_claimed > 0` on `admitted[0]` (`q0`), which now folds to `MetadataValues` (`parquet_morsels_claimed == 0`); all 43 ClickBench smoke queries passed 4-way Arrow parity.
