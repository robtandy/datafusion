<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Issue #238: Early-Stop `LimitedDistinct`, Frozen-Group `LimitedAggregate` (`q17`), & Exact Parquet Metadata Folding (`q0` & `q6`)

## Problem

Three ClickBench easy wins surfaced in `#230` remained after `#236` and `#237`:

1. **Unordered limited `GROUP BY` / `SELECT DISTINCT` (`q17` — `517.7 ms` vs. ClickHouse `142.0 ms`, `3.65×`):**
   - Official ClickBench `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) FROM hits GROUP BY "UserID", "SearchPhrase" LIMIT 10`) and pure distinct queries (`SELECT "UserID", "SearchPhrase" FROM hits GROUP BY "UserID", "SearchPhrase" LIMIT 10` / `SELECT DISTINCT ... LIMIT 10`) have **no `ORDER BY`** and **no `HAVING`**.
   - Previously, `MorselExec` lowered `Limit(10)` as a separate downstream stage over a full blocking `stage_0` (`AggregateSink`), scanning all `61` row groups (`112.9 MB`), hashing all `20M` rows (`1,147.2 ms` CPU), and materializing all `5M+` distinct groups into a stage store before `LimitSink[10]` discarded `99.9998%` of them.
2. **Metadata-only exact Parquet statistics folding (`q0` & `q6`):**
   - `q0` (`SELECT COUNT(*) FROM hits`) and `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`, through the `hits` view's monotonic `CAST(CAST(EventDate AS Int32) AS Date32)`) have no filters and exact Parquet footer metadata.
   - Previously, `morsel_mode = required` scanned all `61` row groups (`1.67 ms` exec on `q0`, `5.86 ms` exec / `9,838` bytes on `q6`), whereas stock DataFusion's `AggregateStatistics` answered them from metadata in `< 0.1 ms` with `0` row groups scanned.

## Changes Implemented (`#238`)

- **Cooperative Parquet scan early cancellation (`datafusion/core/src/morsel/parquet/ready.rs`, `datafusion/core/src/morsel/parquet.rs`):**
  Added `ReadyReaders::cancel()` backed by an atomic flag and `tokio::sync::watch` cancellation channel so early-stopping sinks unblock waiting `Publisher` lanes, abort in-flight `FileWork` / Phase-2 I/O futures immediately, and drop buffered row groups without stalling or leaking tasks/memory.
- **Early-stop `LimitedDistinctSink` (`datafusion/core/src/morsel/aggregate.rs`, `datafusion/core/src/morsel.rs`, `datafusion/core/src/morsel/planner.rs`):**
  Folds unordered `Limit(skip=O, fetch=Some(K))` (peeling `Projection` / `SubqueryAlias`, stopping at `Filter`/`HAVING`, `Sort`, and CSE boundaries) over `LogicalPlan::Distinct` or zero-aggregate `LogicalPlan::Aggregate` into `Sink::LimitedDistinct`.
  - Uses `DirectIntDistinctLocal` (dense `bool` table for 8/16-bit integers, hash set for 32/64-bit integers) for single-column integer keys and DataFusion's `GroupValues` for general keys, with adaptive whole-batch interning (avoiding micro-slicing on low-cardinality inputs) and a per-chunk `seen[gid - prev_len]` bitmap for order-independent new-group detection.
  - Uses a 1-RG Parquet seed gate only when `K + O <= 64`, releasing all lanes immediately after the first batch does not stop, and triggering `ReadyReaders::cancel()` as soon as `K + O` distinct groups are collected (`LIMIT 0` short-circuits with `0` RGs claimed).
- **Frozen-group `LimitedAggregateSink` + selective dynamic `IN` pushdown (`datafusion/core/src/morsel/aggregate.rs`, `datafusion/core/src/morsel/group_count.rs`, `datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`):**
  Folds unordered `Limit(skip=O, fetch=Some(K))` over grouped `Aggregate` with non-`DISTINCT` aggregate expressions (such as official ClickBench `q17` with `COUNT(*)`) when `K + O <= 4096` and keys are non-float `RowConverter`-compatible:
  - **Phase 1 (`Collecting` / `CollectingIntCount`):** Single-integer `COUNT(*)` queries use `GroupCountState` directly (preserving native `GroupCountSink` speed when unfrozen), while general queries use `GroupedState`. All Phase-1 spills to shared `SpillContext` partition writers are replayed on finalization, and `deferred_radix`, `FrozenKeySet`, `FrozenWorkerState`, and `LimitedAggregateCombiner` all charge `MemoryReservation` (with graceful unfrozen spill fallback when disk spilling is enabled).
  - **Phase 2 (`Frozen`):** Freezes `K + O` distinct keys into `FrozenKeySet` with specialized L1-cache lookup tables eliminating `RowConverter` + `HashMap<Vec<u8>>` overhead: `FastPrimitiveLookup` (dense `u16` LUT for span `<= 65,535`, flat open-addressed table otherwise) covering `Int8`..`UInt64`, `Date32`/`Date64`, `Time32`/`Time64`, `Timestamp`, `Duration`, and `Decimal128`; `FastBytesLookup` for single-column `Utf8`/`LargeUtf8`/`Utf8View`/`Binary`/`LargeBinary`/`BinaryView`; and `FastTwoPrimLookup` (zero-copy `PrimI64Slice` flat open-addressed pair table) for 2-column `<= 64-bit` primitive pairs. Counts in-place for `COUNT(*)` and updates `SUM`/`COUNT` directly via `try_update_indexed` without `take_record_batch`.
  - When sitting over `NativeParquet` (`K + O <= 64`), `bind_dag_dynamic_frozen_group_filters` attaches a per-run `DynamicFilterPhysicalExpr` (`col IN (...) [OR col IS NULL]`). For single-column or narrow fixed-width scans (e.g. `RegionID` + `ResolutionWidth`), `pushdown_filters` is kept `false` on the dynamic hint so `RowGroupPruner` still prunes without losing plain `BulkDecode`; for variable-length or wide payloads (e.g. `SearchPhrase` in `q17`), `RowFilter` runs under `AdaptiveRowFilter` (`skip_bulk_probe = true`) so selective filters skip payload decode while non-selective filters adapt back to `BulkDecode`.
- **Exact Parquet metadata statistics folding (`datafusion/core/src/morsel/parquet.rs`, `datafusion/core/src/morsel/planner.rs`, `datafusion/core/src/morsel.rs`):**
  For unfiltered ungrouped aggregates over native `ParquetScan` (optionally through pass-through `Projection` operators whose statistics propagate via `ProjectionExprs::project_statistics_with_input_schema`, covering ClickBench `q6`'s `EventDate` cast), evaluates each aggregate via `AggregateUDF::value_from_stats` (guarding non-empty floating-point `MIN`/`MAX` against Parquet's NaN-excluding stats) and emits a native `MorselExec` backed by `Source::MetadataValues` (`0` row groups claimed, `0` bytes scanned, strictly native in `morsel_mode = required`).

## Paired Before/After Benchmarks

- **Host:** `rob-tandy-dduck1` (`aarch64`, kernel `7.0.0-1014-aws`), 16 ARM vCPUs, pinned `taskset -c 0-7`, `--threads 8`, `release-nonlto` (`base = 05998f272`, `after = issue #238`), warm page cache (`mincore`: `661,990 / 661,990` pages resident), `1` warmup + `5` interleaved measured trials per query/arm (`vmstat` `96–100%` idle).
- **Dataset:** ClickBench 20-file subset (`hits_20`: `20,000,000` rows, `61` row groups, `105` columns, `2,711,471,866` bytes).

### Well-Predicted Queries & Untouched Control (`morsel_pushdown`, `morsel_mode = required`)

| Query                                                            | Arm             |              Median Total (ms) |       Median Exec (ms) |         `bytes_scanned` | `rgs_claimed` | `process_cpu` (ms) | `ready_wait` (ms) |
| ---------------------------------------------------------------- | --------------- | -----------------------------: | ---------------------: | ----------------------: | ------------: | -----------------: | ----------------: |
| `q0` (`SELECT COUNT(*) FROM hits`)                               | `morsel_before` |                          17.20 |                   1.67 |                       0 |            61 |                0.1 |               1.6 |
| `q0` (`SELECT COUNT(*) FROM hits`)                               | `morsel_after`  |              **15.88** (−7.7%) |        **0.23** (7.3×) |                   **0** |         **0** |            **0.0** |           **0.0** |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`)     | `morsel_before` |                          21.58 |                   5.86 |                   9,838 |            61 |               12.6 |               3.7 |
| `q6` (`SELECT MIN("EventDate"), MAX("EventDate") FROM hits`)     | `morsel_after`  |             **15.98** (−25.9%) |       **0.21** (27.9×) |                   **0** |         **0** |            **0.0** |           **0.0** |
| `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) ... LIMIT 10`) | `morsel_before` |                         517.71 |                 501.82 |             112,942,503 |            61 |            1,147.2 |               9.1 |
| `q17` (`SELECT "UserID", "SearchPhrase", COUNT(*) ... LIMIT 10`) | `morsel_after`  |  **53.90** (−89.6%, **9.61×**) | **38.12** (**13.16×**) | **44,679,636** (−60.4%) |        **49** |   **4.8** (−99.6%) |              37.5 |
| `q17_distinct` (`SELECT "UserID", "SearchPhrase" ... LIMIT 10`)  | `morsel_before` |                         483.21 |                 467.60 |             112,942,503 |            61 |            1,070.1 |              11.4 |
| `q17_distinct` (`SELECT "UserID", "SearchPhrase" ... LIMIT 10`)  | `morsel_after`  | **20.48** (−95.8%, **23.59×**) |  **4.49** (**104.1×**) |  **1,084,706** (−99.0%) |         **1** |  **0.2** (−99.98%) |              28.2 |
| `q16` (untouched control: `ORDER BY COUNT(*) DESC LIMIT 10`)     | `morsel_before` |                         388.84 |                 372.79 |             112,942,503 |            61 |            1,145.8 |              12.5 |
| `q16` (untouched control: `ORDER BY COUNT(*) DESC LIMIT 10`)     | `morsel_after`  |             **392.84** (+1.0%) |     **376.74** (+1.1%) |             112,942,503 |            61 |            1,161.1 |               9.4 |

### Poorly-Predicted / Low-Cardinality & Non-Selective Non-Regression Check (`hits_20`, `pushdown`)

| Query                                                                                                                   | `morsel_before` Exec (ms) | `morsel_after` Exec (ms) |      Delta | `morsel_before` Total (ms) | `morsel_after` Total (ms) | `process_cpu` (ms, B → A) | `ready_wait` (ms, B → A) |
| ----------------------------------------------------------------------------------------------------------------------- | ------------------------: | -----------------------: | ---------: | -------------------------: | ------------------------: | ------------------------: | -----------------------: |
| `SELECT "AdvEngineID", COUNT(*) FROM hits GROUP BY "AdvEngineID" LIMIT 10`                                              |                     20.30 |                **21.49** |      +5.8% |                      36.29 |                     37.19 |          106.2 → **54.2** |                4.3 → 6.6 |
| `SELECT "OS", COUNT(*) FROM hits GROUP BY "OS" LIMIT 5`                                                                 |                     27.41 |                **25.70** |  **−6.2%** |                      42.93 |                 **41.12** |          107.1 → **17.3** |               4.4 → 15.4 |
| `SELECT "RegionID", COUNT(*) FROM hits GROUP BY "RegionID" LIMIT 10`                                                    |                     30.20 |                **28.35** |  **−6.1%** |                      46.09 |                 **44.45** |           112.1 → **3.9** |               3.9 → 19.1 |
| `SELECT "AdvEngineID", COUNT(*) FROM hits GROUP BY "AdvEngineID" LIMIT 100` (13 groups, unfrozen)                       |                     20.78 |                **21.71** |      +4.5% |                      36.72 |                     37.26 |             105.5 → 113.6 |            3.9 → **3.4** |
| `SELECT DISTINCT "AdvEngineID" FROM hits LIMIT 100` (13 groups, never stops)                                            |                     21.99 |                 **8.52** | **−61.3%** |                      37.75 |                 **23.39** |          111.2 → **18.1** |            3.7 → **3.6** |
| `SELECT DISTINCT "SearchEngineID" FROM hits LIMIT 1000` (never stops)                                                   |                     27.22 |                **13.45** | **−50.6%** |                      42.33 |                 **28.71** |          111.4 → **18.1** |            3.6 → **2.9** |
| `SELECT "RegionID", COUNT(*), SUM("ResolutionWidth") FROM hits GROUP BY "RegionID" LIMIT 10`                            |                     59.96 |                **52.88** | **−11.8%** |                      75.85 |                 **68.82** |          256.0 → **57.4** |                4.4 → 9.0 |
| `SELECT "SearchEngineID", "OS", COUNT(*) FROM hits GROUP BY "SearchEngineID", "OS" LIMIT 10`                            |                     83.33 |                **56.00** | **−32.8%** |                      99.40 |                 **71.61** |         456.3 → **137.6** |                        — |
| `SELECT "SearchEngineID", "OS", COUNT(*), MIN("EventDate") FROM hits GROUP BY "SearchEngineID", "OS" LIMIT 10 OFFSET 3` |                     90.63 |                **84.15** |  **−7.2%** |                     106.73 |                **100.66** |         499.7 → **302.4** |                        — |
| `SELECT "OS", "AdvEngineID", COUNT(*), SUM("ResolutionWidth") FROM hits GROUP BY "OS", "AdvEngineID" LIMIT 10`          |                     96.45 |                **75.36** | **−21.9%** |                     112.64 |                 **91.31** |         506.0 → **215.8** |                        — |
| `SELECT "SearchPhrase", COUNT(*) FROM hits GROUP BY "SearchPhrase" LIMIT 10`                                            |                    200.33 |               **160.21** | **−20.0%** |                     216.08 |                **176.17** |          638.6 → **63.9** |                        — |

### 4-Way Warm-Cache Comparison (`harness.py bench --queries q0 q6 q17`, Exact 4-Way Parity Verified)

Engines: `morsel_pushdown` (after `#238`), `stock_default` / `stock_pushdown` (DataFusion), DuckDB `2.0.1`, ClickHouse `26.11.5.8`.

| Query             | Rows | `morsel_pushdown` ms | `stock_default` ms | `stock_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock-PD | Morsel / DuckDB | Morsel / ClickHouse |
| ----------------- | ---: | -------------------: | -----------------: | ------------------: | ------------------: | ----------------------: | ----------------: | --------------: | ------------------: |
| `q0`              |    1 |             **16.5** |               15.9 |                16.2 |                20.3 |                    42.0 |             1.02× |           0.81× |               0.39× |
| `q6`              |    1 |             **16.1** |               16.2 |                16.3 |                39.8 |                    40.0 |             0.99× |           0.40× |               0.40× |
| `q17`             |   10 |             **56.4** |              442.3 |               447.4 |               338.2 |                   142.0 |         **0.13×** |       **0.17×** |           **0.40×** |
| **GeoMean (3/3)** |    — |             **24.6** |               48.5 |                49.1 |                64.9 |                    62.0 |         **0.50×** |       **0.38×** |           **0.40×** |

All 3 queries passed `harness.py`'s full 4-way Arrow parity verification (including verifying every `(UserID, SearchPhrase, COUNT(*))` group returned by `q17` against DuckDB's full `GROUP BY` oracle) with `3/3` native `MorselExec` admission (`0` rejections), and all 12 ClickBench harness unit & 43-query 4-way smoke tests (`test_harness.py`) pass.
