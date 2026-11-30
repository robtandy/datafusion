<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Wave 7B Verification: General Cardinality-Aware HashJoin Build-Side Selection

Verification of the general bottom-up `EstimatedCardinality` estimator and
cardinality-/byte-size-aware join build-side selection in
`datafusion/core/src/morsel/` (`planner.rs`, `dag.rs`, `parquet.rs`,
`hash_join.rs`, issue #257):

1. **Bottom-up `EstimatedCardinality { num_rows: Precision<usize>, total_byte_size: Precision<usize> }`:**
   - **Sources:** Reads projected row counts, uncompressed/Arrow-floored byte
     sizes, and per-column distinct/interval domain bounds from Parquet footer
     statistics (`FileScanConfig` / `ParquetScan`), with projected file-size
     fallback when `collect_statistics = false`; computes exact row counts and
     logical projected data bytes for `MemTable`, `Values`, `EmptyRelation`,
     and `MetadataValues`; reuses cached estimates and column domains across
     `StageSource` and sums branches across `Union`.
   - **Operators & Sinks:** Propagates cardinality, selectivity, and key column
     domains through `Filter` (Parquet interval + `IN`-list bounds, `1 / domain`
     for known column domains, RDBMS/DataFusion `FilterExec::statistics`
     heuristics with damped multi-conjunct backoff, and exact contradiction
     detection), `Projection`, `HashJoin` (Selinger key-domain cardinality for
     `Inner`/`ProbeSemi` and exact bounds across all 11 `ProbeJoinKind`s
     including `Outer`/`Semi`/`Anti`/`Mark`/`Cross` and residual filters),
     `Aggregate` / `Distinct` (exact `1` for ungrouped, domain-bounded and
     key-count heuristics for grouped, plus `HAVING`/post-aggregate operators),
     `Window` (preserving rows + propagating post-window filters), `Sort`/`TopN`,
     and `Limit` (`min(rows - skip, fetch)`).
2. **Swappable `HashJoin` build-side selection:**
   - For every swappable join (`Inner`, `Left` <-> `Right`,
     `LeftSemi` <-> `RightSemi`, `LeftAnti` <-> `RightAnti`,
     `LeftMark` <-> `RightMark`, `Full`, `Cross`), compares `total_byte_size`
     first, breaks ties by `num_rows`, falls back cleanly when statistics are
     `Precision::Absent`, respects `optimizer.join_reordering` and null-aware
     constraints, projects columns back to the exact logical output schema
     order, remaps residual `Join::filter` columns, and runs before dynamic
     join filter binding so flipped smaller builds push selective min/max/IN/
     Bloom filters into the larger probe side.

All logic is strictly opt-in behind `morsel_mode` (`prefer`/`required`) with
zero table names, query IDs, or benchmark-specific rules; stock DataFusion
`JoinSelection` is untouched.

## Full 99/99 TPC-DS SF=1 Admission & Strict Parity

Host: `rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, 8 threads,
deterministic SF=1 Parquet (`--row-group-size 131072`).

```bash
harness.py bench <sf1_dir> --runner <runner_after> --revision wave7b_final \
  --threads 8 --timeout 120 --cache warm --warmups 0 --repeats 1 \
  --arms stock_default morsel_pushdown
```

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted,
  **0 / 99** rejected.
- **Strict Stock DataFusion parity:** **99 / 99** queries match `stock_default`
  identically (lossless Arrow IPC comparison on every statement).

## Paired Before / After Benchmarks

All paired runs execute interleaved `base` (`531467cbf`, Wave 7A) vs. `after`
(Wave 7B) with `taskset -c 0-7`, 8 workers, `morsel_mode=required`,
`profile=pushdown`, warm OS page cache.

### 1. Synthetic Skewed Multi-Way Joins (SF=1 Parquet, 1 warmup + 5 repeats)

Generic multi-way skewed joins over SF=1 Parquet tables (selective filtered
stream joined against a large highly-compressible table via `INNER`, `LEFT`,
and `SEMI` joins, plus a star-join control):

| Synthetic Query | Base ms (Exec) | After ms (Exec) | Total Speedup | Exec Speedup | Join Comb+Fin ms | Dyn Filters Pushed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `syn_skew_inner_wide_left` (3-way skewed `INNER`) | 75.5 (67.0) | 36.0 (27.2) | **2.10x** | **2.46x** | 33.4 -> 0.1 | 5 -> 6 |
| `syn_skew_left_outer_wide` (3-way skewed `LEFT` -> `BuildOuter`) | 86.3 (77.7) | 36.2 (27.5) | **2.38x** | **2.83x** | 44.2 -> 0.1 | 3 -> 6 |
| `syn_skew_semi_agg` (skewed `EXISTS` / `SEMI`) | 105.1 (92.8) | 47.1 (34.7) | **2.23x** | **2.67x** | 47.0 -> 0.2 | 3 -> 4 |
| `syn_skew_ctrl_unfiltered` (star-join control) | 50.3 (38.4) | 49.4 (37.8) | 1.02x | 1.02x | 0.2 -> 0.2 | 5 -> 5 |

### 2. TPC-DS SF=1 Multi-Way Skewed Joins & Controls (1 warmup + 5 repeats)

| Query | Class | Base ms (Exec) | After ms (Exec) | Total Speedup | Exec Speedup | Join Comb+Fin ms | Bytes Scanned (MB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q84` | Filtered multi-way join vs. large dim | 93.6 (82.2) | 43.8 (32.0) | **2.14x** | **2.57x** | 46.5 -> 0.8 | 9.2 -> 9.2 |
| `q70` | Skewed Window/Agg + fact join flip | 195.6 (179.6) | 110.3 (93.7) | **1.77x** | **1.92x** | 27.9 -> 0.1 | 35.4 -> 35.4 |
| `q64` | 18-way join (2x large dim flips) | 306.6 (246.5) | 189.7 (127.8) | **1.62x** | **1.93x** | 128.9 -> 16.2 | 48.7 -> 48.7 |
| `q95` | Multi-way `LeftSemi` build flip | 163.3 (143.6) | 115.1 (94.6) | **1.42x** | **1.52x** | 43.3 -> 42.7 | 25.0 -> 25.0 |
| `q18` | Filtered fact+dim vs. large dim | 132.7 (113.1) | 99.1 (78.1) | **1.34x** | **1.45x** | 37.3 -> 4.1 | 43.4 -> 43.4 |
| `q29` | 3-way fact join build flip | 115.1 (92.6) | 101.6 (77.9) | **1.13x** | **1.19x** | 11.4 -> 2.6 | 34.7 -> 40.1 |
| `q23` | Multi-stage semi/fact join flip | 698.4 (604.7) | 628.3 (530.9) | **1.11x** | **1.14x** | 8.6 -> 11.8 | 171.8 -> 145.4 |
| **Sum (7 wins)** | — | **1,705.3 (1,462.3)** | **1,287.9 (1,035.0)** | **1.32x** | **1.41x** | **303.9 -> 78.3** | — |
| `q03` | Star-join control | 22.3 (10.4) | 23.1 (11.0) | 0.96x | 0.95x | 0.2 -> 0.2 | 6.4 -> 6.4 |
| `q06` | Star-join control | 63.9 (46.9) | 64.4 (46.7) | 0.99x | 1.00x | 3.9 -> 3.8 | 15.3 -> 15.3 |
| `q07` | Multi-filter star-join control | 75.1 (60.5) | 73.9 (58.6) | 1.02x | 1.03x | 1.3 -> 1.3 | 45.6 -> 45.6 |
| `q19` | Star-join control | 56.7 (40.5) | 56.1 (38.9) | 1.01x | 1.04x | 2.8 -> 1.1 | 28.0 -> 28.0 |
| `q42` | Star-join control | 30.8 (19.1) | 31.7 (19.7) | 0.97x | 0.97x | 0.0 -> 0.0 | 15.8 -> 15.8 |
| `q52` | Star-join control | 31.4 (19.4) | 31.8 (19.0) | 0.99x | 1.02x | 0.0 -> 0.0 | 15.8 -> 15.8 |
| `q72` | 10-way outer-join control | 187.4 (162.2) | 189.8 (163.4) | 0.99x | 0.99x | 10.8 -> 10.6 | 59.7 -> 59.7 |
| `q96` | Star-join control | 40.2 (28.2) | 40.0 (27.6) | 1.01x | 1.02x | 0.1 -> 0.1 | 14.9 -> 14.9 |

### 3. TPC-H SF=5 Non-Regression Check (All 22 Queries, 1 warmup + 3 repeats)

Every query produced identical row counts and bit-for-bit identical
`bytes_scanned` between `base` and `after`:

- **Total sum (22 queries):** `8,047.1 ms` -> `7,997.0 ms` (`0.994x` total,
  `0.992x` exec — slight net improvement, zero regressions)
- **Geometric mean (`after / base`):** **`0.998x`**
- **Range across all 22 queries:** `0.950x` (`q5`) to `1.045x` (`q4`),
  with zero bytes-scanned or plan regressions on any query (`q14`: `1.004x`,
  `q17`: `0.997x`, `q20`: `0.998x`).
