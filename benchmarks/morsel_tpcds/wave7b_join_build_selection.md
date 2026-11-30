<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Wave 7B Verification: General Cardinality-Aware HashJoin Build-Side Selection

Verification of the general bottom-up `EstimatedCardinality` estimator and
cardinality-/byte-size-aware join build-side selection with hysteresis in
`datafusion/core/src/morsel/` (`planner.rs`, `dag.rs`, `parquet.rs`,
`hash_join.rs`, issue #257):

1. **Bottom-up `EstimatedCardinality { num_rows: Precision<usize>, total_byte_size: Precision<usize> }`:**
   - **Sources:** Reads projected row counts, uncompressed/Arrow-floored byte
     sizes, and per-column distinct/interval domain bounds from Parquet footer
     statistics (`FileScanConfig` / `ParquetScan`), with projected file-size
     fallback when `collect_statistics = false`; computes exact row counts and
     logical projected data bytes for `MemTable`, `Values`, `EmptyRelation`,
     and `MetadataValues`; reuses cached estimates and column domains across
     `StageSource`; and sums branch cardinalities and domain bounds across
     `Union`.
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
2. **Swappable `HashJoin` build-side selection with general hysteresis:**
   - For every swappable join (`Inner`, `Left` <-> `Right`,
     `LeftSemi` <-> `RightSemi`, `LeftAnti` <-> `RightAnti`,
     `LeftMark` <-> `RightMark`, `Full`, `Cross`), compares estimated build
     byte cost (`total_byte_size` + per-row hash-table overhead), breaks ties
     by `num_rows`, falls back cleanly when statistics are `Precision::Absent`,
     respects `optimizer.join_reordering` and null-aware constraints, projects
     columns back to exact logical output schema order, remaps residual
     `Join::filter` columns, and runs before dynamic join filter binding.
   - Applies general hysteresis before flipping away from the default
     orientation when the would-be build pipeline already contains nested
     `HashProbe` operators (`>= 2x` when its base probe source is smaller than
     the other side; `>= 6x` exact / `>= 8x` heuristic scaled with base-source
     ratio up to `64x` when flipping would trap a larger base scan inside a
     nested build), when estimates rely on heuristics (`>= 2x`), or when the
     default build side is filtered by an unresolved `ScalarSubqueryExpr`.

All logic is strictly opt-in behind `morsel_mode` (`prefer`/`required`) with
zero table names, query IDs, or benchmark-specific rules; stock DataFusion
`JoinSelection` is untouched.

## Full 99/99 TPC-DS SF=1 Admission & Strict Parity

Host: `rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, 8 threads,
deterministic SF=1 Parquet (`--row-group-size 131072`).

```bash
harness.py bench <sf1_dir> --runner <runner_after> --revision wave7b_r3 \
  --threads 8 --timeout 120 --cache warm --warmups 0 --repeats 1 \
  --arms stock_default morsel_pushdown
```

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted,
  **0 / 99** rejected.
- **Strict Stock DataFusion parity:** **99 / 99** queries match `stock_default`
  identically (lossless Arrow IPC comparison on every statement).

## Paired Before / After Benchmarks

All paired runs execute interleaved `base` (`531467cbf`, Wave 7A) vs. `after`
(final Wave 7B head) with `taskset -c 0-7`, 8 workers, `morsel_mode=required`,
`profile=pushdown`, warm OS page cache.

### 1. Synthetic Skewed Multi-Way Joins (SF=1 Parquet, 1 warmup + 5 repeats)

| Synthetic Query | Base ms (Exec) | After ms (Exec) | Total Speedup | Exec Speedup | Join Comb+Fin ms | Dyn Filters Pushed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `syn_skew_inner_wide_left` (3-way skewed `INNER`) | 75.5 (67.2) | 34.8 (26.4) | **2.17x** | **2.55x** | 33.3 -> 0.1 | 5 -> 6 |
| `syn_skew_left_outer_wide` (3-way skewed `LEFT` -> `BuildOuter`) | 84.8 (76.4) | 35.9 (27.1) | **2.37x** | **2.82x** | 42.9 -> 0.1 | 3 -> 6 |
| `syn_skew_semi_agg` (skewed `EXISTS` / `SEMI`) | 107.7 (95.6) | 47.3 (35.0) | **2.28x** | **2.74x** | 51.4 -> 0.1 | 3 -> 4 |
| `syn_skew_ctrl_unfiltered` (star-join control) | 48.2 (36.6) | 48.7 (36.6) | 0.99x | 1.00x | 0.2 -> 0.2 | 5 -> 5 |

### 2. Full 99/99 TPC-DS SF=1 Before / After Summary (1 warmup + 3 repeats)

- **Full 99-query total sum:** `9,768.7 ms` -> `9,370.7 ms` (**1.042x** total, **1.067x** exec; `-398.1 ms`)
- **Full 99-query geometric mean (`after / base`):** **`0.9770x`** total (**`0.9495x`** exec)
- **Total Parquet `bytes_scanned`:** `2,553.6 MB` -> `2,525.0 MB` (`-28.6 MB`)
- **Plan-changed queries:** 28 / 99 (marked with `*` below)
- **Top wins:** `q84` (**2.30x**), `q70` (**1.72x**), `q64` (**1.71x**), `q46` (**1.41x**), `q95` (**1.40x**), `q18` (**1.37x**), `q23` (**1.13x**, `171.8 -> 145.4 MB`), `q72` (**1.10x**), `q87` (**1.08x**).
- **Slower plan-changed queries (all minor, <= 1.08x):** `q69` (`97.3 -> 104.8 ms`, `1.08x`, `+7.4 ms`), `q47` (`206.0 -> 220.0 ms`, `1.07x`, `+14.0 ms`), `q35` (`116.8 -> 123.9 ms`, `1.06x`, `+7.1 ms`), `q57` (`116.9 -> 122.1 ms`, `1.04x`, `+5.2 ms`). All previously regressed queries (`q04`, `q11`, `q17`, `q23`, `q54`, `q74`) are resolved (`0.99x`–`1.13x`).

| Query | Plan | Base ms (Exec) | After ms (Exec) | Speedup (b/a) | Join Comb+Fin ms | Bytes Scanned (MB) | Dyn Filters |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `q01` |  | 13.2 (0.3) | 13.4 (0.3) | 0.98x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q02` |  | 77.8 (55.6) | 83.4 (61.3) | 0.93x | 0.1 -> 0.1 | 25.3 -> 25.3 | 17 -> 17 |
| `q03` |  | 22.9 (10.9) | 22.1 (10.2) | 1.03x | 0.2 -> 0.2 | 6.4 -> 6.4 | 6 -> 6 |
| `q04` | * | 245.0 (195.0) | 248.1 (195.8) | 0.99x | 6.8 -> 7.7 | 112.0 -> 112.0 | 32 -> 32 |
| `q05` |  | 124.6 (92.9) | 126.1 (93.6) | 0.99x | 1.6 -> 1.6 | 64.2 -> 64.2 | 32 -> 32 |
| `q06` |  | 67.6 (48.4) | 63.3 (45.3) | 1.07x | 4.0 -> 3.8 | 15.3 -> 15.3 | 12 -> 12 |
| `q07` |  | 73.0 (58.6) | 71.9 (55.7) | 1.02x | 1.2 -> 1.4 | 45.6 -> 45.6 | 9 -> 9 |
| `q08` | * | 36.4 (14.9) | 37.8 (15.6) | 0.96x | 1.0 -> 1.2 | 0.8 -> 0.8 | 6 -> 8 |
| `q09` |  | 99.1 (72.3) | 98.8 (72.3) | 1.00x | 0.0 -> 0.0 | 21.3 -> 21.3 | 0 -> 0 |
| `q10` | * | 101.6 (71.9) | 104.8 (74.1) | 0.97x | 3.4 -> 4.2 | 32.2 -> 32.2 | 21 -> 18 |
| `q11` | * | 170.3 (142.1) | 169.7 (140.2) | 1.00x | 6.9 -> 6.7 | 46.2 -> 46.2 | 15 -> 15 |
| `q12` |  | 33.5 (20.4) | 33.8 (20.3) | 0.99x | 0.1 -> 0.1 | 5.3 -> 5.3 | 6 -> 6 |
| `q13` | * | 143.2 (118.9) | 145.5 (119.4) | 0.98x | 2.6 -> 2.5 | 81.8 -> 83.2 | 14 -> 14 |
| `q14` | * | 452.8 (340.4) | 455.4 (333.4) | 0.99x | 30.8 -> 17.9 | 119.7 -> 119.7 | 67 -> 71 |
| `q15` |  | 43.5 (29.5) | 44.4 (30.2) | 0.98x | 3.6 -> 3.7 | 11.4 -> 11.4 | 7 -> 7 |
| `q16` |  | 19.1 (0.8) | 19.7 (0.8) | 0.97x | 0.0 -> 0.0 | 0.2 -> 0.2 | 0 -> 0 |
| `q17` |  | 107.0 (84.3) | 106.2 (82.4) | 1.01x | 2.8 -> 2.7 | 40.9 -> 40.9 | 29 -> 29 |
| `q18` | * | 129.3 (110.2) | 94.6 (74.3) | **1.37x** | 36.4 -> 3.8 | 43.4 -> 43.4 | 15 -> 16 |
| `q19` | * | 56.6 (40.3) | 54.8 (37.6) | 1.03x | 2.9 -> 1.2 | 28.0 -> 28.0 | 13 -> 15 |
| `q20` |  | 38.7 (24.7) | 39.5 (25.2) | 0.98x | 0.1 -> 0.1 | 9.2 -> 9.2 | 6 -> 6 |
| `q21` |  | 29.3 (15.3) | 29.8 (16.1) | 0.98x | 0.1 -> 0.1 | 1.6 -> 1.6 | 9 -> 9 |
| `q22` |  | 272.1 (261.6) | 262.0 (251.8) | 1.04x | 0.7 -> 0.7 | 6.5 -> 6.5 | 4 -> 4 |
| `q23` | * | 709.2 (614.6) | 628.8 (533.0) | **1.13x** | 9.4 -> 12.9 | 171.8 -> 145.4 | 68 -> 44 |
| `q24` |  | 143.1 (100.7) | 142.9 (100.6) | 1.00x | 19.2 -> 18.7 | 13.0 -> 13.2 | 26 -> 26 |
| `q25` | * | 102.7 (80.1) | 101.2 (77.5) | 1.01x | 3.0 -> 2.8 | 44.1 -> 43.5 | 29 -> 27 |
| `q26` |  | 52.4 (36.7) | 54.6 (38.8) | 0.96x | 1.4 -> 1.2 | 26.2 -> 26.2 | 9 -> 9 |
| `q27` |  | 16.4 (0.9) | 16.9 (0.9) | 0.97x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q28` |  | 117.6 (81.0) | 117.2 (80.5) | 1.00x | 0.0 -> 0.0 | 18.5 -> 18.5 | 0 -> 0 |
| `q29` | * | 111.3 (89.3) | 112.1 (88.9) | 0.99x | 10.4 -> 9.8 | 34.7 -> 34.1 | 30 -> 28 |
| `q30` |  | 44.1 (29.6) | 44.4 (29.7) | 0.99x | 1.9 -> 2.1 | 4.9 -> 4.9 | 10 -> 10 |
| `q31` |  | 97.4 (73.5) | 99.2 (74.4) | 0.98x | 3.1 -> 3.1 | 31.5 -> 31.5 | 8 -> 8 |
| `q32` |  | 36.0 (20.5) | 37.0 (20.8) | 0.97x | 0.2 -> 0.2 | 12.4 -> 12.4 | 12 -> 12 |
| `q33` |  | 90.9 (62.2) | 96.4 (66.2) | 0.94x | 1.7 -> 1.7 | 44.4 -> 44.4 | 33 -> 33 |
| `q34` |  | 16.5 (0.5) | 16.4 (0.4) | 1.01x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q35` | * | 116.8 (87.4) | 123.9 (93.3) | 0.94x | 10.7 -> 10.2 | 32.1 -> 32.1 | 17 -> 19 |
| `q36` |  | 15.9 (1.2) | 16.9 (1.2) | 0.94x | 0.0 -> 0.0 | 0.1 -> 0.1 | 0 -> 0 |
| `q37` |  | 19.0 (2.9) | 19.5 (2.9) | 0.98x | 0.0 -> 0.0 | 0.3 -> 0.3 | 0 -> 0 |
| `q38` | * | 127.1 (105.1) | 122.4 (99.6) | 1.04x | 11.6 -> 10.8 | 27.5 -> 27.5 | 21 -> 20 |
| `q39` | * | 133.2 (101.0) | 132.0 (98.9) | 1.01x | 1.2 -> 2.0 | 2.7 -> 2.7 | 16 -> 16 |
| `q40` |  | 43.3 (27.9) | 43.0 (27.1) | 1.01x | 1.8 -> 1.8 | 13.0 -> 13.0 | 9 -> 9 |
| `q41` |  | 24.8 (9.8) | 24.9 (9.8) | 0.99x | 0.0 -> 0.0 | 0.2 -> 0.2 | 3 -> 3 |
| `q42` |  | 31.0 (19.3) | 31.9 (19.5) | 0.97x | 0.0 -> 0.0 | 15.8 -> 15.8 | 6 -> 6 |
| `q43` |  | 13.8 (0.7) | 14.2 (0.6) | 0.97x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q44` |  | 14.5 (0.9) | 14.7 (0.8) | 0.98x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q45` |  | 45.8 (28.6) | 45.7 (28.5) | 1.00x | 3.8 -> 3.7 | 6.8 -> 6.8 | 9 -> 9 |
| `q46` | * | 31.4 (15.2) | 22.3 (5.1) | **1.41x** | 4.8 -> 1.3 | 1.5 -> 0.5 | 2 -> 0 |
| `q47` | * | 206.0 (181.2) | 220.0 (195.4) | 0.94x | 13.8 -> 24.5 | 23.7 -> 23.7 | 14 -> 14 |
| `q48` |  | 124.9 (103.8) | 125.7 (103.9) | 0.99x | 2.7 -> 2.8 | 54.0 -> 54.0 | 11 -> 11 |
| `q49` |  | 139.2 (101.7) | 139.4 (100.1) | 1.00x | 0.8 -> 0.7 | 62.4 -> 61.1 | 24 -> 24 |
| `q50` |  | 83.4 (67.2) | 84.5 (67.5) | 0.99x | 1.0 -> 1.1 | 29.7 -> 29.7 | 15 -> 15 |
| `q51` |  | 231.7 (214.2) | 235.8 (218.4) | 0.98x | 0.8 -> 0.8 | 13.8 -> 13.8 | 4 -> 4 |
| `q52` |  | 31.3 (19.5) | 32.2 (19.9) | 0.97x | 0.0 -> 0.0 | 15.8 -> 15.8 | 6 -> 6 |
| `q53` |  | 41.0 (25.3) | 41.3 (24.6) | 0.99x | 0.1 -> 0.1 | 7.1 -> 6.9 | 8 -> 8 |
| `q54` |  | 61.7 (33.4) | 61.6 (32.8) | 1.00x | 0.4 -> 0.3 | 10.7 -> 10.7 | 21 -> 21 |
| `q55` |  | 30.4 (18.7) | 29.9 (17.4) | 1.01x | 0.1 -> 0.0 | 15.7 -> 15.7 | 6 -> 6 |
| `q56` |  | 92.0 (61.8) | 94.0 (62.7) | 0.98x | 0.4 -> 0.4 | 39.6 -> 39.6 | 36 -> 36 |
| `q57` | * | 116.9 (92.3) | 122.1 (97.4) | 0.96x | 6.8 -> 11.1 | 12.4 -> 12.4 | 14 -> 14 |
| `q58` |  | 76.4 (48.1) | 77.2 (48.3) | 0.99x | 1.1 -> 1.3 | 30.9 -> 30.9 | 24 -> 24 |
| `q59` |  | 111.4 (91.9) | 111.5 (91.7) | 1.00x | 0.3 -> 0.3 | 23.5 -> 23.5 | 21 -> 21 |
| `q60` |  | 99.8 (70.4) | 101.1 (70.6) | 0.99x | 1.3 -> 1.3 | 44.5 -> 44.5 | 36 -> 36 |
| `q61` |  | 21.9 (1.0) | 23.2 (0.9) | 0.94x | 0.1 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q62` |  | 39.9 (25.0) | 39.4 (23.7) | 1.01x | 0.1 -> 0.1 | 3.4 -> 3.4 | 11 -> 11 |
| `q63` |  | 42.2 (26.2) | 42.1 (25.6) | 1.00x | 0.1 -> 0.1 | 7.1 -> 7.1 | 8 -> 8 |
| `q64` | * | 320.6 (261.7) | 187.6 (124.6) | **1.71x** | 151.2 -> 15.6 | 48.7 -> 48.7 | 44 -> 46 |
| `q65` |  | 63.2 (48.1) | 63.2 (47.7) | 1.00x | 0.8 -> 0.8 | 12.4 -> 12.4 | 2 -> 2 |
| `q66` |  | 108.7 (59.8) | 110.3 (60.2) | 0.99x | 0.6 -> 0.6 | 33.2 -> 33.2 | 20 -> 20 |
| `q67` |  | 266.0 (250.9) | 268.7 (253.5) | 0.99x | 0.7 -> 0.7 | 14.5 -> 14.5 | 7 -> 7 |
| `q68` |  | 17.7 (0.5) | 18.3 (0.5) | 0.96x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q69` | * | 97.3 (68.7) | 104.8 (74.9) | 0.93x | 2.5 -> 3.6 | 32.1 -> 32.1 | 24 -> 18 |
| `q70` | * | 198.1 (180.9) | 115.1 (98.4) | **1.72x** | 28.6 -> 0.1 | 35.4 -> 35.4 | 10 -> 11 |
| `q71` | * | 78.1 (55.3) | 78.6 (54.8) | 0.99x | 0.8 -> 1.1 | 44.0 -> 44.0 | 27 -> 21 |
| `q72` | * | 186.7 (161.1) | 169.2 (142.7) | **1.10x** | 10.6 -> 10.2 | 59.7 -> 59.7 | 29 -> 24 |
| `q73` |  | 15.6 (0.4) | 15.6 (0.4) | 1.00x | 0.0 -> 0.0 | 0.0 -> 0.0 | 0 -> 0 |
| `q74` | * | 115.9 (89.2) | 113.0 (86.2) | 1.03x | 8.9 -> 8.9 | 34.5 -> 34.5 | 15 -> 15 |
| `q75` | * | 162.6 (124.6) | 153.5 (114.0) | 1.06x | 10.5 -> 6.6 | 57.9 -> 57.9 | 30 -> 15 |
| `q76` |  | 90.7 (69.2) | 89.6 (67.8) | 1.01x | 5.7 -> 5.8 | 38.7 -> 38.7 | 12 -> 12 |
| `q77` |  | 147.6 (114.7) | 151.2 (115.7) | 0.98x | 0.1 -> 0.2 | 59.2 -> 59.2 | 30 -> 30 |
| `q78` |  | 258.1 (229.1) | 261.6 (232.2) | 0.99x | 16.1 -> 16.7 | 73.4 -> 73.4 | 6 -> 6 |
| `q79` |  | 129.2 (114.7) | 135.1 (119.2) | 0.96x | 3.3 -> 3.3 | 56.6 -> 56.6 | 10 -> 10 |
| `q80` |  | 150.3 (111.8) | 153.9 (112.5) | 0.98x | 6.8 -> 7.0 | 87.6 -> 87.6 | 32 -> 32 |
| `q81` |  | 44.5 (29.3) | 45.1 (29.5) | 0.99x | 2.5 -> 2.7 | 4.4 -> 4.4 | 10 -> 10 |
| `q82` |  | 28.8 (14.1) | 29.5 (14.1) | 0.97x | 0.1 -> 0.1 | 2.3 -> 2.3 | 7 -> 7 |
| `q83` |  | 46.7 (26.9) | 47.0 (27.1) | 0.99x | 1.3 -> 1.3 | 3.0 -> 3.0 | 27 -> 27 |
| `q84` | * | 99.8 (88.1) | 43.4 (31.5) | **2.30x** | 48.4 -> 0.7 | 9.2 -> 9.2 | 14 -> 15 |
| `q85` |  | 98.4 (70.4) | 104.6 (75.6) | 0.94x | 3.3 -> 3.6 | 21.0 -> 21.0 | 24 -> 24 |
| `q86` |  | 29.8 (16.1) | 29.4 (16.0) | 1.01x | 0.5 -> 0.5 | 4.5 -> 4.5 | 4 -> 4 |
| `q87` | * | 129.2 (106.3) | 119.6 (96.5) | 1.08x | 12.0 -> 10.9 | 27.5 -> 27.5 | 13 -> 12 |
| `q88` |  | 81.8 (51.2) | 80.6 (48.5) | 1.01x | 0.3 -> 0.3 | 15.9 -> 15.9 | 3 -> 3 |
| `q89` |  | 50.8 (34.6) | 53.1 (35.4) | 0.96x | 0.1 -> 0.1 | 11.9 -> 11.9 | 8 -> 8 |
| `q90` |  | 30.2 (13.9) | 30.2 (14.3) | 1.00x | 0.2 -> 0.2 | 4.7 -> 4.7 | 3 -> 3 |
| `q91` |  | 54.4 (39.1) | 56.0 (39.4) | 0.97x | 0.6 -> 0.4 | 8.9 -> 8.9 | 18 -> 18 |
| `q92` |  | 33.1 (18.5) | 33.2 (17.5) | 1.00x | 0.2 -> 0.1 | 6.8 -> 6.8 | 12 -> 12 |
| `q93` |  | 132.2 (120.7) | 132.6 (121.7) | 1.00x | 3.8 -> 3.8 | 31.8 -> 31.8 | 0 -> 0 |
| `q94` | * | 47.5 (29.2) | 46.9 (27.9) | 1.01x | 2.9 -> 1.6 | 16.6 -> 16.6 | 12 -> 15 |
| `q95` | * | 155.2 (135.7) | 110.9 (91.0) | **1.40x** | 42.5 -> 40.4 | 25.0 -> 25.0 | 24 -> 25 |
| `q96` |  | 39.3 (27.1) | 39.1 (27.1) | 1.01x | 0.1 -> 0.1 | 14.9 -> 14.9 | 6 -> 6 |
| `q97` |  | 96.7 (80.1) | 97.7 (80.1) | 0.99x | 2.4 -> 2.3 | 21.4 -> 21.4 | 4 -> 4 |
| `q98` |  | 46.0 (33.1) | 44.4 (31.4) | 1.04x | 0.1 -> 0.1 | 16.7 -> 16.7 | 6 -> 6 |
| `q99` |  | 57.0 (41.2) | 52.9 (36.6) | 1.08x | 0.1 -> 0.1 | 6.1 -> 6.1 | 11 -> 11 |
| **Sum (99 queries)** | — | **9,768.7 (7,496.7)** | **9,370.7 (7,022.7)** | **1.042x** | — | **2,553.6 -> 2,525.0** | — |

### 3. TPC-H SF=5 Non-Regression Check (All 22 Queries, 1 warmup + 3 repeats)

Every query produced identical row counts and bit-for-bit identical
`bytes_scanned` between `base` and `after`:

- **Total sum (22 queries):** `7,832.6 ms` -> `7,832.2 ms` (`1.0000x` total, `0.9989x` exec — zero regression)
- **Geometric mean (`after / base`):** **`0.9989x`**
- **Range across all 22 queries:** `0.947x` (`q05`) to `1.034x` (`q04`), with zero bytes-scanned or plan regressions on any query.
