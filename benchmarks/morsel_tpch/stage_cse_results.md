<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# TPC-H SF5 & TPC-DS SF10 Paired Benchmark: Materialized CTE & Common Subplan (Stage) CSE (#228)

This note records the quiet-host paired before/after benchmarks and full parity
verification for **Materialized CTE & Common Subplan (Stage) CSE** (`#228`) in
the opt-in experimental morsel planner and DAG runtime
(`datafusion/core/src/morsel/`), measured against base `1663c620e` (unbounded-pool
tables at `92a4f5ac0`; bounded-pool `q65`/`q78`/`q11` and zero-spill checks at
`b9e839185` / `8b8b59a17`).

## Summary of Results

- **TPC-H SF=5 `q15` (`697.3 → 343.4 ms`, `2.03×` faster, `−353.9 ms`):**
  Inlined `revenue0` (`GROUP BY l_suppkey`) is automatically deduplicated into a
  single shared `Stage cse_0 (shared, consumers=2)` feeding both `scalar_sq_0`
  (`MAX(total_revenue)`) and the root `supplier ⋈ revenue0` join. Parquet row
  groups claimed drop **`481 → 241`** (`2.00×`), bytes scanned drop
  **`605.1 → 303.5 MB`** (`1.99×`), and `aggregate_finalizations` drops
  **`3 → 2`**.
- **TPC-H SF=5 `q11` (`102.8 → 63.1 ms`, `1.63×` faster, `−39.7 ms`):**
  Projection-subsumed Join CSE shares the filtered
  `partsupp ⋈ supplier ⋈ nation[GERMANY]` subplan as
  `Stage cse_0 (shared, consumers=2)` (preserving all internal dynamic join
  filter pushdown from `nation → supplier → partsupp`), feeding both
  `scalar_sq_0` (via zero-copy column projection) and the main
  `GROUP BY ps_partkey` aggregate. Row groups claimed drop **`68 → 34`**
  (`2.00×`), bytes scanned drop **`70.2 → 38.4 MB`** (`1.83×`), and
  `join_build_finalizations` drops **`4 → 2`**, flipping `q11` to beat DuckDB
  2.0.1 (`91.5 ms`) at **`0.69×` (`1.45×` faster)**.
- **Zero regression on TPC-H `q2`, `q17`, `q20`:** Single-consumer
  cross-`Aggregate` dynamic join filter pushdown (`#206`) is untouched —
  identical row groups claimed, identical bytes scanned, identical finalization
  counts, and medians within `±1%`.
- **Full 22/22 TPC-H SF=5 parity & non-regression:** All **`22 / 22`** standard
  TPC-H queries pass lossless Arrow IPC parity against **DuckDB 2.0.1** under
  `morsel_mode=required` (`0` fallbacks, `0` rejections, `100%` warm-cache
  `mincore` page residency). Single-config `morsel_pushdown` lands at
  **`299.2 ms` vs. DuckDB 2.0.1's `297.5 ms` (`1.006×`)** 22-query geometric
  mean, winning **`13 / 22`** queries (`q3`, `q4`, `q7`, `q8`, `q11`, `q12`,
  `q13`, `q14`, `q16`, `q17`, `q20`, `q21`, `q22`) and closing the 22-query sum
  to **`7,780.9 ms` vs. `7,532.7 ms` (`1.033×`)**.
- **TPC-DS SF=10 verification (`1663c620e` vs. `92a4f5ac0` / `8b8b59a17`,
  exact key-multiplicity guard & spill-safe `MaterializedStage`):**
  - All 8 guarded queries (`q4`, `q11`, `q74`, `q24`, `q59`, `q61`, `q64`,
    `q95`) preserve exact base plans, row-group counts, and scanned bytes (`q4`
    `3,515.1 → 3,533.0 ms`, `q11` `1,655.8 → 1,682.9 ms`, `q74`
    `1,031.5 → 1,044.4 ms`, `q64` `2,775.9 → 2,750.1 ms`).
  - Bounded-pool verification at `b9e839185` (3 interleaved repeats, unchanged
    at `8b8b59a17`): `q65` completes with `0` spills and full CSE speedup at
    both `256 MiB` (`1,192.3 → 726.2 ms`, **`1.64×`**) and `512 MiB`
    (`1,181.5 → 716.4 ms`, **`1.65×`**), `q78` at `1024 MiB` completes with `0`
    spills (`2,453.4 → 2,440.0 ms`), and `q11` at `3072 MiB` completes with `0`
    spills (`1,666.0 → 1,649.6 ms`).
  - All 7 CSE-active TPC-DS SF=10 queries (`q1`, `q30`, `q65`, `q81`, `q83`,
    `q88`, `q90`) match base outputs exactly, record `0` spills under the
    default unbounded pool at `8b8b59a17` (as do TPC-H `q15` and `q11`), and
    drop combined execution time from **`3,656.7 → 1,813.5 ms`** (**`2.02×`
    faster**, **`−1,843.2 ms`**), including **`q88` (`4.78×`)**, **`q90`
    (`1.80×`)**, **`q65` (`1.68×`)**, **`q1` (`1.66×`)**, **`q30` (`1.42×`)**,
    and **`q81` (`1.22×`)**, while cutting scanned bytes by **`53.2%`**
    (`1,845.2 → 862.7 MB`).

## Environment & Protocol

- **Host:** `rob-tandy-dduck1` (16 ARM Neoverse-N1 cores; benchmark pinned to 8
  cores via `taskset -c 0-7`, `--threads 8`; quiet host verified via
  `vmstat -y 1 3`: `92–99%` idle before and `98–99%` idle after).
- **Datasets:**
  - TPC-H SF=5 Parquet (`$HOME/.cache/issue193/tpch_sf5`, 131,072-row row
    groups, 100% warm Linux page cache verified via `mincore`).
  - TPC-DS SF=10 Parquet (`$HOME/.cache/dduck_tpcds_sf10/tpcds/sf10`, 24 tables).
- **Engines & Revisions:**
  - **Before (base):** `morsel-execution` at `1663c620e` (`morsel_pushdown`,
    `morsel_mode=required`).
  - **After (PR `#228`):** `92a4f5ac0` (unbounded-pool TPC-H SF=5 & TPC-DS
    SF=10 tables below) and `b9e839185` / `8b8b59a17` (adds parallel-sharded
    spill-safe `MaterializedStage` with Open-join-only proactive spilling and
    exact key-multiplicity fan-out bounds; re-verified zero spills on TPC-H
    `q15`/`q11` and all 7 CSE-active TPC-DS queries, and used for the
    bounded-pool `q65`/`q78`/`q11` table below), both under `morsel_pushdown`,
    `morsel_mode=required`.
  - **Reference:** DuckDB `2.0.1` (`duckdb_default`), run paired in both TPC-H
    sessions to confirm host stability.
- **Timing Protocol:** Fresh process per trial, `1` unmeasured warmup + `5`
  measured repeats for the paired TPC-H 5-query focus set (`q15`, `q11`, `q2`,
  `q17`, `q20`), `1` unmeasured warmup + `3` measured repeats for the full 22/22
  TPC-H parity & non-regression sweep, and `1` warmup/parity verification + `3`
  interleaved repeats per query for TPC-DS SF=10.

## 1. Paired Before/After TPC-H SF=5 Focus Benchmark (`1663c620e` vs. `92a4f5ac0`)

Medians in milliseconds with `min–max` across 5 measured warm-cache repeats:

| Query | Before `morsel_pd` ms (min–max) | After `morsel_pd` ms (min–max) |   Speedup | DuckDB-B ms | DuckDB-A ms | After / DuckDB | RGs Claimed (B→A) |  Scanned MB (B→A) | Agg Fins (B→A) | Join Builds (B→A) |
| ----- | ------------------------------: | -----------------------------: | --------: | ----------: | ----------: | -------------: | ----------------: | ----------------: | -------------: | ----------------: |
| `q15` |             697.3 (648.3–716.7) |        **343.4** (340.4–347.3) | **2.03×** |       259.2 |       261.5 |          1.31× |     **481 → 241** | **605.1 → 303.5** |      **3 → 2** |             1 → 1 |
| `q11` |             102.8 (101.3–104.3) |         **63.1** (61.6–64.4)   | **1.63×** |        92.0 |        91.5 |      **0.69×** |       **68 → 34** |   **70.2 → 38.4** |          2 → 2 |         **4 → 2** |
| `q2`  |             144.8 (141.4–147.4) |            143.6 (142.5–146.4) |     1.01× |       122.3 |       122.9 |          1.17× |           78 → 78 |       69.1 → 69.1 |          1 → 1 |             8 → 8 |
| `q17` |             379.3 (377.5–383.9) |            381.7 (378.9–386.9) |     0.99× |       393.7 |       394.8 |      **0.97×** |         488 → 488 |     513.3 → 513.3 |          2 → 2 |             2 → 2 |
| `q20` |             274.2 (273.6–280.7) |            272.9 (272.6–276.8) |     1.00× |       289.5 |       289.5 |      **0.94×** |         282 → 282 |     347.0 → 347.0 |          1 → 1 |             4 → 4 |

## 2. Full 22/22 TPC-H SF=5 Parity & Non-Regression Check (`92a4f5ac0` vs. DuckDB 2.0.1)

Every query verified lossless Arrow IPC parity against DuckDB 2.0.1 prior to
timing (3 measured warm-cache repeats, 8 pinned cores):

| Query   |   Rows | `morsel_pushdown` ms (min–max) | `duckdb_default` ms (min–max) | Morsel / DuckDB | RGs Claimed |
| ------- | -----: | -----------------------------: | ----------------------------: | --------------: | ----------: |
| `q1`    |      4 |            583.9 (576.3–584.5) |           457.1 (457.0–457.8) |           1.28× |         240 |
| `q2`    |    100 |            143.8 (142.3–145.7) |           118.0 (116.7–124.8) |           1.22× |          78 |
| `q3`    |     10 |            323.7 (316.9–325.2) |           334.2 (333.8–338.2) |       **0.97×** |         310 |
| `q4`    |      5 |            165.0 (159.3–176.9) |           184.4 (182.2–200.4) |       **0.89×** |         304 |
| `q5`    |      5 |            403.1 (402.3–409.3) |           369.6 (367.9–375.0) |           1.09× |         313 |
| `q6`    |      1 |            332.2 (329.9–332.7) |           199.1 (196.5–199.5) |           1.67× |         240 |
| `q7`    |      4 |            362.6 (360.1–365.1) |           401.4 (397.2–404.1) |       **0.90×** |         313 |
| `q8`    |      2 |            438.0 (435.4–441.3) |           446.7 (446.1–447.1) |       **0.98×** |         322 |
| `q9`    |    175 |            830.6 (817.3–834.3) |           745.7 (742.4–752.6) |           1.11× |         346 |
| `q10`   |     20 |            472.6 (466.8–473.6) |           440.3 (436.9–451.7) |           1.07× |         311 |
| `q11`   |  4,606 |             64.0 (60.5–64.5)   |            91.6 (88.1–91.7)   |       **0.70×** |          34 |
| `q12`   |      2 |            191.9 (191.3–192.7) |           210.4 (210.0–211.6) |       **0.91×** |         304 |
| `q13`   |     42 |            338.2 (337.7–346.2) |           508.1 (502.9–513.0) |       **0.67×** |          70 |
| `q14`   |      1 |            271.0 (265.3–308.7) |           321.5 (321.3–342.1) |       **0.84×** |         248 |
| `q15`   |      1 |            346.1 (340.1–346.4) |           259.5 (259.3–261.9) |           1.33× |         241 |
| `q16`   | 27,724 |            120.8 (119.2–121.5) |           133.6 (132.9–136.1) |       **0.90×** |          41 |
| `q17`   |      1 |            381.1 (373.5–384.3) |           392.5 (391.6–395.8) |       **0.97×** |         488 |
| `q18`   |    100 |            562.2 (559.1–565.9) |           457.7 (442.1–459.6) |           1.23× |         547 |
| `q19`   |      1 |            350.8 (350.7–358.7) |           321.9 (321.5–322.3) |           1.09× |         248 |
| `q20`   |    901 |            273.9 (273.4–274.5) |           289.9 (282.5–291.9) |       **0.94×** |         282 |
| `q21`   |    100 |            710.2 (698.7–721.5) |           710.3 (708.6–710.6) |       **1.00×** |         786 |
| `q22`   |      7 |            115.0 (110.8–117.4) |           139.0 (137.8–140.0) |       **0.83×** |          76 |
| **GM**  | 22/22  |                   299.2 ms     |                    297.5 ms   |          1.006× |           — |
| **Sum** | 22/22  |                   7,780.9 ms   |                  7,532.7 ms   |          1.033× |           — |

## 3. TPC-DS SF=10 Paired Before/After Verification (`1663c620e` vs. `92a4f5ac0`)

Paired interleaved `morsel_pushdown` (`morsel_mode=required`, 8 pinned cores via
`taskset -c 0-7`, `1` warmup/parity verification + `3` interleaved repeats per
query) on the 8 guarded queries (`q4`, `q11`, `q74`, `q24`, `q59`, `q61`, `q64`,
`q95`) and all 7 CSE-active TPC-DS queries (`q1`, `q30`, `q65`, `q81`, `q83`,
`q88`, `q90`). All 15 queries produced exact row-for-row output parity between
base and after.

### 3a. Guarded Queries (No Large/Weakly-Filtered/High-Fanout Materialization)

| Query | Rows | Base `1663c620e` ms (min–max) | After `92a4f5ac0` ms (min–max) |  Gain | RGs Claimed (B→A) |  Scanned MB (B→A) |
| ----- | ---: | ----------------------------: | -----------------------------: | ----: | ----------------: | ----------------: |
| `q4`  |  100 |     3,515.1 (3,507.3–3,540.5) |      3,533.0 (3,517.8–3,563.3) | 0.99× |           89 → 89 | 4,893.5 → 4,893.5 |
| `q11` |  100 |     1,655.8 (1,641.4–1,662.4) |      1,682.9 (1,661.0–1,684.8) | 0.98× |           78 → 78 | 2,465.2 → 2,465.2 |
| `q74` |  100 |     1,031.5 (1,025.8–1,039.8) |      1,044.4 (1,039.3–1,044.9) | 0.99× |           78 → 78 | 1,284.6 → 1,284.6 |
| `q24` |    7 |           906.4 (895.7–906.8) |            901.5 (901.0–908.6) | 1.01× |           70 → 70 | 1,279.4 → 1,279.4 |
| `q59` |  100 |           697.2 (677.0–699.7) |            669.1 (647.0–672.9) | 1.04× |           62 → 62 |     929.1 → 929.1 |
| `q61` |    1 |           610.9 (610.0–623.2) |            618.9 (612.5–625.5) | 0.99× |           67 → 67 | 1,188.8 → 1,188.8 |
| `q64` |   33 |     2,775.9 (2,772.4–2,783.2) |      2,750.1 (2,746.4–2,804.2) | 1.01× |         128 → 128 | 3,739.9 → 3,739.9 |
| `q95` |    1 |           630.6 (616.7–633.5) |            627.7 (599.2–654.7) | 1.00× |           39 → 39 |     278.7 → 278.7 |

### 3c. Bounded-Pool Non-Regression Check (`1663c620e` vs. `b9e839185`, 3 Interleaved Repeats)

| Query | Memory Limit | Base `1663c620e` ms (min–max) | Base Spills | After `b9e839185` ms (min–max) | After Spills |      Gain |
| ----- | -----------: | ----------------------------: | ----------: | -----------------------------: | -----------: | --------: |
| `q65` |    `256 MiB` |     1,192.3 (1,171.5–1,207.1) |           0 |        **726.2** (726.1–739.5) |            0 | **1.64×** |
| `q65` |    `512 MiB` |     1,181.5 (1,174.0–1,190.7) |           0 |        **716.4** (687.2–719.5) |            0 | **1.65×** |
| `q78` |   `1024 MiB` |     2,453.4 (2,431.5–2,509.2) |           0 |      2,440.0 (2,433.8–2,481.0) |            0 |     1.01× |
| `q11` |   `3072 MiB` |     1,666.0 (1,622.8–1,698.7) |           0 |      1,649.6 (1,642.0–1,723.8) |            0 |     1.01× |

Additionally verified at `8b8b59a17` under the default unbounded memory pool
that TPC-H `q15`/`q11` and all 7 CSE-active TPC-DS queries (`q1`, `q30`, `q65`,
`q81`, `q83`, `q88`, `q90`) execute with **`0` spills** and unchanged RGs.

### 3b. All 7 CSE-Active TPC-DS SF=10 Queries

| Query   | Rows | Base `1663c620e` ms (min–max) | After `92a4f5ac0` ms (min–max) |      Gain | RGs Claimed (B→A) | Scanned MB (B→A) |
| ------- | ---: | ----------------------------: | -----------------------------: | --------: | ----------------: | ---------------: |
| `q1`    |  100 |           305.0 (301.9–306.2) |        **183.5** (182.5–186.6) | **1.66×** |            10 → 6 |     161.9 → 88.1 |
| `q30`   |  100 |           302.3 (300.2–306.3) |        **213.4** (203.4–214.1) | **1.42×** |             8 → 5 |      93.6 → 67.0 |
| `q65`   |  100 |     1,126.5 (1,113.3–1,145.3) |        **670.6** (656.8–676.4) | **1.68×** |           60 → 31 |  1,110.6 → 562.7 |
| `q81`   |  100 |           293.7 (290.1–296.8) |        **241.5** (238.5–243.1) | **1.22×** |             8 → 5 |      71.6 → 48.5 |
| `q83`   |  100 |           148.5 (147.1–153.4) |            149.5 (147.4–154.5) |     0.99× |           17 → 13 |      34.3 → 32.6 |
| `q88`   |    1 |     1,349.7 (1,342.0–1,367.0) |        **282.3** (279.0–283.5) | **4.78×** |          248 → 45 |     343.3 → 48.1 |
| `q90`   |    1 |           131.0 (129.3–132.5) |         **72.7** (72.4–73.1)   | **1.80×** |           20 → 12 |      29.9 → 15.7 |
| **Sum** |   7Q |                    3,656.7 ms |                 **1,813.5 ms** | **2.02×** |         371 → 117 |  1,845.2 → 862.7 |

## Reproduction Commands

```bash
work="$HOME/.cache/issue228"
py="$HOME/.cache/issue193/venv/bin/python"
data_dir="$HOME/.cache/issue193/tpch_sf5"

# 1. Run 21/21 SF=0.01 parity/plan/spill harness unittests
MORSEL_TPCH_RUNNER="$work/morsel_tpch_runner_final_r6" \
  MORSEL_BENCH_REVISION="92a4f5ac0" \
  "$py" -B -m unittest discover -s benchmarks/morsel_tpch -v

# 2. Paired before/after TPC-H SF=5 focus benchmark (q15, q11, q2, q17, q20)
taskset -c 0-7 "$py" -B benchmarks/morsel_tpch/harness.py bench \
  "$data_dir" --runner "$work/morsel_tpch_runner_base" \
  --revision 1663c620eede06cfde33ebb0fa1beeef0868b714 \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  --queries q15,q11,q2,q17,q20 --morsel-arms morsel_pushdown,duckdb_default \
  > "$work/r6_paired_before_5q.jsonl"

taskset -c 0-7 "$py" -B benchmarks/morsel_tpch/harness.py bench \
  "$data_dir" --runner "$work/morsel_tpch_runner_final_r6" \
  --revision 92a4f5ac0 \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  --queries q15,q11,q2,q17,q20 --morsel-arms morsel_pushdown,duckdb_default \
  > "$work/r6_paired_after_5q.jsonl"

# 3. Full 22/22 TPC-H SF=5 parity & non-regression check
taskset -c 0-7 "$py" -B benchmarks/morsel_tpch/harness.py bench \
  "$data_dir" --runner "$work/morsel_tpch_runner_final_r6" \
  --revision 92a4f5ac0 \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 3 \
  --queries all --morsel-arms morsel_pushdown,duckdb_default \
  > "$work/r6_22q_after.jsonl"
```
