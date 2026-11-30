<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Morsel TPC-DS Full 99/99 SF=1 4-Way Scorecard (#249)

This scorecard runs the complete **99 / 99 TPC-DS SF=1 4-way Parquet benchmark**
(**Morsel DataFusion `morsel_pushdown`** under `morsel_mode=required`, **Stock
DataFusion `stock_default` & `stock_pushdown`**, **DuckDB `2.0.1`**, and
**ClickHouse `26.11.1.833`**) on quiet `rob-tandy-dduck2` under the exact
`#231` protocol (8 pinned cores via `taskset -c 0-7`, 100% `mincore` warm
cache, 1 warmup + 5 counterbalanced repeats). The initial **62 / 99** `#231`
baseline in [README.md](README.md) is preserved intact.

All **37** previously rejected queries from `#231` now plan and execute
natively in `MorselExec` after four operator milestones merged onto
`morsel-execution`:

- **Step 1 (`#245`, [step1_union.md](step1_union.md)):** Native `UNION` /
  `UNION ALL` / set operations (`62 → 72/99`, `+10`)
- **Step 2 (`#246`, [step2_mark_stddev.md](step2_mark_stddev.md)):** Native
  `LeftMark`/`RightMark` joins and `STDDEV`/`VARIANCE` aggregates
  (`72 → 77/99`, `+5`)
- **Step 3 (`#247`, [step3_rollup.md](step3_rollup.md)):** Native `ROLLUP` /
  `CUBE` / `GROUPING SETS` / `GROUPING()` (`77 → 84/99`, `+7`)
- **Step 4 (`#248`, [step4_window.md](step4_window.md)):** Native parallel
  radix-partitioned `Window` (`84 → 99/99`, `+15`)

## Executive Summary

- **100% native admission, 100% strict Stock parity, 100% `mincore`, zero
  spills:** **`99 / 99`** TPC-DS queries plan and execute natively under
  `morsel_mode=required` (`0` rejections, `0` fallbacks) with **`99 / 99`**
  strict lossless Arrow IPC parity against Stock DataFusion (`stock_default`
  and `stock_pushdown`), **`96 / 99`** exact parity against DuckDB `2.0.1`
  (plus the 3 documented `INT / INT` division queries `q21`, `q78`, `q83`
  matching Stock identically), and **`85 / 99`** ClickHouse-compatible queries
  (`14` documented dialect incompatibilities; `78 / 85` exact parity + `7`
  documented ClickHouse semantic differences). All **`4,810 / 4,810`**
  pre/post-trial `mincore` checks across **`2,405`** measured trials confirmed
  **100%** 4 KiB page residency (`0` drops), with **`0`** spills across all
  `495` measured Morsel trials.
- **Full 99 / 99 Suite (all queries, incl. 18 degenerate SF=1 queries):**
  **`morsel_pushdown`** achieves **`77.4 ms`** GeoMean (**`11,836.2 ms`** Sum),
  beating **`stock_default`** (`98.0 ms` GM / `17,731.1 ms` Sum — **`0.79×`** /
  **`1.27×` faster** GM, **`1.50×` faster** Sum, winning **`80 / 99`** queries)
  and **`stock_pushdown`** (`87.0 ms` GM / `13,336.3 ms` Sum — **`0.89×`** /
  **`1.12×` faster** GM, **`1.13×` faster** Sum, winning **`74 / 99`** queries),
  while matching **DuckDB `2.0.1`** within **`1.9%`** on GeoMean (`76.0 ms` GM
  / `9,810.7 ms` Sum — **`1.02×`** GM, **`1.21×`** Sum, winning **`37 / 99`**
  queries plus 1 `0.1 ms` tie on `q03`).
- **Non-Degenerate SF=1 Subset (81 / 99 queries with meaningful non-empty SF=1
  results):** **`morsel_pushdown`** achieves **`90.0 ms`** GeoMean
  (**`10,297.5 ms`** Sum), beating **`stock_default`** (`110.9 ms` GM /
  `15,086.6 ms` Sum — **`0.81×`** / **`1.23×` faster** GM, **`1.47×` faster**
  Sum, winning **`63 / 81`**) and **`stock_pushdown`** (`100.5 ms` GM /
  `11,529.7 ms` Sum — **`0.90×`** / **`1.12×` faster** GM, **`1.12×` faster**
  Sum, winning **`60 / 81`**), and narrowing the gap to **DuckDB `2.0.1`**
  (`78.7 ms` GM / `7,835.9 ms` Sum) to **`1.14×`** GeoMean (vs. **`1.20×`** on
  the 47-query `#231` baseline; note that on those 47 queries roughly half of
  the `1.20× → 1.14×` shift reflects a `+3.0%` DuckDB baseline drift, see
  Stability section below) and **`1.31×`** Sum (winning **`22 / 81`** queries
  plus 1 `0.1 ms` tie on `q03`).
- **ClickHouse-Compatible Subsets (85 / 99 all, 70 / 99 non-degenerate):**
  **`morsel_pushdown`** beats **ClickHouse `26.11.1.833`** by **`2.35×`** on
  all 85 compatible queries (`79.2 ms` vs. `185.9 ms` GM = **`0.43×`**;
  `10,540.4 ms` vs. `21,434.0 ms` Sum = **`0.49×`**, winning **`83 / 85`**) and
  by **`2.21×`** on the 70 non-degenerate compatible queries (`90.8 ms` vs.
  `200.2 ms` GM = **`0.45×`**; `9,118.3 ms` vs. `18,260.0 ms` Sum =
  **`0.50×`**, winning **`68 / 70`**). ClickHouse outperforms Morsel on only 2
  of 85 queries (`q22` and `q28`).
- **CPU, scan, and planning efficiency (99 / 99):** Across all 99 queries,
  `morsel_pushdown` cuts total Exec CPU to **`52.21 s`** vs. `stock_default`
  `91.80 s` (**`1.76×`** less CPU), `stock_pushdown` `57.70 s` (**`1.11×`**
  less), and DuckDB `46.41 s`; reduces total Parquet `bytes_scanned` to
  **`3,109.9 MB`** (vs. `3,536.5 MB` `stock_default` / `3,236.2 MB`
  `stock_pushdown`); and reduces total planning time to **`1,599.6 ms`** (vs.
  `2,103.1 ms` `stock_default` / `2,048.2 ms` `stock_pushdown`).

### Subset GeoMean & Sum Summary

| Subset                                               | Queries | `stock_default` GM (Sum) | `stock_pushdown` GM (Sum) | `morsel_pushdown` GM (Sum) | `duckdb_default` GM (Sum) | `clickhouse_default` GM (Sum) | Morsel / Stock(def) | Morsel / Stock(pd) | Morsel / DuckDB | Morsel / ClickHouse |
| ---------------------------------------------------- | ------: | -----------------------: | ------------------------: | -------------------------: | ------------------------: | ----------------------------: | ------------------: | -----------------: | --------------: | ------------------: |
| **Full TPC-DS suite**                                |  **99** |    98.0 ms (17,731.1 ms) |     87.0 ms (13,336.3 ms) |  **77.4 ms (11,836.2 ms)** |      76.0 ms (9,810.7 ms) |                             — |   **0.79×** (0.67×) |  **0.89×** (0.89×) |   1.02× (1.21×) |                   — |
| **Non-degenerate SF=1 subset**                       |  **81** |   110.9 ms (15,086.6 ms) |    100.5 ms (11,529.7 ms) |  **90.0 ms (10,297.5 ms)** |      78.7 ms (7,835.9 ms) |                             — |   **0.81×** (0.68×) |  **0.90×** (0.89×) |   1.14× (1.31×) |                   — |
| **All ClickHouse-compatible**                        |  **85** |   100.7 ms (16,126.3 ms) |     88.5 ms (11,815.0 ms) |  **79.2 ms (10,540.4 ms)** |      77.2 ms (8,738.9 ms) |        185.9 ms (21,434.0 ms) |   **0.79×** (0.65×) |  **0.89×** (0.89×) |   1.03× (1.21×) |   **0.43×** (0.49×) |
| **Non-degenerate ∩ ClickHouse-compatible**           |  **70** |   112.3 ms (13,649.2 ms) |    101.7 ms (10,196.5 ms) |   **90.8 ms (9,118.3 ms)** |      79.9 ms (6,956.8 ms) |        200.2 ms (18,260.0 ms) |   **0.81×** (0.67×) |  **0.89×** (0.89×) |   1.14× (1.31×) |   **0.45×** (0.50×) |
| _Degenerate SF=1 subset (12 short-circuit + 6 scan)_ |  **18** |     56.3 ms (2,644.5 ms) |      45.3 ms (1,806.5 ms) |   **39.2 ms (1,538.7 ms)** |      64.8 ms (1,974.9 ms) |                             — |   **0.70×** (0.58×) |  **0.86×** (0.85×) |   0.61× (0.78×) |                   — |

_(Ratio cells report `GeoMean ratio (Sum ratio)`; values `< 1.00×` mean Morsel
is faster.)_

### Head-to-Head Query Win Counts

Win counts use exact sub-millisecond median comparison (`morsel_pushdown <
competitor`). Two queries tie at `0.1 ms` display rounding while differing by
`< 0.005 ms`: `q46` (`morsel_pushdown` `34.300 ms` vs. `stock_default`
`34.295 ms`) and `q03` (`morsel_pushdown` `23.766 ms` vs. `duckdb_default`
`23.764 ms`).

| Subset                                     | Queries | Morsel beats `stock_default` | Morsel beats `stock_pushdown` | Morsel beats `duckdb_default` | Morsel beats `clickhouse_default` | Outright #1 (all arms)                                  | Outright #1 (4-way, excl. `stock_default`) |
| ------------------------------------------ | ------: | ---------------------------: | ----------------------------: | ----------------------------: | --------------------------------: | ------------------------------------------------------- | ------------------------------------------ |
| **Full TPC-DS suite**                      |  **99** |          **80 / 99** (80.8%) |           **74 / 99** (74.7%) |               37 / 99 (37.4%) |                                 — | Morsel **32**, DuckDB 52, Stock-PD 8, Stock-Def 7       | Morsel **35**, DuckDB 56, Stock-PD 8       |
| **Non-degenerate SF=1 subset**             |  **81** |          **63 / 81** (77.8%) |           **60 / 81** (74.1%) |               22 / 81 (27.2%) |                                 — | Morsel **19**, DuckDB 50, Stock-PD 6, Stock-Def 6       | Morsel **21**, DuckDB 54, Stock-PD 6       |
| **All ClickHouse-compatible**              |  **85** |          **67 / 85** (78.8%) |           **62 / 85** (72.9%) |               30 / 85 (35.3%) |               **83 / 85** (97.6%) | Morsel **25**, DuckDB 46, Stock-PD 7, Stock-Def 7, CH 0 | Morsel **28**, DuckDB 50, Stock-PD 7, CH 0 |
| **Non-degenerate ∩ ClickHouse-compatible** |  **70** |          **53 / 70** (75.7%) |           **51 / 70** (72.9%) |               18 / 70 (25.7%) |               **68 / 70** (97.1%) | Morsel **15**, DuckDB 44, Stock-PD 5, Stock-Def 6, CH 0 | Morsel **17**, DuckDB 48, Stock-PD 5, CH 0 |

### Exec-Only vs. Register & Plan Breakdown (DataFusion & ClickHouse)

| Subset                      | Arm                   | Register Sum |   Plan Sum | Exec GeoMean |    Exec Sum | Total Exec CPU | Parquet `bytes_scanned` |
| --------------------------- | --------------------- | -----------: | ---------: | -----------: | ----------: | -------------: | ----------------------: |
| Full 99/99                  | `stock_default`       |     797.5 ms | 2,103.1 ms |      58.8 ms | 14,822.7 ms |        91.80 s |              3,536.5 MB |
| Full 99/99                  | `stock_pushdown`      |     797.1 ms | 2,048.2 ms |      49.5 ms | 10,483.7 ms |        57.70 s |              3,236.2 MB |
| Full 99/99                  | **`morsel_pushdown`** |     796.6 ms | 1,599.6 ms |      40.9 ms |  9,429.6 ms |        52.21 s |              3,109.9 MB |
| Non-degenerate 81/99        | `stock_default`       |     657.3 ms | 1,733.3 ms |      78.5 ms | 12,689.6 ms |        78.44 s |              3,037.9 MB |
| Non-degenerate 81/99        | `stock_pushdown`      |     656.3 ms | 1,685.7 ms |      68.7 ms |  9,182.5 ms |        50.00 s |              2,944.9 MB |
| Non-degenerate 81/99        | **`morsel_pushdown`** |     655.8 ms | 1,309.0 ms |      61.8 ms |  8,323.0 ms |        46.27 s |              2,793.7 MB |
| ClickHouse-compatible 85/99 | `stock_default`       |     691.9 ms | 1,770.8 ms |      61.6 ms | 13,655.7 ms |        84.59 s |              3,193.7 MB |
| ClickHouse-compatible 85/99 | `stock_pushdown`      |     691.0 ms | 1,721.9 ms |      51.2 ms |  9,395.3 ms |        51.31 s |              2,901.1 MB |
| ClickHouse-compatible 85/99 | **`morsel_pushdown`** |     690.0 ms | 1,375.8 ms |      43.1 ms |  8,467.1 ms |        46.81 s |              2,801.3 MB |
| ClickHouse-compatible 85/99 | `clickhouse_default`  |   1,461.0 ms |          — |     166.1 ms | 19,970.0 ms |              — |                       — |

## Unlock Cohort Breakdown & Progression from `#231` (62/99 → 99/99)

Every unlock wave beats both Stock DataFusion arms on GeoMean and Sum while
maintaining consistent `1.06–1.14×` proximity to DuckDB `2.0.1` and
`2.00–2.44×` leads over ClickHouse:

| Cohort                                      | Queries | `stock_default` GM (Sum) | `stock_pushdown` GM (Sum) | `morsel_pushdown` GM (Sum) | `duckdb_default` GM (Sum) | Morsel / Stock(def) (Wins) | Morsel / Stock(pd) (Wins) | Morsel / DuckDB (Wins) | Morsel / CH (Wins) |
| ------------------------------------------- | ------: | -----------------------: | ------------------------: | -------------------------: | ------------------------: | -------------------------: | ------------------------: | ---------------------: | -----------------: |
| Original admitted (`#231`)                  |      62 |    87.8 ms (11,160.2 ms) |      77.3 ms (7,415.0 ms) |   **68.2 ms (6,755.9 ms)** |      70.1 ms (5,306.3 ms) |          **0.78×** (49/62) |         **0.88×** (49/62) |          0.97× (26/62) |  **0.41×** (51/52) |
| Original non-degenerate (`#231`)            |      47 |    107.3 ms (9,873.2 ms) |      96.8 ms (6,607.1 ms) |   **85.7 ms (6,005.4 ms)** |      75.3 ms (4,362.7 ms) |          **0.80×** (35/47) |         **0.89×** (37/47) |          1.14× (14/47) |  **0.45×** (39/40) |
| Step 1: `UNION` / set ops (`#245`)          |      10 |    150.8 ms (2,360.8 ms) |     128.9 ms (1,909.5 ms) |  **123.4 ms (1,687.8 ms)** |     116.3 ms (1,780.9 ms) |           **0.82×** (9/10) |          **0.96×** (4/10) |           1.06× (3/10) |    **0.50×** (8/8) |
| Step 2: `LeftMark` + `stddev` (`#246`)      |       5 |      119.1 ms (658.9 ms) |       114.4 ms (636.0 ms) |    **100.5 ms (535.6 ms)** |        93.6 ms (488.3 ms) |            **0.84×** (3/5) |           **0.88×** (4/5) |            1.07× (3/5) |    **0.41×** (5/5) |
| Step 3: `ROLLUP` / `GROUPING SETS` (`#247`) |       7 |    178.8 ms (1,790.8 ms) |     152.2 ms (1,641.7 ms) |  **136.0 ms (1,306.8 ms)** |     119.6 ms (1,081.0 ms) |            **0.76×** (6/7) |           **0.89×** (5/7) |            1.14× (2/7) |    **0.45×** (6/7) |
| Step 4: Parallel `Window` (`#248`)          |      15 |     82.0 ms (1,760.4 ms) |      76.6 ms (1,734.0 ms) |   **67.4 ms (1,550.2 ms)** |      60.1 ms (1,154.3 ms) |          **0.82×** (13/15) |         **0.88×** (12/15) |           1.12× (3/15) |  **0.44×** (13/13) |
| **All 37 newly unlocked (`#245`–`#248`)**   |      37 |    117.8 ms (6,570.9 ms) |     106.0 ms (5,921.3 ms) |   **95.7 ms (5,080.3 ms)** |      86.9 ms (4,504.4 ms) |          **0.81×** (31/37) |         **0.90×** (25/37) |          1.10× (11/37) |  **0.45×** (32/33) |
| **34 newly unlocked non-degenerate**        |      34 |    116.1 ms (5,213.5 ms) |     106.0 ms (4,922.7 ms) |   **96.3 ms (4,292.1 ms)** |      83.6 ms (3,473.2 ms) |          **0.83×** (28/34) |         **0.91×** (23/34) |           1.15× (8/34) |  **0.46×** (29/30) |

### Stability, Drift, and Deltas vs. the `#231` Baseline (Original 47 Non-Degenerate Queries)

On the original 47 non-degenerate admitted queries from [README.md](README.md),
unchanged baseline Sums were flat within `1.2%` while GeoMeans shifted upward
by `1.8%–3.0%` between `#231` and `#249`:

- `stock_default`: `105.4 → 107.3 ms` GM (`+1.8%`) / `9,875.8 → 9,873.2 ms` Sum
  (`1.000×`)
- `stock_pushdown`: `95.1 → 96.8 ms` GM (`+1.8%`) / `6,613.9 → 6,607.1 ms` Sum
  (`0.999×`)
- `duckdb_default`: `73.1 → 75.3 ms` GM (`+3.0%`) / `4,312.7 → 4,362.7 ms` Sum
  (`1.012×`)
- `morsel_pushdown`: **`87.8 → 85.7 ms`** GM (`−2.4%`) / **`6,170.0 → 6,005.4
ms`** Sum (`−164.6 ms`, `−2.7%`)

Roughly half of the `1.20× → 1.14×` Morsel-vs-DuckDB GeoMean narrowing on these
47 queries comes from that `+3.0%` DuckDB baseline drift: comparing `#249`'s
Morsel GeoMean (`85.7 ms`) against `#231`'s DuckDB baseline (`73.1 ms`) yields
**`1.17×`**.

Notable Morsel improvements since `#231`:

- **`q88` (`227.7 → 80.5 ms`, `2.83×` faster):** Stage CSE
  (`Stage cse_0 (shared, consumers=8)`) now shares the
  `store_sales ⋈ household_demographics` probe across all 8 time-bucket
  consumer stages (each consumer still builds its own `time_dim` and `store`
  hash tables), turning `q88` into a **`3.20×` win over DuckDB (`257.8 ms`)**
  and **`2.86×` win over `stock_pushdown` (`230.5 ms`)**.
- **`q65` (`105.3 → 65.7 ms`, `1.60×` faster):** Now beats DuckDB (`80.2 ms`,
  `0.82×`) and `stock_pushdown` (`159.5 ms`, `2.43×` faster).
- **`q04` (`833.0 → 785.6 ms`, `−47.5 ms`)** and **`q09` (`286.5 → 249.6 ms`,
  `−36.9 ms`)**.

Notable Morsel regressions since `#231` (exceeding `stock_pushdown` movement):

- **`q11` (`396.2 → 437.9 ms`, `+41.7 ms` / `+10.5%`):** `stock_pushdown` moved
  `402.3 → 424.4 ms` (`+5.5%`).
- **`q74` (`247.4 → 273.2 ms`, `+25.9 ms` / `+10.5%`):** `stock_pushdown` moved
  `272.4 → 275.3 ms` (`+1.0%`).
- **`q84` (`95.9 → 102.8 ms`, `+6.9 ms` / `+7.2%`):** `stock_pushdown` moved
  `47.8 → 48.6 ms` (`+1.6%`).

### Standout Morsel Wins (Non-Degenerate 81 Queries)

- **vs. `stock_default`:** `q72` (**`16.36×`** faster: `190.3` vs. `3,114.2 ms`),
  `q88` (**`2.63×`**: `80.5` vs. `211.9 ms`), `q78` (**`2.57×`**: `262.1` vs.
  `674.0 ms`), `q07` (**`1.72×`**: `75.7` vs. `130.6 ms`), `q40` (**`1.68×`**),
  `q65` (**`1.68×`**), `q03` (**`1.66×`**), `q27` (**`1.64×`**), `q80`
  (**`1.62×`**), `q98` (**`1.56×`**), `q14` (**`1.56×`**: `443.8` vs.
  `691.2 ms`), `q47` (**`1.52×`**: `223.0` vs. `339.8 ms`).
- **vs. `stock_pushdown`:** `q88` (**`2.86×`** faster: `80.5` vs. `230.5 ms`),
  `q78` (**`2.50×`**: `262.1` vs. `654.8 ms`), `q65` (**`2.43×`**: `65.7` vs.
  `159.5 ms`), `q47` (**`1.60×`**: `223.0` vs. `357.8 ms`), `q59` (**`1.58×`**),
  `q14` (**`1.57×`**: `443.8` vs. `699.0 ms`), `q02` (**`1.48×`**), `q22`
  (**`1.39×`**: `272.7` vs. `378.7 ms`), `q57` (**`1.36×`**: `128.6` vs.
  `175.5 ms`), `q27` (**`1.31×`**), `q07` (**`1.29×`**), `q72` (**`1.28×`**).
- **vs. DuckDB `2.0.1`:** `q88` (**`3.20×`** faster: `80.5` vs. `257.8 ms`),
  `q27` (**`2.57×`**: `17.0` vs. `43.5 ms`), `q36` (**`2.16×`**: `16.5` vs.
  `35.6 ms`), `q07` (**`1.45×`**: `75.7` vs. `110.1 ms`), `q26` (**`1.45×`**:
  `58.3` vs. `84.4 ms`), `q90` (**`1.41×`**), `q94` (**`1.33×`**), `q65`
  (**`1.22×`**), `q45` (**`1.22×`**), `q15` (**`1.20×`**), `q30` (**`1.18×`**),
  `q92` (**`1.18×`**), `q83` (**`1.16×`**), `q32` (**`1.15×`**), `q06`
  (**`1.07×`**), `q14` (**`1.05×`**: `443.8` vs. `467.9 ms`), `q10`
  (**`1.05×`**).

## Degenerate SF=1 Query Caveat (18 / 99 Queries)

As documented in [README.md](README.md), **18 of the 99** TPC-DS queries return
degenerate results on SF=1 `dsdgen` data because DataFusion's checked-in TPC-DS
query literals target non-SF=1 parameter seeds (e.g., `s_state = 'SD'` or
`s_gmt_offset = -6`, whereas all 12 SF=1 `store` rows are in `Williamson
County, TN` with `s_gmt_offset = -5`):

- **15 queries return `0` rows:** `q01`, `q08`, `q24`, `q25`, `q29`, `q34`,
  `q37`, `q41`, `q43`, `q44`, `q46`, `q54`, `q58`, `q68`, `q73`.
- **3 queries return a single all-0/NULL aggregate row:** `q16`
  (`[0, NULL, NULL]`), `q23` (two statements: statement 0 returns `[NULL]`,
  statement 1 returns `0` rows), and `q61` (`[NULL, NULL, NULL]`).

Across those 18 queries, execution splits into two regimes:

- **12 empty-build short-circuit queries (`join_empty_build_short_circuits > 0`):**
  `q01`, `q08`, `q16`, `q34`, `q37`, `q43`, `q44`, `q46`, `q54`, `q61`, `q68`,
  `q73` — Morsel finishes **`1.12–3.79×` faster** than DuckDB.
- **6 full-scan queries (`join_empty_build_short_circuits == 0`):** `q23`
  (`350` morsels claimed: `707.6 ms` vs. DuckDB `921.0 ms` [`0.77×`] and
  `stock_pushdown` `915.0 ms` [`0.77×`]), `q24` (`168` morsels: `198.4` vs.
  `152.3 ms` [`1.30×`]), `q25` (`59` morsels: `106.5` vs. `78.2 ms` [`1.36×`]),
  `q29` (`58` morsels: `121.5` vs. `80.3 ms` [`1.51×`]), `q41` (`2` morsels:
  `25.8` vs. `30.0 ms` [`0.86×`]), and `q58` (`77` morsels: `82.5` vs.
  `94.6 ms` [`0.87×`]).

Reporting both the **full 99-query** scorecard and the **81-query
non-degenerate** scorecard ensures empty-build short-circuits never mask real
execution gaps.

## Environment, Controls, and Reproduction

- **Host:** `rob-tandy-dduck2`, Ubuntu 24.04.5 LTS, Linux `7.0.0-1012-aws`, 16
  ARM Neoverse-N1 vCPUs (1 thread/core, single NUMA node, 32 MiB L3), 61 GiB
  RAM.
- **CPU pinning and threads:** `taskset -c 0-7` (8 dedicated logical CPUs),
  `--threads 8`, batch size `8,192`.
- **Run window and host idle verification:** `2026-11-30T05:05:56Z` to
  `2026-11-30T05:27:08Z` (`21m 12s`). `vmstat -y 1 3` showed **`90–93%` idle**
  (`r=1–2`) immediately before launch and **`96–99%` idle** (`r=0`) immediately
  after completion.
- **Repeatability:** Across all `481` query-arms (`2,405` measured trials), the
  median middle-3 spread across the 5 repeats was **`2.17%`** (p90 **`5.50%`**):
  `stock_default` `2.09%` (p90 `6.06%`), `stock_pushdown` `1.79%` (p90 `3.99%`),
  `morsel_pushdown` **`1.97%`** (p90 **`4.16%`**), `duckdb_default` `3.38%`
  (p90 `7.02%`), `clickhouse_default` `2.54%` (p90 `5.56%`).
- **Build and versions:**
  - DataFusion revision: `b58cb57390c5de9c3e96a23a1e0be1d5e586b0ba`
    (`release-nonlto`, `-p datafusion --features math_expressions`)
  - Rust `1.99.1` (`58cf8f9c3`, `aarch64-unknown-linux-gnu`), Cargo `1.99.1`
  - DuckDB `2.0.1`, ClickHouse `26.11.1.833` (official static `aarch64` build),
    Python `3.12.10`, PyArrow `26.0.1`, NumPy `2.5.5`
- **Dataset:** Identical deterministic SF=1 Parquet files from
  [README.md](README.md) (`24` tables, `98` files, `206` row groups,
  `19,557,375` rows, `458,185,563` bytes, `--row-group-size 131072`).
- **Page-cache verification:** **`4,810 / 4,810`** pre/post-trial `mincore`
  checks across all `2,405` measured trials reported **100%** 4 KiB page
  residency (`0` residency drops).

### Exact Reproduction Commands

Self-contained reproduction using the same `$HOME/.cache/morsel-tpcds` layout
as [README.md](README.md) (existing cached ClickHouse binaries, pinned venvs,
and deterministic SF=1 Parquet directories can be reused in place):

```bash
set -euo pipefail
b=benchmarks/morsel_tpcds
work="$HOME/.cache/morsel-tpcds"
mkdir -p "$work"
rev=$(git rev-parse HEAD)

# 1. Reuse an existing ClickHouse static binary or install outside Git
ch_bin="$HOME/.local/bin/clickhouse"
if [ ! -x "$ch_bin" ] && [ -x "$HOME/.cache/clickhouse/clickhouse" ]; then
  ch_bin="$HOME/.cache/clickhouse/clickhouse"
fi
if [ ! -x "$ch_bin" ]; then
  mkdir -p "$HOME/.local/bin"
  (cd "$HOME/.local/bin" && curl -fsSL https://clickhouse.com/ | sh)
  ch_bin="$HOME/.local/bin/clickhouse"
fi

# 2. Build detached release-nonlto runner (zero workspace edits)
git worktree add --detach "$work/pinned" "$rev"
mkdir -p "$work/pinned/datafusion/core/examples"
cp "$b/tpcds_runner.rs" \
  "$work/pinned/datafusion/core/examples/morsel_tpcds_runner.rs"
(
  cd "$work/pinned"
  MORSEL_BENCH_REVISION="$rev" CARGO_TARGET_DIR="$work/target" \
    RUSTC_WRAPPER=sccache \
    cargo build --locked --profile release-nonlto -j 10 \
      -p datafusion --features math_expressions \
      --example morsel_tpcds_runner
)
runner="$work/target/release-nonlto/examples/morsel_tpcds_runner"

# 3. Create the pinned Python environment (matches README.md Step 3)
uv venv --python 3.12.10 "$work/venv"
uv pip install --python "$work/venv/bin/python" -r "$b/requirements.txt"
py="$work/venv/bin/python"

# 4. Verify unittest suite (--sf 0.01)
MORSEL_TPCDS_RUNNER="$runner" MORSEL_BENCH_REVISION="$rev" \
  CLICKHOUSE_BIN="$ch_bin" \
  "$py" -B -m unittest discover -s "$b" -v

# 5. Generate deterministic SF=1 TPC-DS Parquet tables (matches README.md Step 5)
data_dir="$work/tpcds_sf1"
"$py" -B "$b/harness.py" generate "$data_dir" --sf 1 --row-group-size 131072

# 6. Verify 99/99 admission and strict Stock parity at SF=1
"$py" -B "$b/harness.py" audit "$data_dir" \
  --runner "$runner" --threads 8 --timeout 120 --format json \
  > "$work/audit_99_sf1.json"

# 7. Run quiet-host 99/99 SF=1 4-way warm-cache scorecard on 8 pinned cores
vmstat -y 1 3
taskset -c 0-7 "$py" -B "$b/harness.py" bench "$data_dir" \
  --runner "$runner" --revision "$rev" --clickhouse-bin "$ch_bin" \
  --threads 8 --timeout 120 --cache warm --warmups 1 --repeats 5 \
  --queries all > "$work/sf1_99q_warm_4way.jsonl"
vmstat -y 1 3

# 8. Summarize and remove temporary worktree
"$py" -B "$b/harness.py" summarize "$work/sf1_99q_warm_4way.jsonl"
git worktree remove --force "$work/pinned"
```

## Full 99/99 SF=1 4-Way Timings

All 99 queries executed natively in `MorselExec` (`morsel_mode=required`) with
strict Stock parity. Degenerate SF=1 queries are marked with `†`; ClickHouse
cells marked with `*` executed cleanly with a documented ClickHouse semantic
difference vs. DuckDB (see Parity section below). Medians in milliseconds:

| Query                                 | Cohort            |  Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock(def) | Morsel / Stock(pd) | Morsel / DuckDB | Morsel / ClickHouse |
| ------------------------------------- | ----------------- | ----: | -----------------: | ------------------: | -------------------: | ------------------: | ----------------------: | ------------------: | -----------------: | --------------: | ------------------: |
| `q01`†                                | Baseline (#231)   |     0 |               20.4 |                20.2 |                 14.0 |                34.1 |            incompatible |               0.68× |              0.69× |           0.41× |                   — |
| `q02`                                 | Step 1 (Union)    | 2,513 |              122.8 |               127.5 |                 85.9 |                63.3 |                  172.0* |               0.70× |              0.67× |           1.36× |               0.50× |
| `q03`                                 | Baseline (#231)   |    38 |               39.4 |                26.9 |                 23.8 |                23.8 |                    66.0 |               0.60× |              0.88× |           1.00× |               0.36× |
| `q04`                                 | Baseline (#231)   |     8 |              865.1 |               685.4 |                785.6 |               285.3 |                  1110.0 |               0.91× |              1.15× |           2.75× |               0.71× |
| `q05`                                 | Step 3 (Rollup)   |   100 |              153.4 |               123.4 |                131.5 |               122.0 |                   265.0 |               0.86× |              1.07× |           1.08× |               0.50× |
| `q06`                                 | Baseline (#231)   |    41 |               75.8 |                72.0 |                 67.2 |                71.5 |                   145.0 |               0.89× |              0.93× |           0.94× |               0.46× |
| `q07`                                 | Baseline (#231)   |   100 |              130.6 |                98.0 |                 75.7 |               110.1 |                   225.0 |               0.58× |              0.77× |           0.69× |               0.34× |
| `q08`†                                | Baseline (#231)   |     0 |               70.7 |                38.5 |                 38.3 |                67.5 |                   126.0 |               0.54× |              0.99× |           0.57× |               0.30× |
| `q09`                                 | Baseline (#231)   |     1 |              234.2 |               250.4 |                249.6 |               210.4 |                   391.0 |               1.07× |              1.00× |           1.19× |               0.64× |
| `q10`                                 | Step 2 (Mark/Std) |     2 |              100.9 |               126.4 |                106.7 |               112.2 |                   272.0 |               1.06× |              0.84× |           0.95× |               0.39× |
| `q11`                                 | Baseline (#231)   |    88 |              528.6 |               424.4 |                437.9 |               157.3 |                  657.0* |               0.83× |              1.03× |           2.78× |               0.67× |
| `q12`                                 | Step 4 (Window)   |   100 |               44.6 |                35.3 |                 34.2 |                33.2 |                    76.0 |               0.77× |              0.97× |           1.03× |               0.45× |
| `q13`                                 | Baseline (#231)   |     1 |              197.7 |               171.9 |                146.3 |               140.5 |                   247.0 |               0.74× |              0.85× |           1.04× |               0.59× |
| `q14`                                 | Step 3 (Rollup)   |   200 |              691.2 |               699.0 |                443.8 |               467.9 |                  1418.0 |               0.64× |              0.63× |           0.95× |               0.31× |
| `q15`                                 | Baseline (#231)   |   100 |               59.3 |                39.9 |                 45.7 |                54.8 |                    90.0 |               0.77× |              1.14× |           0.83× |               0.51× |
| `q16`†                                | Baseline (#231)   |     1 |               24.0 |                23.9 |                 20.1 |                64.2 |            incompatible |               0.84× |              0.84× |           0.31× |                   — |
| `q17`                                 | Step 2 (Mark/Std) |     1 |              174.2 |               100.4 |                113.1 |                74.0 |                  210.0* |               0.65× |              1.13× |           1.53× |               0.54× |
| `q18`                                 | Step 3 (Rollup)   |   100 |              154.3 |               109.1 |                138.8 |               117.8 |                   265.0 |               0.90× |              1.27× |           1.18× |               0.52× |
| `q19`                                 | Baseline (#231)   |   100 |               79.8 |                68.5 |                 59.0 |                60.2 |                   146.0 |               0.74× |              0.86× |           0.98× |               0.40× |
| `q20`                                 | Step 4 (Window)   |   100 |               50.2 |                40.9 |                 40.4 |                37.7 |                    78.0 |               0.81× |              0.99× |           1.07× |               0.52× |
| `q21`                                 | Baseline (#231)   |   100 |               40.0 |                41.3 |                 29.4 |                26.2 |                   109.0 |               0.73× |              0.71× |           1.12× |               0.27× |
| `q22`                                 | Step 3 (Rollup)   |   100 |              377.2 |               378.7 |                272.7 |                73.9 |                   219.0 |               0.72× |              0.72× |           3.69× |               1.25× |
| `q23`†                                | Step 1 (Union)    |     1 |             1228.7 |               915.0 |                707.6 |               921.0 |                  1322.0 |               0.58× |              0.77× |           0.77× |               0.54× |
| `q24`†                                | Baseline (#231)   |     0 |              452.1 |               187.6 |                198.4 |               152.3 |                   371.0 |               0.44× |              1.06× |           1.30× |               0.53× |
| `q25`†                                | Baseline (#231)   |     0 |              211.1 |                76.9 |                106.5 |                78.2 |                   227.0 |               0.50× |              1.39× |           1.36× |               0.47× |
| `q26`                                 | Baseline (#231)   |   100 |               76.3 |                66.0 |                 58.3 |                84.4 |                   183.0 |               0.76× |              0.88× |           0.69× |               0.32× |
| `q27`                                 | Step 3 (Rollup)   |     1 |               27.7 |                22.2 |                 17.0 |                43.5 |                  146.0* |               0.61× |              0.76× |           0.39× |               0.12× |
| `q28`                                 | Baseline (#231)   |     1 |              289.4 |               328.2 |                300.4 |               175.0 |                   263.0 |               1.04× |              0.92× |           1.72× |               1.14× |
| `q29`†                                | Baseline (#231)   |     0 |              179.7 |               117.8 |                121.5 |                80.3 |                   232.0 |               0.68× |              1.03× |           1.51× |               0.52× |
| `q30`                                 | Baseline (#231)   |    92 |               65.2 |                61.5 |                 47.4 |                55.9 |                   155.0 |               0.73× |              0.77× |           0.85× |               0.31× |
| `q31`                                 | Baseline (#231)   |    51 |              211.9 |               264.6 |                217.4 |               102.6 |                  439.0* |               1.03× |              0.82× |           2.12× |               0.50× |
| `q32`                                 | Baseline (#231)   |     1 |               56.6 |                40.9 |                 38.5 |                44.2 |            incompatible |               0.68× |              0.94× |           0.87× |                   — |
| `q33`                                 | Step 1 (Union)    |   100 |              104.3 |                96.2 |                 98.3 |                97.5 |                   219.0 |               0.94× |              1.02× |           1.01× |               0.45× |
| `q34`†                                | Baseline (#231)   |     0 |               21.5 |                21.1 |                 17.1 |                48.6 |                    93.0 |               0.80× |              0.81× |           0.35× |               0.18× |
| `q35`                                 | Step 2 (Mark/Std) |   100 |              119.4 |               141.5 |                119.9 |               120.6 |                   296.0 |               1.00× |              0.85× |           0.99× |               0.41× |
| `q36`                                 | Step 4 (Window)   |     1 |               21.5 |                21.4 |                 16.5 |                35.6 |                   72.0* |               0.77× |              0.77× |           0.46× |               0.23× |
| `q37`†                                | Baseline (#231)   |     0 |               26.9 |                21.5 |                 19.9 |                28.7 |                    58.0 |               0.74× |              0.92× |           0.69× |               0.34× |
| `q38`                                 | Baseline (#231)   |     1 |              118.5 |               133.6 |                137.9 |               122.9 |                   253.0 |               1.16× |              1.03× |           1.12× |               0.55× |
| `q39`                                 | Step 2 (Mark/Std) |   153 |              210.0 |               217.6 |                148.0 |               123.0 |                   430.0 |               0.70× |              0.68× |           1.20× |               0.34× |
| `q40`                                 | Baseline (#231)   |   100 |               76.6 |                51.1 |                 45.5 |                46.2 |                   117.0 |               0.59× |              0.89× |           0.98× |               0.39× |
| `q41`†                                | Baseline (#231)   |     0 |               29.4 |                27.4 |                 25.8 |                30.0 |                    59.0 |               0.88× |              0.94× |           0.86× |               0.44× |
| `q42`                                 | Baseline (#231)   |    10 |               48.0 |                38.5 |                 32.3 |                31.3 |                    70.0 |               0.67× |              0.84× |           1.03× |               0.46× |
| `q43`†                                | Baseline (#231)   |     0 |               18.0 |                17.9 |                 14.5 |                21.9 |                    56.0 |               0.80× |              0.81× |           0.66× |               0.26× |
| `q44`†                                | Step 4 (Window)   |     0 |               20.3 |                20.8 |                 15.3 |                37.0 |                    68.0 |               0.75× |              0.73× |           0.41× |               0.22× |
| `q45`                                 | Step 2 (Mark/Std) |    16 |               54.4 |                50.2 |                 48.0 |                58.5 |                   118.0 |               0.88× |              0.96× |           0.82× |               0.41× |
| `q46`†                                | Baseline (#231)   |     0 |               34.3 |                36.0 |                 34.3 |                53.5 |                    93.0 |               1.00× |              0.95× |           0.64× |               0.37× |
| `q47`                                 | Step 4 (Window)   |   100 |              339.8 |               357.8 |                223.0 |               118.7 |            incompatible |               0.66× |              0.62× |           1.88× |                   — |
| `q48`                                 | Baseline (#231)   |     1 |              152.5 |               157.9 |                130.2 |               127.6 |                   235.0 |               0.85× |              0.82× |           1.02× |               0.55× |
| `q49`                                 | Step 4 (Window)   |    31 |              179.6 |               140.2 |                144.8 |               129.4 |                   269.0 |               0.81× |              1.03× |           1.12× |               0.54× |
| `q50`                                 | Baseline (#231)   |     6 |              114.6 |               114.0 |                 86.5 |                80.6 |            incompatible |               0.75× |              0.76× |           1.07× |                   — |
| `q51`                                 | Step 4 (Window)   |   100 |              197.7 |               211.7 |                256.3 |               195.1 |                   317.0 |               1.30× |              1.21× |           1.31× |               0.81× |
| `q52`                                 | Baseline (#231)   |   100 |               47.9 |                39.0 |                 33.3 |                31.7 |                    71.0 |               0.69× |              0.85× |           1.05× |               0.47× |
| `q53`                                 | Step 4 (Window)   |    14 |               56.2 |                48.0 |                 44.9 |                35.5 |                   107.0 |               0.80× |              0.93× |           1.26× |               0.42× |
| `q54`†                                | Step 1 (Union)    |     0 |              108.5 |                62.9 |                 65.3 |                73.3 |                   164.0 |               0.60× |              1.04× |           0.89× |               0.40× |
| `q55`                                 | Baseline (#231)   |    69 |               47.0 |                35.8 |                 31.6 |                31.3 |                    70.0 |               0.67× |              0.88× |           1.01× |               0.45× |
| `q56`                                 | Step 1 (Union)    |    78 |              105.8 |                92.2 |                 96.3 |                94.0 |                   196.0 |               0.91× |              1.04× |           1.02× |               0.49× |
| `q57`                                 | Step 4 (Window)   |   100 |              180.7 |               175.5 |                128.6 |                70.6 |            incompatible |               0.71× |              0.73× |           1.82× |                   — |
| `q58`†                                | Baseline (#231)   |     0 |              122.9 |               143.9 |                 82.5 |                94.6 |            incompatible |               0.67× |              0.57× |           0.87× |                   — |
| `q59`                                 | Baseline (#231)   |   100 |              160.5 |               181.9 |                115.4 |                77.5 |                   213.0 |               0.72× |              0.63× |           1.49× |               0.54× |
| `q60`                                 | Step 1 (Union)    |   100 |              106.5 |               102.5 |                104.7 |               101.4 |                   209.0 |               0.98× |              1.02× |           1.03× |               0.50× |
| `q61`†                                | Baseline (#231)   |     1 |               32.0 |                30.9 |                 23.3 |                74.0 |                   124.0 |               0.73× |              0.75× |           0.31× |               0.19× |
| `q62`                                 | Baseline (#231)   |   100 |               45.5 |                49.9 |                 42.2 |                38.1 |            incompatible |               0.93× |              0.84× |           1.11× |                   — |
| `q63`                                 | Step 4 (Window)   |    44 |               56.4 |                48.7 |                 43.3 |                36.6 |                   107.0 |               0.77× |              0.89× |           1.18× |               0.40× |
| `q64`                                 | Baseline (#231)   |    10 |              424.0 |               288.0 |                528.4 |               181.4 |                   851.0 |               1.25× |              1.83× |           2.91× |               0.62× |
| `q65`                                 | Baseline (#231)   |   100 |              110.2 |               159.5 |                 65.7 |                80.2 |                   188.0 |               0.60× |              0.41× |           0.82× |               0.35× |
| `q66`                                 | Step 1 (Union)    |     5 |              151.0 |               120.1 |                116.0 |               122.2 |            incompatible |               0.77× |              0.97× |           0.95× |                   — |
| `q67`                                 | Step 4 (Window)   |   100 |              241.6 |               260.4 |                279.8 |               225.9 |                   872.0 |               1.16× |              1.07× |           1.24× |               0.32× |
| `q68`†                                | Baseline (#231)   |     0 |               24.1 |                24.1 |                 18.3 |                55.0 |                    91.0 |               0.76× |              0.76× |           0.33× |               0.20× |
| `q69`                                 | Baseline (#231)   |   100 |               90.7 |               127.4 |                106.4 |                99.5 |                   260.0 |               1.17× |              0.84× |           1.07× |               0.41× |
| `q70`                                 | Step 4 (Window)   |     3 |              202.6 |               227.6 |                197.7 |                80.7 |                   204.0 |               0.98× |              0.87× |           2.45× |               0.97× |
| `q71`                                 | Step 1 (Union)    | 1,102 |               95.7 |                74.7 |                 81.3 |                77.8 |                   154.0 |               0.85× |              1.09× |           1.04× |               0.53× |
| `q72`                                 | Baseline (#231)   |   100 |             3114.2 |               242.8 |                190.3 |               174.4 |                   473.0 |               0.06× |              0.78× |           1.09× |               0.40× |
| `q73`†                                | Baseline (#231)   |     0 |               20.0 |                20.0 |                 16.0 |                60.8 |                    90.0 |               0.80× |              0.80× |           0.26× |               0.18× |
| `q74`                                 | Baseline (#231)   |    90 |              308.9 |               275.3 |                273.2 |               177.1 |                   549.0 |               0.88× |              0.99× |           1.54× |               0.50× |
| `q75`                                 | Step 1 (Union)    |   100 |              249.7 |               224.3 |                241.2 |               150.8 |            incompatible |               0.97× |              1.08× |           1.60× |                   — |
| `q76`                                 | Step 1 (Union)    |   100 |               87.8 |                94.3 |                 91.2 |                79.5 |                   144.0 |               1.04× |              0.97× |           1.15× |               0.63× |
| `q77`                                 | Step 3 (Rollup)   |    44 |              136.1 |               152.3 |                148.5 |               114.2 |                   263.0 |               1.09× |              0.98× |           1.30× |               0.56× |
| `q78`                                 | Baseline (#231)   |   100 |              674.0 |               654.8 |                262.1 |               186.2 |                  379.0* |               0.39× |              0.40× |           1.41× |               0.69× |
| `q79`                                 | Baseline (#231)   |   100 |              131.1 |               158.0 |                132.3 |               102.7 |                   192.0 |               1.01× |              0.84× |           1.29× |               0.69× |
| `q80`                                 | Step 3 (Rollup)   |   100 |              250.8 |               157.1 |                154.4 |               141.7 |                   290.0 |               0.62× |              0.98× |           1.09× |               0.53× |
| `q81`                                 | Baseline (#231)   |    96 |               55.6 |                56.5 |                 45.8 |                45.3 |                   152.0 |               0.82× |              0.81× |           1.01× |               0.30× |
| `q82`                                 | Baseline (#231)   |     1 |               40.2 |                39.8 |                 30.1 |                29.3 |                   146.0 |               0.75× |              0.76× |           1.02× |               0.21× |
| `q83`                                 | Baseline (#231)   |     4 |               49.6 |                50.8 |                 47.7 |                55.4 |                   178.0 |               0.96× |              0.94× |           0.86× |               0.27× |
| `q84`                                 | Baseline (#231)   |    22 |               46.5 |                48.6 |                102.8 |                42.1 |                   137.0 |               2.21× |              2.12× |           2.44× |               0.75× |
| `q85`                                 | Baseline (#231)   |     3 |              114.6 |               109.3 |                105.5 |                85.8 |                   357.0 |               0.92× |              0.96× |           1.23× |               0.30× |
| `q86`                                 | Step 4 (Window)   |   100 |               33.3 |                38.8 |                 29.7 |                30.6 |                    75.0 |               0.89× |              0.76× |           0.97× |               0.40× |
| `q87`                                 | Baseline (#231)   |     1 |              111.5 |               126.9 |                128.9 |               120.1 |                   253.0 |               1.16× |              1.02× |           1.07× |               0.51× |
| `q88`                                 | Baseline (#231)   |     1 |              211.9 |               230.5 |                 80.5 |               257.8 |                   528.0 |               0.38× |              0.35× |           0.31× |               0.15× |
| `q89`                                 | Step 4 (Window)   |   100 |               63.9 |                58.4 |                 49.7 |                42.2 |                   111.0 |               0.78× |              0.85× |           1.18× |               0.45× |
| `q90`                                 | Baseline (#231)   |     1 |               37.6 |                37.3 |                 31.1 |                43.8 |                   107.0 |               0.83× |              0.83× |           0.71× |               0.29× |
| `q91`                                 | Baseline (#231)   |     4 |               57.5 |                60.3 |                 56.9 |                49.5 |                   140.0 |               0.99× |              0.94× |           1.15× |               0.41× |
| `q92`                                 | Baseline (#231)   |     1 |               40.5 |                36.3 |                 33.3 |                39.4 |            incompatible |               0.82× |              0.92× |           0.85× |                   — |
| `q93`                                 | Baseline (#231)   |   100 |              106.9 |               108.8 |                137.1 |                61.7 |                   199.0 |               1.28× |              1.26× |           2.22× |               0.69× |
| `q94`                                 | Baseline (#231)   |     1 |               54.5 |                51.9 |                 49.0 |                65.4 |            incompatible |               0.90× |              0.95× |           0.75× |                   — |
| `q95`                                 | Baseline (#231)   |     1 |              147.6 |               101.1 |                166.0 |               104.3 |            incompatible |               1.12× |              1.64× |           1.59× |                   — |
| `q96`                                 | Baseline (#231)   |     1 |               45.7 |                50.1 |                 41.0 |                38.6 |                    92.0 |               0.90× |              0.82× |           1.06× |               0.45× |
| `q97`                                 | Baseline (#231)   |     1 |               82.2 |                90.0 |                 99.3 |                88.5 |                   163.0 |               1.21× |              1.10× |           1.12× |               0.61× |
| `q98`                                 | Step 4 (Window)   | 2,486 |               72.1 |                48.5 |                 46.1 |                45.5 |                    87.0 |               0.64× |              0.95× |           1.01× |               0.53× |
| `q99`                                 | Baseline (#231)   |    90 |               56.8 |                61.5 |                 54.9 |                44.6 |            incompatible |               0.97× |              0.89× |           1.23× |                   — |
| **GeoMean (99/99 full suite)**        | —                 |     — |           **98.0** |            **87.0** |             **77.4** |            **76.0** |         **185.9** (85q) |           **0.79×** |          **0.89×** |       **1.02×** |     **0.43×** (85q) |
| **Sum (99/99 full suite)**            | —                 |     — |       **17,731.1** |        **13,336.3** |         **11,836.2** |         **9,810.7** |      **21,434.0** (85q) |           **0.67×** |          **0.89×** |       **1.21×** |     **0.49×** (85q) |
| **GeoMean (81/99 non-degenerate)**    | —                 |     — |          **110.9** |           **100.5** |             **90.0** |            **78.7** |         **200.2** (70q) |           **0.81×** |          **0.90×** |       **1.14×** |     **0.45×** (70q) |
| **Sum (81/99 non-degenerate)**        | —                 |     — |       **15,086.6** |        **11,529.7** |         **10,297.5** |         **7,835.9** |      **18,260.0** (70q) |           **0.68×** |          **0.89×** |       **1.31×** |     **0.50×** (70q) |
| **GeoMean (85/99 ClickHouse-compat)** | —                 |     — |          **100.7** |            **88.5** |             **79.2** |            **77.2** |               **185.9** |           **0.79×** |          **0.89×** |       **1.03×** |           **0.43×** |
| **Sum (85/99 ClickHouse-compat)**     | —                 |     — |       **16,126.3** |        **11,815.0** |         **10,540.4** |         **8,738.9** |            **21,434.0** |           **0.65×** |          **0.89×** |       **1.21×** |           **0.49×** |
| **GeoMean (70/99 non-degen ∩ CH)**    | —                 |     — |          **112.3** |           **101.7** |             **90.8** |            **79.9** |               **200.2** |           **0.81×** |          **0.89×** |       **1.14×** |           **0.45×** |
| **Sum (70/99 non-degen ∩ CH)**        | —                 |     — |       **13,649.2** |        **10,196.5** |          **9,118.3** |         **6,956.8** |            **18,260.0** |           **0.67×** |          **0.89×** |       **1.31×** |           **0.50×** |

## Top Remaining TPC-DS Optimization Opportunities (`#138` Wait/Work Analysis)

Across all **99** queries (`9,429.6 ms` total Morsel wall execution, `52,210.9
ms` total Exec CPU = **`5.54×`** effective cores on 8 threads), `#138` internal
work/wait telemetry breaks execution down into:

- **Parquet decode (`morsel_decode_work_ms`):** `26,714.6 ms` (`51.2%` of total
  Exec CPU; `24,090.0 ms` on the 81 non-degenerate queries).
- **Pipeline operators & sinks (`morsel_process_work_ms`):** `12,971.4 ms`
  (`24.8%` of Exec CPU; `11,364.9 ms` non-degenerate).
- **Hash-join combine & finalize (`morsel_join_combine_work_ms` +
  `morsel_join_finalize_work_ms`):** `379.3 + 414.3 = 793.6 ms` (`729.8 ms`
  non-degenerate), heavily concentrated in just four queries (`q64`, `q84`,
  `q95`, `q18`).
- **Sort & TopN finalize (`morsel_sort_finalize_work_ms` +
  `morsel_topn_finalize_work_ms`):** `1.5 + 7.6 = 9.1 ms` (negligible).
- **Unattributed Exec CPU (`exec_cpu` minus `decode`, `process`, and
  join/sort/topn finalize counters):** `~11.7 s` (`22.5%` of Exec CPU;
  `12.5 s` before subtracting join/sort/topn finalize). Most of this (`~8.8 s`,
  or `9.5 s` before subtracting join/sort/topn finalize) comes from the **84
  non-Window queries** — covering hash-aggregate finalization, stage
  buffering/dispatch, and runtime overhead on queries such as `q23`
  (`1,029 ms`), `q04` (`652 ms`), `q64` (`515 ms`; `770 ms` before subtracting
  join combine+finalize), `q14` (`450 ms`), `q11` (`378 ms`), and `q22`
  (`353 ms`). The remaining **`~2.9 s`** (`3.0 s` before subtracting
  join/sort/topn finalize) comes from the **15 Window queries**, where it
  combines parallel `WindowSink` partition sort/eval with upstream
  hash-aggregate finalization (`q51`, `q67`, `q47`, `q57`, `q70`).
- **Wait counters:** `morsel_ready_wait_ms` = `7,394.9 ms` (`morsel_pending_io_ms`
  = `8,395.4 ms`) across stage transitions; `morsel_output_wait_ms` = `305.9 ms`
  total (**`0.0 ms` on 96 / 99 queries** — `99.7%` concentrated in `q14`
  `194.2 ms` and `q02` `110.8 ms`!).

### `#138` Telemetry on the Top Remaining Bottleneck Queries

The 17 non-degenerate queries below account for **`+2,421.7 ms` (`98.4%`)** of
the entire `+2,461.6 ms` non-degenerate `morsel_pushdown − duckdb_default` sum
gap (plus `q14` and `q02` for `Source::Union` backpressure):

| Query | Morsel ms | DuckDB ms | Gap vs. DuckDB | Stock-PD ms | Exec / Plan ms | Exec CPU ms | `decode` ms | `process` ms | `join_comb + fin` ms | `ready_wait` ms | `output_wait` ms | `bytes_scanned` MB | Primary Bottleneck                                                                                   |
| ----- | --------: | --------: | -------------: | ----------: | -------------: | ----------: | ----------: | -----------: | -------------------: | --------------: | ---------------: | -----------------: | ---------------------------------------------------------------------------------------------------- |
| `q04` |     785.6 |     285.3 |         +500.3 |       685.4 |   688.6 / 85.3 |        3957 |      1441.0 |       1830.6 |                 33.4 |           178.3 |              0.0 |              224.0 | 3-way UNION CTE inlined 6× (`cses=[]`); 6 fact scans + `85.3 ms` plan                                |
| `q64` |     528.4 |     181.4 |         +347.0 |       288.0 |   463.4 / 50.7 |        1618 |       595.6 |        253.0 |                254.7 |           323.7 |              0.0 |               86.4 | 4× unfiltered 1.92M `customer_demographics` builds (`254.7 ms` comb+fin) + 2× CTE                    |
| `q11` |     437.9 |     157.3 |         +280.6 |       424.4 |   378.9 / 50.5 |        2150 |       728.0 |       1023.3 |                 20.7 |           113.2 |              0.0 |               92.4 | 2-way UNION CTE inlined 4× (`cses=[]`); 4 fact scans + `50.5 ms` plan                                |
| `q22` |     272.7 |      73.9 |         +198.9 |       378.7 |    262.1 / 5.7 |        1748 |        44.6 |       1349.4 |                  0.7 |            10.2 |              0.0 |                6.5 | 5-set `ROLLUP` over 4 string keys re-hashes raw rows (`1,349 ms` proc on `6.5 MB`)                   |
| `q28` |     300.4 |     175.0 |         +125.4 |       328.2 |   280.2 / 15.0 |        1971 |      1658.1 |        147.9 |                  0.0 |           101.0 |              0.0 |              110.9 | 6× unshared `store_sales` bucket scans (`1,658 ms` decode on `110.9 MB`)                             |
| `q70` |     197.7 |      80.7 |         +117.0 |       227.6 |   181.2 / 11.1 |         644 |       421.7 |        119.9 |                 28.5 |            36.3 |              0.0 |               35.4 | 2× `store_sales` scan + `store_sales` join build (`27.7 ms` fin) + 2 Window stages                   |
| `q31` |     217.4 |     102.6 |         +114.8 |       264.6 |   191.0 / 17.7 |        1118 |       853.6 |         60.1 |                  4.9 |           236.0 |              0.0 |               94.0 | 6× inlined `ss`/`ws` CTE scans (`cses=[]`; `854 ms` decode, `236 ms` `ready_wait`)                   |
| `q47` |     223.0 |     118.7 |         +104.3 |       357.8 |   198.0 / 18.8 |        1212 |       429.7 |        339.0 |                 17.4 |            64.9 |              0.0 |               23.7 | 3 Window stages (`444 ms` unattributed CPU) + 2nd unshared `store_sales` scan                        |
| `q74` |     273.2 |     177.1 |          +96.2 |       275.3 |   220.6 / 43.9 |        1231 |       502.5 |        484.1 |                 25.8 |           105.8 |              0.0 |               69.1 | 2-way UNION CTE inlined 4× (`cses=[]`); `43.9 ms` plan + `987 ms` dec+proc                           |
| `q75` |     241.2 |     150.8 |          +90.4 |       224.3 |   193.6 / 34.6 |         972 |       639.0 |        111.6 |                 17.4 |           174.0 |              0.9 |              108.1 | Multi-branch `UNION` + self-join (`174 ms` `ready_wait`, `108.1 MB` scanned)                         |
| `q78` |     262.1 |     186.2 |          +75.9 |       654.8 |   232.2 / 16.3 |        1446 |       671.1 |        544.8 |                 16.9 |            63.1 |              0.0 |               73.4 | Large outer-join + wide-key aggregate (`545 ms` proc, `671 ms` decode)                               |
| `q93` |     137.1 |      61.7 |          +75.4 |       108.8 |    125.8 / 6.1 |         869 |       252.7 |        577.3 |                  3.8 |            19.8 |              0.0 |               31.8 | `store_sales LEFT JOIN store_returns` + `GROUP BY ss_customer_sk` (`577 ms` proc)                    |
| `q95` |     166.0 |     104.3 |          +61.8 |       101.1 |   146.2 / 12.6 |         803 |       145.9 |        474.6 |                 43.9 |            90.4 |              0.0 |               25.0 | 4× `web_sales` build (`43.9 ms` comb+fin) + unpruned self-join (`452 ms` proc)                       |
| `q51` |     256.3 |     195.1 |          +61.3 |       211.7 |   237.4 / 10.6 |        1543 |       220.8 |        202.6 |                  0.9 |            21.8 |              0.0 |               13.8 | 2 running-`SUM` + 1 running-`MAX` Window stages (`1,119 ms` unattributed CPU = `72.6%` of CPU)       |
| `q84` |     102.8 |      42.1 |          +60.7 |        48.6 |     90.9 / 6.8 |         244 |       101.7 |         20.9 |                 50.7 |            72.5 |              0.0 |                9.2 | Unfiltered 1.92M `customer_demographics` build (`50.7 ms` comb+fin) vs. tiny probe                   |
| `q57` |     128.6 |      70.6 |          +57.9 |       175.5 |   101.1 / 18.2 |         580 |       142.7 |        165.5 |                  7.6 |            68.2 |              0.0 |               12.4 | 3 Window stages (`272 ms` unattributed CPU) + 2nd unshared `catalog_sales` scan                      |
| `q67` |     279.8 |     225.9 |          +53.9 |       260.4 |    264.0 / 9.5 |        1574 |       258.2 |        626.4 |                  0.7 |            18.6 |              0.0 |               14.5 | 9-set `ROLLUP` (`626 ms` proc) + `RANK() <= 100` (`689 ms` unattributed CPU: ROLLUP fin + Window)    |
| `q14` |     443.8 |     467.9 |          -24.1 |       699.0 |   341.7 / 89.5 |        2095 |      1070.7 |        545.8 |                 28.1 |           430.2 |            194.2 |              119.8 | `Source::Union` child backpressure (`194.2 ms` `output_wait`, `430 ms` `ready_wait`, `89.5 ms` plan) |
| `q02` |      85.9 |      63.3 |          +22.6 |       127.5 |    62.7 / 14.8 |         320 |       187.0 |         76.8 |                  0.1 |           104.1 |            110.8 |               25.3 | `Source::Union` child backpressure (`110.8 ms` `output_wait`, `104 ms` `ready_wait`)                 |

### Ranked Engineering Priorities

1. **Multi-Union / Multi-Branch CTE Materialization & Shared Scan Reuse
   (`q04`, `q11`, `q31`, `q74`, `q28`, `q09` — `+1,156.5 ms` vs. DuckDB,
   `47.0%` of the non-degenerate gap):**
   DataFusion's SQL/logical optimizer currently inlines `WITH` CTEs before
   `MorselQueryPlanner` sees them, duplicating subtrees across branches with
   different year/quarter filters (`year_total` inlined 6× on `q04` and 4× on
   `q11`/`q74`; `ss`/`ws` CTEs inlined 6× on `q31`; 6× / 15× unshared
   `store_sales` bucket scans on `q28`/`q09`). Unlike `q88` — where Stage CSE
   matched identical subtrees (`consumers=8`) and cut Morsel from `227.7 ms` to
   **`80.5 ms` (`3.20×` faster than DuckDB)** — differing post-CTE filter
   predicates (`d_year = 2001` vs. `2002`, `t_s_firstyear` vs. `t_c_secyear`)
   prevent structural CSE matching today. Preserving CTEs logically (or
   matching shared pre-filter scan+aggregate stages with pushed `IN` / range
   union predicates) eliminates both redundant Parquet decoding (`224 MB` on
   `q04`, `92 MB` on `q11`, `94 MB` on `q31`, `111 MB` on `q28`) and duplicated
   planning time (`85.3 ms` on `q04`, `50.5 ms` on `q11`, `43.9 ms` on `q74`).
2. **Cost-Based Multi-Way Join Ordering & Build-Side Flipping (`q64`, `q84`,
   `q18`, `q95`, `q17` — `+529.5 ms` vs. DuckDB, `+401.9 ms` vs.
   `stock_pushdown`):**
   `q64` (`+240.4 ms` vs. `stock_pushdown`), `q84` (`+54.2 ms`), and `q18`
   (`+29.6 ms`) all exhibit the same `#138` signature: combined
   `morsel_join_combine_work_ms` and `morsel_join_finalize_work_ms` spikes
   (`254.7 ms` on `q64`, `50.7 ms` on `q84`, `42.4 ms` on `q18`) because
   unfiltered 1.92M-row `customer_demographics` is placed on the hash-join
   **build** side (4× on `q64`!) instead of probing into the much smaller
   selective filtered branch (e.g., `ca_city = 'Hopewell'` on `q84`).
   Similarly, `q95` (`+64.9 ms` vs. `stock_pushdown`) builds `web_sales` 4×
   (`43.9 ms` combine+finalize and `452.2 ms` `process_work_ms`), and `q17`
   (`+12.7 ms` vs. `stock_pushdown`) scans `1.83×` more bytes (`40.9 MB` vs.
   `22.4 MB`) due to join-side selection on the 3-way fact join. Adding
   cardinality-aware build/probe flipping (and reordering selective dimension
   joins ahead of unfiltered 1.92M-row dimensions) directly eliminates the
   largest remaining regressions vs. Stock DataFusion.
3. **Window Top-N Pushdown (`RANK() / ROW_NUMBER() <= K`), Faster Partition
   Window Evaluation, and `#138` Window Instrumentation (`q67`, `q51`, `q47`,
   `q57`, `q70`, `q49` — `+394.4 ms` vs. DuckDB on the top 5):**
   Comparing `exec_cpu_seconds` against `decode_work_ms + process_work_ms`
   exposes substantial **unattributed CPU** on the heaviest Window queries —
   covering parallel `WindowSink` finalization together with upstream
   hash-aggregate finalization (`1,119.3 ms` on `q51` across 2 running-`SUM`
   stages [`web_v1`, `store_v1`] and 1 running-`MAX` stage
   [`web_cumulative`/`store_cumulative`]; `689.4 ms` on `q67` spanning both its
   9-set `ROLLUP` aggregate finalization and its `RANK()` Window stage;
   `443.8 ms` on `q47`; `272.2 ms` on `q57`; `102.1 ms` on `q70`). First,
   implementing bounded per-partition **`WindowTopN`** (`RANK() / DENSE_RANK()
/ ROW_NUMBER() <= K`) directly eliminates full-partition sorting and
   materialization on `q67` (`WHERE rk <= 100`), `q49` (`return_rank <= 10 OR
currency_rank <= 10`), and `q44` (`rnk < 11`). Second, optimizing
   running-frame `SUM` / `MAX` `OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND
CURRENT ROW)` (`q51`) and exposing dedicated `#138`
   `morsel_window_finalize_work_ms` and aggregate-finalize metrics will
   separate Window partition sort/evaluation from upstream aggregate
   finalization cleanly.
4. **Hierarchical `ROLLUP` & High-Cardinality Aggregate Execution (`q22`,
   `q67`, `q93`):**
   On `q22` (`272.7 ms` vs. DuckDB `73.9 ms`, `3.69×`), Morsel scans only
   `6.5 MB` (`44.6 ms` decode) yet burns `1,349.4 ms` in `process_work_ms`
   (`1,747.8 ms` total CPU) expanding every input row across all 5
   `ROLLUP(i_product_name, i_brand, i_class, i_category)` grouping sets into
   wide string-keyed hash tables. Rolling up hierarchically from the finest
   grouping set (instead of re-hashing millions of raw rows per prefix) avoids
   `~4×` redundant hashing on `q22` and `q67` (`626.4 ms` `process_work_ms`).
5. **`Source::Union` Backpressure (`morsel_output_wait_ms`) & Stage-Boundary
   Prefetch Overlap (`q14`, `q02`, `q64`, `q23`, `q31`):**
   `q14` (`194.2 ms`) and `q02` (`110.8 ms`) account for **`99.7%`** of all
   `morsel_output_wait_ms` across the entire 99-query suite, specifically on
   `Source::Union` child pipelines (`s0:scalar_sq_0.union_0_probe`,
   `stage_1.union_1`, `stage_1.union_0`) blocking on the bounded channel feeding
   the parent union consumer. Increasing or eliding intermediate union channel
   buffering (or draining union branches directly into the downstream sink) and
   overlapping Parquet I/O prefetch across stage boundaries in deep 40–69
   pipeline DAGs (`q14`: `430.2 ms` `ready_wait`, `q23`: `378.7 ms`, `q64`:
   `323.7 ms`, `q31`: `236.0 ms`) will recover multi-stage stall time.

## Cross-Engine Parity & Compatibility Summary

- **Stock DataFusion parity (`morsel_pushdown == stock_default` and
  `stock_pushdown == stock_default`):** **`99 / 99`** queries pass strict
  lossless Arrow IPC parity across every statement (exact Decimals, matching
  column names, exact integers, `math.isclose(rel_tol=1e-9, abs_tol=1e-9)`
  float tolerance, including multi-statement `q14`, `q23`, `q24`, `q39`).
- **DuckDB `2.0.1` parity:** **`96 / 99`** queries match DuckDB identically;
  the 3 remaining queries (`q21`, `q78`, `q83`) have the documented PostgreSQL
  truncating `INT / INT` vs. DuckDB floating-point `INT / INT` division
  difference (with all three DataFusion arms verified byte-identical).
- **ClickHouse `26.11.1.833` compatibility (`85 / 99` executable, `14 / 99`
  dialect-incompatible):** Identical to [README.md](README.md):
  - **14 dialect-incompatible queries:** `q01` (case-sensitive `SR_FEE`),
    `q16`/`q32`/`q50`/`q62`/`q92`/`q94`/`q95`/`q99` (single-quoted column
    aliases), `q47`/`q57` (CTE/window identifier scoping on `d_year`), `q58`
    (ambiguous `item_id` in comma join), `q66` (nested `sum(jan_sales)`
    alias), `q75` (`Variant(Decimal(9, 2), Float64)` in `SUM`).
  - **7 executable queries with documented ClickHouse semantic differences
    (`*` in table above):** `q02`, `q11`, `q31`, `q78` (fixed-scale Decimal
    division truncation), `q17` (`stddevSamp` returning `NaN` instead of `NULL`
    on 1-row groups), and `q27`, `q36` (`GROUPING()` / `ROLLUP` filter
    semantics). The other **`78 / 85`** executable ClickHouse queries match
    DuckDB and DataFusion identically.
