<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Morsel TPC-DS Large-Scale SF=10 (99/99 Queries, ~191.5M Rows) 4-Way Scorecard: 8c & 16c (#262)

This scorecard scales our **full 99 / 99 standard TPC-DS (`q01`–`q99`) 4-way
Parquet benchmark suite** **10×** from SF=1 (`19.56M` rows, `437.0 MiB`) to
**Scale Factor 10 (`--sf 10`, `191,496,658` total rows, `4.28 GiB` / `4.59 GB`
Zstd-3 Parquet across `98` files / `1,504` row groups)** post-Wave 7 (commit
`285c7a503`) on quiet `rob-tandy-dduck2` (16 ARM Neoverse-N1 cores, 61 GiB RAM,
100% `mincore`-verified warm Linux page cache), comparing **Morsel DataFusion
(`morsel_pushdown`, `morsel_mode=required`)**, **Stock DataFusion
(`stock_default` & `stock_pushdown`, `morsel_mode=off`)**, **DuckDB `2.0.1`
(`duckdb_default`)**, and **ClickHouse `26.11.1.833` (`clickhouse_default`)**
across:

1. **8 pinned cores (`taskset -c 0-7`, `--threads 8`, 1 warmup + 3
   counterbalanced repeats):** Full 99/99 SF=10 4-way warm-cache scorecard.
2. **16 cores (`--threads 16`, 1 warmup + 3 counterbalanced repeats):**
   Full-machine 16-core scaling comparison.
3. **Same-host post-Wave-7 SF=1 8-core delta (`rob-tandy-dduck2`):** Direct
   before/after Wave 7 comparison against the pre-Wave-7 `#249` baseline
   ([sf1_99q_4way_scorecard.md](sf1_99q_4way_scorecard.md)) plus exact 10×
   SF=1→SF=10 scaling ratios on the identical binary and host.

The original `#231` baseline ([README.md](README.md)) and `#249` SF=1 99/99
scorecard ([sf1_99q_4way_scorecard.md](sf1_99q_4way_scorecard.md)) remain
preserved intact.

## Executive Summary

- **100% native admission, 100% strict Stock parity, 100% `mincore`, zero
  spills, and 14 fewer degenerate queries at SF=10:** All **`99 / 99`** TPC-DS
  queries plan and execute natively under `morsel_mode=required` (`0`
  rejections, `0` fallbacks) with **`99 / 99`** strict lossless Arrow IPC parity
  against Stock DataFusion (`stock_default` and `stock_pushdown`) at both 8 and
  16 threads, **`95 / 99`** exact parity against DuckDB `2.0.1` (plus 4
  documented PostgreSQL truncating `INT / INT` division queries: `q21`, `q34`,
  `q78`, `q83` — `q34` returned 0 rows at SF=1 and surfaces its
  `hd_dep_count / hd_vehicle_count > 1.2` division at SF=10), and **`85 / 99`**
  ClickHouse-compatible queries (`14` dialect-incompatible, `0` runtime errors,
  `78 / 85` exact parity + `7` documented semantic notes). Scaling to SF=10 cuts
  degenerate/0-row queries from **`18 / 99`** (SF=1) down to only **`4 / 99`**
  (`q16`, `q54`, `q61`, `q73` — **`95 / 99`** non-degenerate queries, `+14`
  newly non-degenerate!). All **`5,772 / 5,772`** SF=10 pre/post-trial `mincore`
  checks (`2,886` at 8c + `2,886` at 16c) and **`2,376 / 2,376`** SF=1 checks
  confirmed **100%** 4 KiB page residency (`0` drops), with **`0`** spills
  across all `891` measured Morsel trials.
- **SF=10 8 Pinned Cores (`taskset -c 0-7`, `--threads 8`) — Morsel widens its
  lead over Stock DataFusion to `2.66×` faster total runtime (`−99.44 s`),
  sweeps `83 / 85` vs. ClickHouse (`1.64×` faster GM / `1.62×` faster Sum), and
  holds `1.14×` GM / `1.16×` Sum against DuckDB `2.0.1` at 10× scale:**
  - **Full 99/99 (8c):** **`morsel_pushdown` `339.5 ms` GM / `60,055.3 ms` Sum
    (`60.06 s`)** beats **`stock_default`** (`539.1 ms` / `159,491.6 ms` —
    **`0.63×`** GM / **`1.59×` faster**, **`0.38×`** Sum / **`2.66×` faster**,
    winning **`86 / 99`**) and **`stock_pushdown`** (`425.8 ms` / `81,760.4 ms`
    — **`0.80×`** GM / **`1.25×` faster**, **`0.73×`** Sum / **`1.36×` faster**,
    winning **`77 / 99`**), while staying within **`1.14×` GM / `1.16×` Sum** of
    **DuckDB `2.0.1`** (`297.4 ms` / `51,799.6 ms`, winning **`21 / 99`**
    including `q23` `4,913.2` vs. `8,873.5 ms` [`1.81×`], `q88` `4.33×`, `q67`
    `1.22×`).
  - **Non-degenerate 95/99 (8c):** **`morsel_pushdown` `371.0 ms` GM /
    `59,795.0 ms` Sum** beats **`stock_default`** (`591.8 ms` / `158,903.3 ms` —
    **`0.63×`** GM / **`0.38×`** Sum, **`82 / 95`**) and **`stock_pushdown`**
    (`468.4 ms` / `81,503.6 ms` — **`0.79×`** GM / **`0.73×`** Sum,
    **`74 / 95`**), at **`1.20×`** GM / **`1.16×`** Sum vs. **DuckDB `2.0.1`**
    (`310.0 ms` / `51,334.1 ms`, **`18 / 95`**).
  - **ClickHouse-compatible 85/99 (8c):** **`morsel_pushdown` `360.1 ms` GM /
    `54,924.5 ms` Sum** beats **ClickHouse `26.11.1.833`** (`591.5 ms` /
    `89,212.0 ms`) by **`1.64×`** GM (`0.61×`) and **`1.62×`** Sum (`0.62×`,
    `−34.29 s`), winning **`83 / 85`** queries (and **`80 / 82`** on
    non-degenerate ∩ ClickHouse).
- **SF=10 16 Cores (`--threads 16`) — Clean full-machine scaling (`1.41×` GM /
  `1.52×` Sum from 8c→16c), finishing all 99 queries on 191.5M rows in `39.45 s`
  total and widening leads over `stock_pushdown` (`0.71×` Sum) and ClickHouse
  (`1.79×` faster Sum):**
  - **Full 99/99 (16c):** **`morsel_pushdown` `240.6 ms` GM / `39,448.9 ms`
    Sum** beats **`stock_default`** (`369.3 ms` / `97,678.8 ms` — **`0.65×`** GM
    / **`0.40×`** Sum, **`83 / 99`**) and **`stock_pushdown`** (`303.6 ms` /
    `55,761.2 ms` — **`0.79×`** GM / **`0.71×`** Sum, **`79 / 99`**), beats
    **ClickHouse** on 85/99 (`254.8` vs. `440.0 ms` GM = **`0.58×`**, `36,044.5`
    vs. `64,579.0 ms` Sum = **`0.56×`** / **`1.79×` faster**, **`82 / 85`**),
    and stays within **`1.16×` GM / `1.22×` Sum** of **DuckDB `2.0.1`**
    (`207.8 ms` / `32,444.8 ms`, winning **`23 / 99`**).
- **Post-Wave-7 SF=1 Delta on `rob-tandy-dduck2` (same host, 8 pinned cores) —
  Morsel now beats DuckDB `2.0.1` on Full 99/99 SF=1 (`0.91×` GM, `0.95×` Sum)
  and reaches a `1.01×` dead heat on non-degenerate 81/99:**
  - Compared against pre-Wave-7 `#249` on the exact same host (`11,836.2 ms` Sum
    / `77.4 ms` GM), Wave 7 (7A+7B+7C+7D) cuts `morsel_pushdown` to
    **`9,199.5 ms` Sum (`−2,636.7 ms`, `1.29×` faster) / `68.4 ms` GM (`1.13×`
    faster)**, beating DuckDB `2.0.1` (`74.8 ms` GM / `9,690.0 ms` Sum, winning
    **`49 / 99`**) and using **`14.6%` less total Exec CPU** than DuckDB
    (`38.90 s` vs. `45.55 s`). On the 81/99 non-degenerate SF=1 subset, Morsel
    drops from `1.14×` GM / `1.31×` Sum (`#249`) to **`1.01×` GM / `1.01×` Sum**
    (`78.4` vs. `77.9 ms` GM; `7,854.0` vs. `7,802.4 ms` Sum).
- **CPU, scan, and `#138` efficiency at SF=10:** Across 99/99 at 8c,
  `morsel_pushdown` runs at **`7.11×`** effective cores on 8 threads (`405.82 s`
  CPU vs. `stock_default` `1,113.53 s` [**`2.74×`** less CPU], `stock_pushdown`
  `493.82 s` [**`1.22×`** less], and DuckDB `366.13 s`), reduces Parquet
  `bytes_scanned` to **`32,503.7 MB`** (`−18.2%` vs. `stock_default`
  `39,711.5 MB`, `−12.2%` vs. `stock_pushdown` `37,013.4 MB`), and scales to
  **`11.87×`** effective cores on 16 threads with **`0.01 ms`** total
  `morsel_output_wait_ms` across all 99 queries.

### SF=10 Subset GeoMean & Sum Summary (8c & 16c)

| Subset                                                 | Cores | Queries | `stock_default` GM (Sum) | `stock_pushdown` GM (Sum) | `morsel_pushdown` GM (Sum) | `duckdb_default` GM (Sum) | `clickhouse_default` GM (Sum) | Morsel / Stock(def) | Morsel / Stock(pd) | Morsel / DuckDB | Morsel / ClickHouse |
| ------------------------------------------------------ | ----: | ------: | -----------------------: | ------------------------: | -------------------------: | ------------------------: | ----------------------------: | ------------------: | -----------------: | --------------: | ------------------: |
| **Full TPC-DS suite**                                  |    8c |  **99** |  539.1 ms (159,491.6 ms) |    425.8 ms (81,760.4 ms) | **339.5 ms (60,055.3 ms)** |    297.4 ms (51,799.6 ms) |                             — |   **0.63× (0.38×)** |  **0.80× (0.73×)** |   1.14× (1.16×) |                   — |
| **Full TPC-DS suite**                                  |   16c |  **99** |   369.3 ms (97,678.8 ms) |    303.6 ms (55,761.2 ms) | **240.6 ms (39,448.9 ms)** |    207.8 ms (32,444.8 ms) |                             — |   **0.65× (0.40×)** |  **0.79× (0.71×)** |   1.16× (1.22×) |                   — |
| **Non-degenerate SF=10 subset**                        |    8c |  **95** |  591.8 ms (158,903.3 ms) |    468.4 ms (81,503.6 ms) | **371.0 ms (59,795.0 ms)** |    310.0 ms (51,334.1 ms) |                             — |   **0.63× (0.38×)** |  **0.79× (0.73×)** |   1.20× (1.16×) |                   — |
| **Non-degenerate SF=10 subset**                        |   16c |  **95** |   400.2 ms (97,264.7 ms) |    329.5 ms (55,535.1 ms) | **260.0 ms (39,238.8 ms)** |    213.6 ms (32,006.6 ms) |                             — |   **0.65× (0.40×)** |  **0.79× (0.71×)** |   1.22× (1.23×) |                   — |
| **All ClickHouse-compatible**                          |    8c |  **85** |  570.9 ms (150,453.6 ms) |    445.1 ms (73,889.1 ms) | **360.1 ms (54,924.5 ms)** |    313.1 ms (47,816.8 ms) |        591.5 ms (89,212.0 ms) |   **0.63× (0.37×)** |  **0.81× (0.74×)** |   1.15× (1.15×) |   **0.61× (0.62×)** |
| **All ClickHouse-compatible**                          |   16c |  **85** |   390.5 ms (91,967.3 ms) |    317.3 ms (50,690.6 ms) | **254.8 ms (36,044.5 ms)** |    217.0 ms (29,682.0 ms) |        440.0 ms (64,579.0 ms) |   **0.65× (0.39×)** |  **0.80× (0.71×)** |   1.17× (1.21×) |   **0.58× (0.56×)** |
| **Non-degenerate ∩ ClickHouse-compatible**             |    8c |  **82** |  614.8 ms (149,893.3 ms) |    481.5 ms (73,659.4 ms) | **387.4 ms (54,689.2 ms)** |    324.6 ms (47,447.7 ms) |        621.3 ms (88,676.0 ms) |   **0.63× (0.36×)** |  **0.80× (0.74×)** |   1.19× (1.15×) |   **0.62× (0.62×)** |
| **Non-degenerate ∩ ClickHouse-compatible**             |   16c |  **82** |   416.3 ms (91,582.2 ms) |    339.5 ms (50,493.3 ms) | **271.7 ms (35,859.0 ms)** |    222.5 ms (29,349.3 ms) |        456.3 ms (64,054.0 ms) |   **0.65× (0.39×)** |  **0.80× (0.71×)** |   1.22× (1.22×) |   **0.60× (0.56×)** |
| _Degenerate SF=10 subset (`q16`, `q54`, `q61`, `q73`)_ |    8c |   **4** |       58.8 ms (588.3 ms) |        44.3 ms (256.8 ms) |     **41.3 ms (260.3 ms)** |       111.2 ms (465.5 ms) |                             — |   **0.70× (0.44×)** |  **0.93× (1.01×)** |   0.37× (0.56×) |                   — |
| _Degenerate SF=10 subset (`q16`, `q54`, `q61`, `q73`)_ |   16c |   **4** |       55.0 ms (414.1 ms) |        43.6 ms (226.0 ms) |     **38.1 ms (210.2 ms)** |       108.0 ms (438.2 ms) |                             — |   **0.69× (0.51×)** |  **0.87× (0.93×)** |   0.35× (0.48×) |                   — |

_(Ratio cells report `GeoMean ratio (Sum ratio)`; values `< 1.00×` mean Morsel
is faster.)_

### 8c → 16c Full-Machine Scaling Summary (SF=10)

| Arm                                              | Subset          |             8c GM (Sum) |           16c GM (Sum) | 8c → 16c Speedup (GM / Sum) | 8c Exec CPU | 16c Exec CPU |
| ------------------------------------------------ | --------------- | ----------------------: | ---------------------: | --------------------------: | ----------: | -----------: |
| **DuckDB 2.0.1 (`duckdb_default`)**              | 99/99           |  297.4 ms (51,799.6 ms) | 207.8 ms (32,444.8 ms) |           **1.43× / 1.60×** |    366.13 s |     384.57 s |
| **Morsel DataFusion (`morsel_pushdown`, `req`)** | 99/99           |  339.5 ms (60,055.3 ms) | 240.6 ms (39,448.9 ms) |           **1.41× / 1.52×** |    405.82 s |     432.86 s |
| Stock DataFusion (`stock_pushdown`, `off`)       | 99/99           |  425.8 ms (81,760.4 ms) | 303.6 ms (55,761.2 ms) |               1.40× / 1.47× |    493.82 s |     515.42 s |
| Stock DataFusion (`stock_default`, `off`)        | 99/99           | 539.1 ms (159,491.6 ms) | 369.3 ms (97,678.8 ms) |               1.46× / 1.63× |  1,113.53 s |   1,154.99 s |
| **Morsel DataFusion (`morsel_pushdown`, `req`)** | 85/99 CH-compat |  360.1 ms (54,924.5 ms) | 254.8 ms (36,044.5 ms) |           **1.41× / 1.52×** |    372.56 s |     398.44 s |
| ClickHouse `26.11.1.833` (`clickhouse_default`)  | 85/99 CH-compat |  591.5 ms (89,212.0 ms) | 440.0 ms (64,579.0 ms) |               1.34× / 1.38× |           — |            — |

### Head-to-Head Query Win Counts (SF=10, 8c & 16c)

Win counts use exact sub-millisecond median comparison
(`morsel_pushdown < competitor`). Closest pairs: at 8c `q19` (`morsel_pushdown`
`261.273 ms` vs. `stock_pushdown` `261.501 ms`); at 16c `q84` (`morsel_pushdown`
`69.510 ms` vs. `duckdb_default` `69.405 ms`).

| Subset                                     | Cores | Queries | Morsel beats `stock_default` | Morsel beats `stock_pushdown` | Morsel beats `duckdb_default` | Morsel beats `clickhouse_default` | Outright #1 (all arms)                                  | Outright #1 (excl. `stock_default`)        |
| ------------------------------------------ | ----: | ------: | ---------------------------: | ----------------------------: | ----------------------------: | --------------------------------: | ------------------------------------------------------- | ------------------------------------------ |
| **Full TPC-DS suite**                      |    8c |  **99** |          **86 / 99** (86.9%) |           **77 / 99** (77.8%) |               21 / 99 (21.2%) |                                 — | Morsel **21**, DuckDB 68, Stock-PD 6, Stock-Def 4       | Morsel **21**, DuckDB 70, Stock-PD 8       |
| **Full TPC-DS suite**                      |   16c |  **99** |          **83 / 99** (83.8%) |           **79 / 99** (79.8%) |               23 / 99 (23.2%) |                                 — | Morsel **22**, DuckDB 69, Stock-PD 3, Stock-Def 5       | Morsel **23**, DuckDB 73, Stock-PD 3       |
| **Non-degenerate SF=10 subset**            |    8c |  **95** |          **82 / 95** (86.3%) |           **74 / 95** (77.9%) |               18 / 95 (18.9%) |                                 — | Morsel **18**, DuckDB 68, Stock-PD 5, Stock-Def 4       | Morsel **18**, DuckDB 70, Stock-PD 7       |
| **Non-degenerate SF=10 subset**            |   16c |  **95** |          **79 / 95** (83.2%) |           **75 / 95** (78.9%) |               19 / 95 (20.0%) |                                 — | Morsel **18**, DuckDB 69, Stock-PD 3, Stock-Def 5       | Morsel **19**, DuckDB 73, Stock-PD 3       |
| **All ClickHouse-compatible**              |    8c |  **85** |          **72 / 85** (84.7%) |           **64 / 85** (75.3%) |               17 / 85 (20.0%) |               **83 / 85** (97.6%) | Morsel **17**, DuckDB 58, Stock-PD 6, Stock-Def 4, CH 0 | Morsel **17**, DuckDB 60, Stock-PD 8, CH 0 |
| **All ClickHouse-compatible**              |   16c |  **85** |          **69 / 85** (81.2%) |           **65 / 85** (76.5%) |               18 / 85 (21.2%) |               **82 / 85** (96.5%) | Morsel **17**, DuckDB 60, Stock-PD 3, Stock-Def 5, CH 0 | Morsel **18**, DuckDB 64, Stock-PD 3, CH 0 |
| **Non-degenerate ∩ ClickHouse-compatible** |    8c |  **82** |          **69 / 82** (84.1%) |           **62 / 82** (75.6%) |               15 / 82 (18.3%) |               **80 / 82** (97.6%) | Morsel **15**, DuckDB 58, Stock-PD 5, Stock-Def 4, CH 0 | Morsel **15**, DuckDB 60, Stock-PD 7, CH 0 |
| **Non-degenerate ∩ ClickHouse-compatible** |   16c |  **82** |          **66 / 82** (80.5%) |           **62 / 82** (75.6%) |               15 / 82 (18.3%) |               **79 / 82** (96.3%) | Morsel **14**, DuckDB 60, Stock-PD 3, Stock-Def 5, CH 0 | Morsel **15**, DuckDB 64, Stock-PD 3, CH 0 |

### Exec-Only vs. Register & Plan Breakdown (SF=10, 8c & 16c)

| Cores | Subset                  | Arm                   | Register Sum |   Plan Sum | Exec GeoMean |     Exec Sum | Total Exec CPU | Parquet `bytes_scanned` |
| ----: | ----------------------- | --------------------- | -----------: | ---------: | -----------: | -----------: | -------------: | ----------------------: |
|    8c | Full 99/99              | `stock_default`       |   1,247.4 ms | 2,118.4 ms |     462.4 ms | 156,118.0 ms |     1,113.53 s |             39,711.5 MB |
|    8c | Full 99/99              | `stock_pushdown`      |   1,254.5 ms | 2,067.5 ms |     358.2 ms |  78,430.7 ms |       493.82 s |             37,013.4 MB |
|    8c | Full 99/99              | **`morsel_pushdown`** |   1,247.7 ms | 1,722.8 ms |     273.4 ms |  57,076.8 ms |       405.82 s |             32,503.7 MB |
|    8c | Full 99/99              | `duckdb_default`      |            — |          — |            — |            — |       366.13 s |                       — |
|    8c | Non-degenerate 95/99    | `stock_default`       |   1,193.2 ms | 2,050.5 ms |     543.7 ms | 155,652.0 ms |     1,110.28 s |             39,282.6 MB |
|    8c | Non-degenerate 95/99    | `stock_pushdown`      |   1,200.0 ms | 2,002.6 ms |     423.2 ms |  78,293.7 ms |       492.93 s |             36,876.9 MB |
|    8c | Non-degenerate 95/99    | **`morsel_pushdown`** |   1,193.3 ms | 1,663.3 ms |     330.9 ms |  56,930.6 ms |       404.95 s |             32,368.1 MB |
|    8c | Non-degenerate 95/99    | `duckdb_default`      |            — |          — |            — |            — |       364.10 s |                       — |
|    8c | ClickHouse-compat 85/99 | `stock_default`       |   1,093.2 ms | 1,792.8 ms |     496.6 ms | 147,560.8 ms |     1,051.18 s |             36,161.2 MB |
|    8c | ClickHouse-compat 85/99 | `stock_pushdown`      |   1,102.0 ms | 1,746.0 ms |     380.4 ms |  71,034.5 ms |       442.66 s |             33,523.7 MB |
|    8c | ClickHouse-compat 85/99 | **`morsel_pushdown`** |   1,097.0 ms | 1,488.4 ms |     296.0 ms |  52,332.1 ms |       372.56 s |             29,825.3 MB |
|    8c | ClickHouse-compat 85/99 | `duckdb_default`      |            — |          — |            — |            — |       340.36 s |                       — |
|    8c | ClickHouse-compat 85/99 | `clickhouse_default`  |   1,432.0 ms |          — |     567.4 ms |  87,780.0 ms |              — |                       — |
|   16c | Full 99/99              | `stock_default`       |   1,273.6 ms | 2,130.4 ms |     310.2 ms |  94,266.5 ms |     1,154.99 s |             39,711.5 MB |
|   16c | Full 99/99              | `stock_pushdown`      |   1,270.9 ms | 2,075.0 ms |     250.2 ms |  52,406.2 ms |       515.42 s |             37,013.4 MB |
|   16c | Full 99/99              | **`morsel_pushdown`** |   1,273.9 ms | 1,703.5 ms |     186.6 ms |  36,463.1 ms |       432.86 s |             32,502.8 MB |
|   16c | Full 99/99              | `duckdb_default`      |            — |          — |            — |            — |       384.57 s |                       — |
|   16c | Non-degenerate 95/99    | `stock_default`       |   1,218.0 ms | 2,063.6 ms |     355.9 ms |  93,975.0 ms |     1,151.55 s |             39,282.6 MB |
|   16c | Non-degenerate 95/99    | `stock_pushdown`      |   1,216.0 ms | 2,010.1 ms |     287.9 ms |  52,300.3 ms |       514.40 s |             36,876.9 MB |
|   16c | Non-degenerate 95/99    | **`morsel_pushdown`** |   1,218.6 ms | 1,646.1 ms |     222.9 ms |  36,365.9 ms |       431.98 s |             32,367.2 MB |
|   16c | Non-degenerate 95/99    | `duckdb_default`      |            — |          — |            — |            — |       381.54 s |                       — |
|   16c | ClickHouse-compat 85/99 | `stock_default`       |   1,116.3 ms | 1,799.8 ms |     332.4 ms |  89,043.9 ms |     1,088.48 s |             36,161.2 MB |
|   16c | ClickHouse-compat 85/99 | `stock_pushdown`      |   1,115.1 ms | 1,753.4 ms |     265.2 ms |  47,814.6 ms |       460.77 s |             33,523.7 MB |
|   16c | ClickHouse-compat 85/99 | **`morsel_pushdown`** |   1,116.5 ms | 1,469.9 ms |     201.8 ms |  33,450.8 ms |       398.44 s |             29,824.5 MB |
|   16c | ClickHouse-compat 85/99 | `duckdb_default`      |            — |          — |            — |            — |       356.54 s |                       — |
|   16c | ClickHouse-compat 85/99 | `clickhouse_default`  |   1,437.0 ms |          — |     417.8 ms |  63,142.0 ms |              — |                       — |

## Wave 7 Before/After SF=1 Delta & 10× SF=1 → SF=10 Scaling (Same Host `rob-tandy-dduck2`)

To separate Wave 7's gains (`#256`–`#259`: 7A general CSE, 7B cardinality-aware
join build selection, 7C `WindowTopN` & hierarchical `ROLLUP`, 7D concurrent
`Source::Union` fan-in) from the 10× data scale jump, we also ran a fresh
post-Wave-7 **SF=1 99/99 8-core warm-cache check** (`1 warmup + 3 repeats`,
`taskset -c 0-7`, `2,376 / 2,376` `mincore` 100%, `0` spills) on the exact same
`rob-tandy-dduck2` host and `285c7a503` binary:

### 1. Same-Host SF=1 Pre-Wave-7 (`#249`) vs. Post-Wave-7 (8 Pinned Cores)

| Subset (SF=1, 8c)    | Arm                   | Pre-Wave-7 `#249` GM (Sum) |   Post-Wave-7 GM (Sum) |                             Wave-7 Delta | Post-W7 vs. DuckDB (GM / Sum) | Post-W7 Exec CPU |
| -------------------- | --------------------- | -------------------------: | ---------------------: | ---------------------------------------: | ----------------------------: | ---------------: |
| Full 99/99           | `stock_default`       |      98.0 ms (17,731.1 ms) |  96.4 ms (17,513.6 ms) |                     1.02× GM / 1.01× Sum |                 1.29× / 1.81× |          90.50 s |
| Full 99/99           | `stock_pushdown`      |      87.0 ms (13,336.3 ms) |  86.1 ms (13,163.8 ms) |                     1.01× GM / 1.01× Sum |                 1.15× / 1.36× |          56.65 s |
| Full 99/99           | **`morsel_pushdown`** |      77.4 ms (11,836.2 ms) |   68.4 ms (9,199.5 ms) | **1.13× GM / 1.29× Sum (`-2,636.7 ms`)** |             **0.91× / 0.95×** |          38.90 s |
| Full 99/99           | `duckdb_default`      |       76.0 ms (9,810.7 ms) |   74.8 ms (9,690.0 ms) |                     1.02× GM / 1.01× Sum |                 1.00× / 1.00× |          45.55 s |
| Non-degenerate 81/99 | `stock_default`       |     110.9 ms (15,086.6 ms) | 109.2 ms (14,948.4 ms) |                     1.02× GM / 1.01× Sum |                 1.40× / 1.92× |          77.60 s |
| Non-degenerate 81/99 | `stock_pushdown`      |     100.5 ms (11,529.7 ms) |  99.9 ms (11,436.3 ms) |                     1.01× GM / 1.01× Sum |                 1.28× / 1.47× |          49.35 s |
| Non-degenerate 81/99 | **`morsel_pushdown`** |      90.0 ms (10,297.5 ms) |   78.4 ms (7,854.0 ms) | **1.15× GM / 1.31× Sum (`-2,443.5 ms`)** |             **1.01× / 1.01×** |          33.82 s |
| Non-degenerate 81/99 | `duckdb_default`      |       78.7 ms (7,835.9 ms) |   77.9 ms (7,802.4 ms) |                     1.01× GM / 1.00× Sum |                 1.00× / 1.00× |          36.11 s |

Baseline arms shifted `≤ 1.6%` between `#249` and `#262` (confirming quiet,
repeatable host measurements), while **`morsel_pushdown` dropped `−2,636.7 ms`
(`1.29×` faster Sum, `1.13×` faster GM)** on Full 99/99 SF=1 — overtaking DuckDB
`2.0.1` on both GeoMean (`0.91×`) and Sum (`0.95×`, winning `49 / 99`), slashing
total Exec CPU from `52.21 s` to **`38.90 s` (`−25.5%`, `14.6%` less CPU than
DuckDB `45.55 s`)**, cutting `bytes_scanned` from `3,109.9 MB` to **`2,528.3 MB`
(`−18.7%`)**, and eliminating `morsel_output_wait_ms` (`305.9` → `0.00 ms`).
Highlighted same-host SF=1 Wave-7 wins: `q04` (`785.6 → 254.1 ms`, `3.09×`),
`q22` (`272.7 → 88.2 ms`, `3.09×`), `q64` (`528.4 → 191.0 ms`, `2.77×`), `q11`
(`437.9 → 178.7 ms`, `2.45×`), `q84` (`102.8 → 45.6 ms`, `2.25×`), `q74`
(`273.2 → 122.7 ms`, `2.23×`), `q31` (`217.4 → 102.7 ms`, `2.12×`), `q75`
(`241.2 → 140.5 ms`, `1.72×`), `q67` (`279.8 → 187.6 ms`, `1.49×`), and `q95`
(`166.0 → 116.8 ms`, `1.42×`).

### 2. 10× Data Scaling: SF=1 → SF=10 (8 Pinned Cores, Post-Wave-7)

| Arm                   | Full 99/99 SF=1 GM (Sum) | Full 99/99 SF=10 GM (Sum) | SF=10 / SF=1 (GM / Sum) | Non-degen 95/99 SF=10 / SF=1 (GM / Sum) |
| --------------------- | -----------------------: | ------------------------: | ----------------------: | --------------------------------------: |
| `stock_default`       |    96.4 ms (17,513.6 ms) |   539.1 ms (159,491.6 ms) |           5.59× / 9.11× |                           5.89× / 9.17× |
| `stock_pushdown`      |    86.1 ms (13,163.8 ms) |    425.8 ms (81,760.4 ms) |           4.95× / 6.21× |                           5.21× / 6.26× |
| **`morsel_pushdown`** |     68.4 ms (9,199.5 ms) |    339.5 ms (60,055.3 ms) |           4.96× / 6.53× |                           5.21× / 6.59× |
| `duckdb_default`      |     74.8 ms (9,690.0 ms) |    297.4 ms (51,799.6 ms) |           3.98× / 5.35× |                           4.12× / 5.45× |

At 10× data scale (9.79× total rows, 10.02× Parquet bytes, and 14 previously
degenerate SF=1 queries now returning full non-empty results), fixed
register+plan overhead (`~3.0 s` across 99 queries) amortizes sharply while
execution work scales cleanly: `morsel_pushdown` scales **`4.96×` GM / `6.53×`
Sum** vs. `stock_default`'s `5.59×` GM / `9.11×` Sum — widening Morsel's lead
over `stock_default` from `1.90×` Sum at SF=1 to **`2.66×` Sum at SF=10** —
while Morsel's lead over `stock_pushdown` narrows slightly from `0.79×` GM /
`0.70×` Sum at SF=1 to **`0.80×` GM / `0.73×` Sum** at SF=10 (`60.1 s` vs.
`81.8 s`), as `stock_pushdown` scales `4.95×` GM / `6.21×` Sum vs. Morsel's
`4.96×` GM / `6.53×` Sum.

## Environment, Deterministic SF=10 Dataset Layout, and Reproduction Commands

### Host, Versions, and Controls

- **Host:** `rob-tandy-dduck2` (`aarch64`, 16 ARM Neoverse-N1 cores, 61 GiB RAM,
  Ubuntu 24.04.5 LTS, Linux `7.0.0-1012-aws`)
- **Revision:** `285c7a5030d8a5aa8795cefb1c88c964c92523b7` (post-Wave 7, PR
  `#268` base)
- **Toolchain & Engines:** Rust `1.99.1` (`--profile release-nonlto`), DuckDB
  `2.0.1`, ClickHouse `ClickHouse local version 26.11.1.833 (official build).`,
  PyArrow `26.0.1`, Python `3.12.10`
- **Controls:** Fresh process per trial, counterbalanced alternating arm order
  across odd/even reps, batch size `8,192`, 1 warmup + 3 measured repeats,
  `taskset -c 0-7` (`cpu_affinity=[0..7]`) for 8c and full 16 cores
  (`cpu_affinity=[0..15]`) for 16c, `--cache warm` with pre- and post-trial
  Linux `mincore` asserting 100% 4 KiB page residency (`0` drops across
  `5,772 / 5,772` SF=10 checks), quiet host verified via pre/post
  `vmstat -y 1 3` (`98–100%` idle, `si=0`, `so=0`).
- **Peak generation memory:**
  `harness.py generate ~/.cache/morsel-tpcds-sf10 --sf 10 --row-group-size 131072`
  uses a temporary disk-backed DuckDB database and streaming row-group-sized
  Arrow-to-Parquet shard writer, keeping peak RSS (`VmHWM`) at **`7.06 GiB`**
  (11.6% of 61 GiB RAM).

### Deterministic SF=10 Dataset Layout (`--sf 10 --row-group-size 131072`)

| Table                    | Primary key ordering                         |  Files |            Rows | Row groups |     Parquet bytes |
| ------------------------ | -------------------------------------------- | -----: | --------------: | ---------: | ----------------: |
| `inventory`              | `inv_date_sk, inv_item_sk, inv_warehouse_sk` |     16 |     133,110,000 |      1,024 |       217,246,652 |
| `store_sales`            | `ss_item_sk, ss_ticket_number`               |     16 |      28,800,991 |        224 |     1,823,689,055 |
| `catalog_sales`          | `cs_item_sk, cs_order_number`                |     16 |      14,401,261 |        112 |     1,465,839,219 |
| `web_sales`              | `ws_item_sk, ws_order_number`                |     16 |       7,197,566 |         64 |       723,196,341 |
| `customer_demographics`  | `cd_demo_sk`                                 |      4 |       1,920,800 |         16 |         5,854,178 |
| `store_returns`          | `sr_item_sk, sr_ticket_number`               |      4 |       2,875,432 |         24 |       159,062,351 |
| `catalog_returns`        | `cr_item_sk, cr_order_number`                |      4 |       1,439,749 |         12 |       110,338,962 |
| `customer`               | `c_customer_sk`                              |      2 |         500,000 |          4 |        21,642,418 |
| `time_dim`               | `t_time_sk`                                  |      2 |          86,400 |          2 |           795,727 |
| `date_dim`               | `d_date_sk`                                  |      2 |          73,049 |          2 |         1,327,863 |
| `web_returns`            | `wr_item_sk, wr_order_number`                |      2 |         719,217 |          6 |        53,224,530 |
| `customer_address`       | `ca_address_sk`                              |      2 |         250,000 |          2 |         3,781,967 |
| `item`                   | `i_item_sk`                                  |      1 |         102,000 |          1 |         6,100,349 |
| `catalog_page`           | `cp_catalog_page_sk`                         |      1 |          12,000 |          1 |           439,363 |
| `household_demographics` | `hd_demo_sk`                                 |      1 |           7,200 |          1 |            27,094 |
| `promotion`              | `p_promo_sk`                                 |      1 |             500 |          1 |            23,995 |
| `reason`                 | `r_reason_sk`                                |      1 |              75 |          1 |             2,001 |
| `web_page`               | `wp_web_page_sk`                             |      1 |             200 |          1 |             7,367 |
| `web_site`               | `web_site_sk`                                |      1 |              42 |          1 |            12,601 |
| `income_band`            | `ib_income_band_sk`                          |      1 |              20 |          1 |             1,433 |
| `ship_mode`              | `sm_ship_mode_sk`                            |      1 |              20 |          1 |             2,664 |
| `store`                  | `s_store_sk`                                 |      1 |             102 |          1 |            16,782 |
| `call_center`            | `cc_call_center_sk`                          |      1 |              24 |          1 |            12,631 |
| `warehouse`              | `w_warehouse_sk`                             |      1 |              10 |          1 |             4,969 |
| **Total**                |                                              | **98** | **191,496,658** |  **1,504** | **4,592,650,512** |

### Reproduction Commands

Self-contained reproduction from the repository root on a Linux `aarch64` host
with `uv`, `taskset`, and the pinned Rust toolchain (existing cached ClickHouse
binaries and `~/.cache/morsel-tpcds-sf10` Parquet directories can be reused in
place):

```bash
set -euo pipefail
b=benchmarks/morsel_tpcds
work="$HOME/.cache/morsel-tpcds-262"
sf10="$HOME/.cache/morsel-tpcds-sf10"
mkdir -p "$work"
revision="285c7a5030d8a5aa8795cefb1c88c964c92523b7"

# 1. Reuse an existing ClickHouse static binary or install outside Git.
ch_bin="$HOME/.local/bin/clickhouse"
if [ ! -x "$ch_bin" ] && [ -x "$HOME/.cache/clickhouse/clickhouse" ]; then
  ch_bin="$HOME/.cache/clickhouse/clickhouse"
fi
if [ ! -x "$ch_bin" ]; then
  mkdir -p "$HOME/.local/bin"
  (cd "$HOME/.local/bin" && curl -fsSL https://clickhouse.com/ | sh)
  ch_bin="$HOME/.local/bin/clickhouse"
fi

# 2. Build detached release-nonlto runner at the pinned revision (zero workspace edits).
git worktree add --detach "$work/pinned" "$revision"
mkdir -p "$work/pinned/datafusion/core/examples"
cp "$b/tpcds_runner.rs" \
  "$work/pinned/datafusion/core/examples/morsel_tpcds_runner.rs"
(
  cd "$work/pinned"
  MORSEL_BENCH_REVISION="$revision" CARGO_TARGET_DIR="$work/target" \
    RUSTC_WRAPPER=sccache \
    cargo build --locked --profile release-nonlto -j 10 \
      -p datafusion --features math_expressions \
      --example morsel_tpcds_runner
)
runner="$work/target/release-nonlto/examples/morsel_tpcds_runner"

# 3. Create the pinned Python environment.
uv venv --python 3.12.10 "$work/venv"
uv pip install --python "$work/venv/bin/python" -r "$b/requirements.txt"
py="$work/venv/bin/python"

# 4. Run the fast deterministic --sf 0.01 unittest suite.
MORSEL_TPCDS_RUNNER="$runner" MORSEL_BENCH_REVISION="$revision" \
  CLICKHOUSE_BIN="$ch_bin" \
  "$py" -B -m unittest discover -s "$b" -v

# 5. Generate deterministic SF=10 Parquet (peak RSS ~7.06 GiB).
"$py" -B "$b/harness.py" generate "$sf10" --sf 10 --row-group-size 131072

# 6. Verify 99/99 admission, strict Stock parity, DuckDB parity, and ClickHouse compat.
taskset -c 0-7 "$py" -B "$b/harness.py" verify "$sf10" \
  --runner "$runner" --clickhouse-bin "$ch_bin" --threads 8 --timeout 300

# 7. Quiet-host SF=10 8-core 4-way warm-cache benchmark (1 warmup + 3 repeats).
vmstat -y 1 3
taskset -c 0-7 "$py" -B "$b/harness.py" bench "$sf10" \
  --runner "$runner" --revision "$revision" --clickhouse-bin "$ch_bin" \
  --threads 8 --timeout 300 --cache warm --warmups 1 --repeats 3 \
  > "$work/sf10_99q_8c_warm.jsonl"
vmstat -y 1 3

# 8. Quiet-host SF=10 16-core 4-way warm-cache benchmark (1 warmup + 3 repeats).
vmstat -y 1 3
"$py" -B "$b/harness.py" bench "$sf10" \
  --runner "$runner" --revision "$revision" --clickhouse-bin "$ch_bin" \
  --threads 16 --timeout 300 --cache warm --warmups 1 --repeats 3 \
  > "$work/sf10_99q_16c_warm.jsonl"
vmstat -y 1 3

# 9. Post-Wave-7 SF=1 8-core delta check on the same host.
"$py" -B "$b/harness.py" generate "$work/tpcds_sf1" --sf 1 --row-group-size 131072
taskset -c 0-7 "$py" -B "$b/harness.py" bench "$work/tpcds_sf1" \
  --runner "$runner" --revision "$revision" --threads 8 --timeout 120 \
  --cache warm --warmups 1 --repeats 3 \
  --arms stock_default,stock_pushdown,morsel_pushdown,duckdb_default \
  > "$work/sf1_99q_8c_postwave7_warm.jsonl"

# 10. Clean up temporary detached worktree.
git worktree remove --force "$work/pinned"
```

## Standout Morsel Wins & Scaling Highlights (SF=10)

- **vs. `stock_default` (8c, non-degenerate 95):** `q72` (**`33.09×`**:
  `1,719.6` vs. `56,896.5 ms`), `q88` (**`4.59×`**: `286.3` vs. `1,313.1 ms`),
  `q64` (**`4.04×`**: `951.5` vs. `3,844.8 ms`), `q22` (**`3.80×`**: `1,025.9`
  vs. `3,893.5 ms`), `q95` (**`3.70×`**: `444.4` vs. `1,644.6 ms`), `q03`
  (**`3.69×`**: `76.3` vs. `281.6 ms`), `q15` (**`3.67×`**: `182.5` vs.
  `670.1 ms`), `q74` (**`3.34×`**: `827.6` vs. `2,762.5 ms`), `q78`
  (**`3.31×`**: `2,024.4` vs. `6,703.6 ms`), `q11` (**`2.98×`**: `1,476.1` vs.
  `4,403.0 ms`).
- **vs. `stock_pushdown` (8c, non-degenerate 95):** `q88` (**`5.35×`**: `286.3`
  vs. `1,531.0 ms`), `q22` (**`3.91×`**: `1,025.9` vs. `4,008.6 ms`), `q31`
  (**`3.19×`**: `534.1` vs. `1,702.5 ms`), `q78` (**`3.14×`**: `2,024.4` vs.
  `6,351.7 ms`), `q58` (**`2.84×`**: `256.7` vs. `730.0 ms`), `q21`
  (**`2.66×`**: `79.7` vs. `211.7 ms`), `q59` (**`2.52×`**: `628.5` vs.
  `1,582.9 ms`), `q02` (**`2.34×`**: `338.8` vs. `794.0 ms`), `q39`
  (**`2.34×`**: `596.8` vs. `1,395.7 ms`), `q95` (**`2.22×`**: `444.4` vs.
  `988.5 ms`).
- **vs. DuckDB `2.0.1` (8c, non-degenerate 95):** `q88` (**`4.33×`**: `286.3`
  vs. `1,240.9 ms`), `q27` (**`2.04×`**: `31.7` vs. `64.8 ms`), `q44`
  (**`1.99×`**: `281.3` vs. `560.2 ms`), `q23` (**`1.81×`**: `4,913.2` vs.
  `8,873.5 ms`), `q74` (**`1.50×`**: `827.6` vs. `1,242.4 ms`), `q90`
  (**`1.46×`**: `69.7` vs. `101.8 ms`), `q67` (**`1.22×`**: `1,799.2` vs.
  `2,187.7 ms`), `q95` (**`1.20×`**: `444.4` vs. `534.6 ms`), `q30`
  (**`1.20×`**: `103.3` vs. `123.6 ms`), `q18` (**`1.17×`**: `354.5` vs.
  `413.9 ms`).
- **vs. ClickHouse `26.11.1.833` (8c, non-degenerate 82):** `q37` (**`10.40×`**:
  `68.0` vs. `707.0 ms`), `q88` (**`7.22×`**: `286.3` vs. `2,068.0 ms`), `q82`
  (**`7.21×`**: `109.2` vs. `788.0 ms`), `q67` (**`5.93×`**: `1,799.2` vs.
  `10,670.0 ms`), `q27` (**`4.19×`**: `31.7` vs. `133.0 ms`), `q21`
  (**`4.03×`**: `79.7` vs. `321.0 ms`), `q90` (**`2.67×`**: `69.7` vs.
  `186.0 ms`), `q84` (**`2.66×`**: `76.7` vs. `204.0 ms`), `q31` (**`2.65×`**:
  `534.1` vs. `1,415.0 ms`), `q83` (**`2.63×`**: `92.9` vs. `244.0 ms`).
  ClickHouse beats Morsel on only `2 / 85` queries at 8c (`q28`, `q77`) and
  `3 / 85` at 16c (`q28`, `q51`, `q77`), and wins **`0 / 85`** outright #1.
- **Best 8c → 16c Morsel scaling (queries > 300 ms at 8c):** `q28` (`1.80×`),
  `q09` (`1.78×`), `q93` (`1.77×`), `q22` (`1.74×`), `q36` (`1.68×`), `q51`
  (`1.68×`), `q59` (`1.67×`), `q48` (`1.66×`), `q70` (`1.66×`), and `q23`
  (`1.64×`: `4,913.2 → 2,998.4 ms`, still **`1.69×` faster than DuckDB** at
  16c!).

## Full 99/99 SF=10 Per-Query Results (8c & 16c, Warm Cache, Medians in ms)

Legend: `†` = degenerate SF=10 result (`0` rows or single all-NULL/0 row: `q16`,
`q54`, `q61`, `q73`); `‡` = DataFusion PostgreSQL `INT / INT` division vs.
DuckDB float division (`q21`, `q34`, `q78`, `q83`; exact
`morsel_pushdown == stock_default` parity verified); `*` = executable ClickHouse
query with documented semantic parity note (`q02`, `q11`, `q17`, `q27`, `q31`,
`q36`, `q78`); `incompat` = documented ClickHouse SQL dialect incompatibility
(14 queries).

### Table 1: 8 Pinned Cores (`taskset -c 0-7`, `--threads 8`)

| Query                                 |   Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | M / Stock(def) | M / Stock(pd) | M / DuckDB |    M / CH |
| ------------------------------------- | -----: | -----------------: | ------------------: | -------------------: | ------------------: | ----------------------: | -------------: | ------------: | ---------: | --------: |
| `q01`                                 |    100 |              169.3 |               165.7 |            **106.5** |               101.5 |                incompat |          0.63× |         0.64× |      1.05× |         — |
| `q02`                                 |  2,513 |              742.8 |               794.0 |            **338.8** |               221.4 |                  478.0* |          0.46× |         0.43× |      1.53× |     0.71× |
| `q03`                                 |    100 |              281.6 |                80.3 |             **76.3** |                56.8 |                   115.0 |          0.27× |         0.95× |      1.34× |     0.66× |
| `q04`                                 |    100 |            7,758.0 |             2,642.4 |          **3,335.3** |             1,795.1 |                 4,751.0 |          0.43× |         1.26× |      1.86× |     0.70× |
| `q05`                                 |    100 |              831.3 |               552.4 |            **648.2** |               547.9 |                   799.0 |          0.78× |         1.17× |      1.18× |     0.81× |
| `q06`                                 |     51 |              611.1 |               326.9 |            **291.7** |               253.8 |                   345.0 |          0.48× |         0.89× |      1.15× |     0.85× |
| `q07`                                 |    100 |              676.4 |               444.7 |            **363.7** |               408.8 |                   783.0 |          0.54× |         0.82× |      0.89× |     0.46× |
| `q08`                                 |      8 |              289.9 |               286.7 |            **315.6** |               229.0 |                   322.0 |          1.09× |         1.10× |      1.38× |     0.98× |
| `q09`                                 |      1 |            1,799.4 |             1,983.6 |          **1,840.4** |             1,319.7 |                 1,884.0 |          1.02× |         0.93× |      1.39× |     0.98× |
| `q10`                                 |    100 |              336.0 |               449.0 |            **396.3** |               325.7 |                   570.0 |          1.18× |         0.88× |      1.22× |     0.70× |
| `q11`                                 |    100 |            4,403.0 |             1,728.7 |          **1,476.1** |               973.7 |                2,948.0* |          0.34× |         0.85× |      1.52× |     0.50× |
| `q12`                                 |    100 |              142.9 |               101.5 |            **112.3** |               104.7 |                   141.0 |          0.79× |         1.11× |      1.07× |     0.80× |
| `q13`                                 |      1 |            1,109.9 |               850.8 |            **775.0** |               621.1 |                   949.0 |          0.70× |         0.91× |      1.25× |     0.82× |
| `q14`                                 |    200 |            4,386.6 |             4,439.4 |          **2,517.4** |             2,288.4 |                 5,527.0 |          0.57× |         0.57× |      1.10× |     0.46× |
| `q15`                                 |    100 |              670.1 |               194.9 |            **182.5** |               198.3 |                   216.0 |          0.27× |         0.94× |      0.92× |     0.84× |
| `q16`†                                |      1 |               28.0 |                27.1 |             **25.0** |                96.4 |                incompat |          0.89× |         0.92× |      0.26× |         — |
| `q17`                                 |      3 |            1,168.7 |               534.3 |            **592.6** |               213.3 |                  749.0* |          0.51× |         1.11× |      2.78× |     0.79× |
| `q18`                                 |    100 |              780.5 |               420.7 |            **354.5** |               413.9 |                   653.0 |          0.45× |         0.84× |      0.86× |     0.54× |
| `q19`                                 |    100 |              390.8 |               261.5 |            **261.3** |               216.3 |                   362.0 |          0.67× |         1.00× |      1.21× |     0.72× |
| `q20`                                 |    100 |              203.9 |               131.8 |            **145.9** |               137.1 |                   170.0 |          0.72× |         1.11× |      1.06× |     0.86× |
| `q21`‡                                |    100 |              199.9 |               211.7 |             **79.7** |                77.3 |                   321.0 |          0.40× |         0.38× |      1.03× |     0.25× |
| `q22`                                 |    100 |            3,893.5 |             4,008.6 |          **1,025.9** |               547.7 |                 1,491.0 |          0.26× |         0.26× |      1.87× |     0.69× |
| `q23`                                 |      2 |           10,995.5 |             6,980.7 |          **4,913.2** |             8,873.5 |                 7,472.0 |          0.45× |         0.70× |      0.55× |     0.66× |
| `q24`                                 |      1 |            2,724.9 |             1,582.0 |          **1,309.2** |               875.3 |                 2,349.0 |          0.48× |         0.83× |      1.50× |     0.56× |
| `q25`                                 |      4 |            1,407.0 |               530.8 |            **645.8** |               257.9 |                   758.0 |          0.46× |         1.22× |      2.50× |     0.85× |
| `q26`                                 |    100 |              366.8 |               235.1 |            **200.9** |               216.3 |                   367.0 |          0.55× |         0.85× |      0.93× |     0.55× |
| `q27`                                 |      1 |               37.0 |                39.3 |             **31.7** |                64.8 |                  133.0* |          0.86× |         0.81× |      0.49× |     0.24× |
| `q28`                                 |      1 |            2,414.1 |             2,848.8 |          **2,318.3** |             1,176.2 |                 1,246.0 |          0.96× |         0.81× |      1.97× |     1.86× |
| `q29`                                 |      3 |            1,164.0 |               698.5 |            **851.2** |               280.4 |                   947.0 |          0.73× |         1.22× |      3.04× |     0.90× |
| `q30`                                 |    100 |              184.2 |               175.4 |            **103.3** |               123.6 |                   268.0 |          0.56× |         0.59× |      0.84× |     0.39× |
| `q31`                                 |    288 |            1,308.0 |             1,702.5 |            **534.1** |               497.8 |                1,415.0* |          0.41× |         0.31× |      1.07× |     0.38× |
| `q32`                                 |      1 |              198.4 |                99.2 |            **100.2** |                89.0 |                incompat |          0.51× |         1.01× |      1.13× |         — |
| `q33`                                 |    100 |              563.2 |               483.5 |            **464.8** |               439.6 |                   623.0 |          0.83× |         0.96× |      1.06× |     0.75× |
| `q34`‡                                |  2,305 |              412.6 |               547.6 |            **412.0** |               344.4 |                   537.0 |          1.00× |         0.75× |      1.20× |     0.77× |
| `q35`                                 |    100 |              486.3 |               625.2 |            **547.8** |               461.0 |                   732.0 |          1.13× |         0.88× |      1.19× |     0.75× |
| `q36`                                 |    100 |              519.5 |               710.0 |            **477.7** |               404.3 |                  615.0* |          0.92× |         0.67× |      1.18× |     0.78× |
| `q37`                                 |      3 |              121.0 |               102.8 |             **68.0** |                74.1 |                   707.0 |          0.56× |         0.66× |      0.92× |     0.10× |
| `q38`                                 |      1 |              694.5 |               856.2 |          **1,086.8** |               822.3 |                 1,332.0 |          1.56× |         1.27× |      1.32× |     0.82× |
| `q39`                                 |  1,715 |            1,262.5 |             1,395.7 |            **596.8** |               563.7 |                 1,248.0 |          0.47× |         0.43× |      1.06× |     0.48× |
| `q40`                                 |    100 |              438.6 |               209.5 |            **185.2** |               145.0 |                   251.0 |          0.42× |         0.88× |      1.28× |     0.74× |
| `q41`                                 |     42 |               51.8 |                45.4 |             **49.0** |                45.3 |                    86.0 |          0.94× |         1.08× |      1.08× |     0.57× |
| `q42`                                 |     11 |              215.2 |               134.6 |            **128.9** |               104.7 |                   153.0 |          0.60× |         0.96× |      1.23× |     0.84× |
| `q43`                                 |     33 |              265.4 |               418.0 |            **292.4** |               221.7 |                   467.0 |          1.10× |         0.70× |      1.32× |     0.63× |
| `q44`                                 |     10 |              656.6 |               535.4 |            **281.3** |               560.2 |                   477.0 |          0.43× |         0.53× |      0.50× |     0.59× |
| `q45`                                 |     36 |              352.1 |               200.1 |            **175.7** |               163.2 |                   203.0 |          0.50× |         0.88× |      1.08× |     0.87× |
| `q46`                                 |    100 |              883.5 |               692.3 |            **665.2** |               581.3 |                   776.0 |          0.75× |         0.96× |      1.14× |     0.86× |
| `q47`                                 |    100 |            1,643.1 |             1,780.4 |          **1,097.5** |               478.0 |                incompat |          0.67× |         0.62× |      2.30× |         — |
| `q48`                                 |      1 |              784.6 |               770.3 |            **751.7** |               546.1 |                   986.0 |          0.96× |         0.98× |      1.38× |     0.76× |
| `q49`                                 |     45 |            1,122.3 |               938.6 |            **951.0** |               664.4 |                 1,090.0 |          0.85× |         1.01× |      1.43× |     0.87× |
| `q50`                                 |     51 |              715.5 |               631.1 |            **548.5** |               435.4 |                incompat |          0.77× |         0.87× |      1.26× |         — |
| `q51`                                 |    100 |            1,287.0 |             1,319.6 |          **1,940.8** |             1,459.9 |                 1,942.0 |          1.51× |         1.47× |      1.33× |     1.00× |
| `q52`                                 |    100 |              219.6 |               133.0 |            **125.8** |               108.9 |                   152.0 |          0.57× |         0.95× |      1.16× |     0.83× |
| `q53`                                 |    100 |              242.6 |               163.9 |            **136.3** |                97.0 |                   277.0 |          0.56× |         0.83× |      1.41× |     0.49× |
| `q54`†                                |      0 |              501.1 |               171.4 |            **184.4** |               179.1 |                   319.0 |          0.37× |         1.08× |      1.03× |     0.58× |
| `q55`                                 |    100 |              215.2 |               122.2 |            **116.6** |               100.0 |                   138.0 |          0.54× |         0.95× |      1.17× |     0.84× |
| `q56`                                 |    100 |              568.0 |               441.9 |            **380.5** |               330.0 |                   480.0 |          0.67× |         0.86× |      1.15× |     0.79× |
| `q57`                                 |    100 |            1,065.0 |             1,041.9 |            **657.9** |               325.9 |                incompat |          0.62× |         0.63× |      2.02× |         — |
| `q58`                                 |      5 |              573.2 |               730.0 |            **256.7** |               282.6 |                incompat |          0.45× |         0.35× |      0.91× |         — |
| `q59`                                 |    100 |            1,337.6 |             1,582.9 |            **628.5** |               365.0 |                   917.0 |          0.47× |         0.40× |      1.72× |     0.69× |
| `q60`                                 |    100 |              580.7 |               488.1 |            **505.4** |               420.9 |                   655.0 |          0.87× |         1.04× |      1.20× |     0.77× |
| `q61`†                                |      1 |               34.6 |                33.9 |             **29.4** |               107.6 |                   121.0 |          0.85× |         0.87× |      0.27× |     0.24× |
| `q62`                                 |    100 |              151.1 |               175.6 |            **141.6** |                94.3 |                incompat |          0.94× |         0.81× |      1.50× |         — |
| `q63`                                 |    100 |              242.7 |               169.0 |            **135.4** |               102.1 |                   279.0 |          0.56× |         0.80× |      1.33× |     0.49× |
| `q64`                                 |     20 |            3,844.8 |               763.9 |            **951.5** |               822.1 |                 1,582.0 |          0.25× |         1.25× |      1.16× |     0.60× |
| `q65`                                 |    100 |              815.3 |             1,043.6 |            **487.7** |               510.3 |                   915.0 |          0.60× |         0.47× |      0.96× |     0.53× |
| `q66`                                 |     10 |              606.6 |               377.0 |            **363.9** |               334.8 |                incompat |          0.60× |         0.97× |      1.09× |         — |
| `q67`                                 |    100 |            1,803.5 |             1,959.7 |          **1,799.2** |             2,187.7 |                10,670.0 |          1.00× |         0.92× |      0.82× |     0.17× |
| `q68`                                 |    100 |            1,028.5 |               693.8 |            **613.8** |               620.7 |                   794.0 |          0.60× |         0.88× |      0.99× |     0.77× |
| `q69`                                 |    100 |              339.2 |               449.2 |            **410.0** |               344.3 |                   666.0 |          1.21× |         0.91× |      1.19× |     0.62× |
| `q70`                                 |      8 |            1,244.5 |             1,398.9 |            **652.5** |               405.1 |                   763.0 |          0.52× |         0.47× |      1.61× |     0.86× |
| `q71`                                 | 10,477 |              489.0 |               295.1 |            **326.5** |               301.8 |                   460.0 |          0.67× |         1.11× |      1.08× |     0.71× |
| `q72`                                 |    100 |           56,896.5 |             2,444.4 |          **1,719.6** |               825.3 |                 3,336.0 |          0.03× |         0.70× |      2.08× |     0.52× |
| `q73`†                                |      0 |               24.6 |                24.4 |             **21.6** |                82.4 |                    96.0 |          0.88× |         0.88× |      0.26× |     0.22× |
| `q74`                                 |    100 |            2,762.5 |             1,229.7 |            **827.6** |             1,242.4 |                 2,021.0 |          0.30× |         0.67× |      0.67× |     0.41× |
| `q75`                                 |    100 |            1,600.3 |             1,270.3 |            **877.6** |               769.2 |                incompat |          0.55× |         0.69× |      1.14× |         — |
| `q76`                                 |    100 |              477.7 |               479.5 |            **424.4** |               383.0 |                   428.0 |          0.89× |         0.89× |      1.11× |     0.99× |
| `q77`                                 |    100 |              761.0 |               812.1 |            **771.8** |               473.2 |                   623.0 |          1.01× |         0.95× |      1.63× |     1.24× |
| `q78`‡                                |    100 |            6,703.6 |             6,351.7 |          **2,024.4** |             1,347.4 |                2,077.0* |          0.30× |         0.32× |      1.50× |     0.97× |
| `q79`                                 |    100 |              868.1 |             1,038.0 |            **869.4** |               662.8 |                   943.0 |          1.00× |         0.84× |      1.31× |     0.92× |
| `q80`                                 |    100 |            1,782.8 |               769.8 |            **786.7** |               601.7 |                   862.0 |          0.44× |         1.02× |      1.31× |     0.91× |
| `q81`                                 |    100 |              184.0 |               210.4 |            **124.8** |               111.9 |                   269.0 |          0.68× |         0.59× |      1.12× |     0.46× |
| `q82`                                 |     10 |              165.6 |               178.0 |            **109.2** |                79.6 |                   788.0 |          0.66× |         0.61× |      1.37× |     0.14× |
| `q83`‡                                |    100 |              103.9 |               117.6 |             **92.9** |                83.3 |                   244.0 |          0.89× |         0.79× |      1.12× |     0.38× |
| `q84`                                 |    100 |               80.2 |                87.5 |             **76.7** |                75.4 |                   204.0 |          0.96× |         0.88× |      1.02× |     0.38× |
| `q85`                                 |     12 |              285.1 |               294.8 |            **259.0** |               203.9 |                   521.0 |          0.91× |         0.88× |      1.27× |     0.50× |
| `q86`                                 |    100 |              116.2 |               137.8 |             **90.7** |                88.1 |                   155.0 |          0.78× |         0.66× |      1.03× |     0.59× |
| `q87`                                 |      1 |              699.2 |               847.9 |          **1,019.7** |               856.1 |                 1,348.0 |          1.46× |         1.20× |      1.19× |     0.76× |
| `q88`                                 |      1 |            1,313.1 |             1,531.0 |            **286.3** |             1,240.9 |                 2,068.0 |          0.22× |         0.19× |      0.23× |     0.14× |
| `q89`                                 |    100 |              263.5 |               215.4 |            **205.7** |               151.1 |                   316.0 |          0.78× |         0.96× |      1.36× |     0.65× |
| `q90`                                 |      1 |              119.0 |               113.2 |             **69.7** |               101.8 |                   186.0 |          0.59× |         0.62× |      0.68× |     0.37× |
| `q91`                                 |     13 |               96.5 |                96.8 |             **88.0** |                73.4 |                   168.0 |          0.91× |         0.91× |      1.20× |     0.52× |
| `q92`                                 |      1 |              122.7 |                78.1 |             **74.6** |                73.4 |                incompat |          0.61× |         0.96× |      1.02× |         — |
| `q93`                                 |    100 |              776.6 |               784.3 |          **1,295.7** |               368.9 |                 1,304.0 |          1.67× |         1.65× |      3.51× |     0.99× |
| `q94`                                 |      1 |              233.4 |               188.5 |            **163.6** |               187.8 |                incompat |          0.70× |         0.87× |      0.87× |         — |
| `q95`                                 |      1 |            1,644.6 |               988.5 |            **444.4** |               534.6 |                incompat |          0.27× |         0.45× |      0.83× |         — |
| `q96`                                 |      1 |              204.9 |               241.0 |            **189.9** |               157.4 |                   289.0 |          0.93× |         0.79× |      1.21× |     0.66× |
| `q97`                                 |      1 |              531.1 |               556.4 |            **756.2** |               488.7 |                   782.0 |          1.42× |         1.36× |      1.55× |     0.97× |
| `q98`                                 | 15,070 |              336.1 |               195.0 |            **219.0** |               198.3 |                   242.0 |          0.65× |         1.12× |      1.10× |     0.91× |
| `q99`                                 |    100 |              286.8 |               318.0 |            **272.8** |               179.8 |                incompat |          0.95× |         0.86× |      1.52× |         — |
| **GeoMean (99/99 all)**               |      — |          **539.1** |           **425.8** |            **339.5** |           **297.4** |                       — |      **0.63×** |     **0.80×** |  **1.14×** |         — |
| **Sum (99/99 all)**                   |      — |      **159,491.6** |        **81,760.4** |         **60,055.3** |        **51,799.6** |                       — |      **0.38×** |     **0.73×** |  **1.16×** |         — |
| **GeoMean (95/99 non-degenerate)**    |      — |          **591.8** |           **468.4** |            **371.0** |           **310.0** |                       — |      **0.63×** |     **0.79×** |  **1.20×** |         — |
| **Sum (95/99 non-degenerate)**        |      — |      **158,903.3** |        **81,503.6** |         **59,795.0** |        **51,334.1** |                       — |      **0.38×** |     **0.73×** |  **1.16×** |         — |
| **GeoMean (85/99 ClickHouse-compat)** |      — |          **570.9** |           **445.1** |            **360.1** |           **313.1** |               **591.5** |      **0.63×** |     **0.81×** |  **1.15×** | **0.61×** |
| **Sum (85/99 ClickHouse-compat)**     |      — |      **150,453.6** |        **73,889.1** |         **54,924.5** |        **47,816.8** |            **89,212.0** |      **0.37×** |     **0.74×** |  **1.15×** | **0.62×** |
| **GeoMean (82/99 non-degen ∩ CH)**    |      — |          **614.8** |           **481.5** |            **387.4** |           **324.6** |               **621.3** |      **0.63×** |     **0.80×** |  **1.19×** | **0.62×** |
| **Sum (82/99 non-degen ∩ CH)**        |      — |      **149,893.3** |        **73,659.4** |         **54,689.2** |        **47,447.7** |            **88,676.0** |      **0.36×** |     **0.74×** |  **1.15×** | **0.62×** |

### Table 2: 16 Cores (`--threads 16`) & 8c → 16c Morsel Scaling

| Query                                 | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | M / Stock(def) | M / Stock(pd) | M / DuckDB |    M / CH | Morsel 8c→16c |
| ------------------------------------- | -----------------: | ------------------: | -------------------: | ------------------: | ----------------------: | -------------: | ------------: | ---------: | --------: | ------------: |
| `q01`                                 |              156.6 |               172.4 |             **98.0** |                93.8 |                incompat |          0.63× |         0.57× |      1.04× |         — |         1.09× |
| `q02`                                 |              527.5 |               503.4 |            **227.2** |               143.0 |                  321.0* |          0.43× |         0.45× |      1.59× |     0.71× |         1.49× |
| `q03`                                 |              186.2 |                66.2 |             **55.6** |                44.0 |                   100.0 |          0.30× |         0.84× |      1.26× |     0.56× |         1.37× |
| `q04`                                 |            4,573.8 |             1,765.6 |          **2,284.0** |             1,165.2 |                 3,051.0 |          0.50× |         1.29× |      1.96× |     0.75× |         1.46× |
| `q05`                                 |              523.1 |               359.8 |            **397.0** |               326.2 |                   564.0 |          0.76× |         1.10× |      1.22× |     0.70× |         1.63× |
| `q06`                                 |              375.3 |               226.7 |            **212.9** |               216.5 |                   267.0 |          0.57× |         0.94× |      0.98× |     0.80× |         1.37× |
| `q07`                                 |              398.9 |               269.5 |            **242.6** |               239.9 |                   482.0 |          0.61× |         0.90× |      1.01× |     0.50× |         1.50× |
| `q08`                                 |              220.1 |               219.2 |            **205.4** |               174.0 |                   236.0 |          0.93× |         0.94× |      1.18× |     0.87× |         1.54× |
| `q09`                                 |            1,013.4 |             1,120.0 |          **1,034.6** |               770.7 |                 1,073.0 |          1.02× |         0.92× |      1.34× |     0.96× |         1.78× |
| `q10`                                 |              225.8 |               329.0 |            **269.1** |               226.6 |                   413.0 |          1.19× |         0.82× |      1.19× |     0.65× |         1.47× |
| `q11`                                 |            2,507.1 |             1,145.0 |            **934.3** |               653.0 |                1,855.0* |          0.37× |         0.82× |      1.43× |     0.50× |         1.58× |
| `q12`                                 |              116.0 |                91.3 |             **99.4** |                89.6 |                   130.0 |          0.86× |         1.09× |      1.11× |     0.76× |         1.13× |
| `q13`                                 |              672.3 |               519.0 |            **492.5** |               388.8 |                   600.0 |          0.73× |         0.95× |      1.27× |     0.82× |         1.57× |
| `q14`                                 |            2,545.0 |             2,678.5 |          **1,610.0** |             1,322.1 |                 4,761.0 |          0.63× |         0.60× |      1.22× |     0.34× |         1.56× |
| `q15`                                 |              368.8 |               144.6 |            **136.5** |               155.4 |                   163.0 |          0.37× |         0.94× |      0.88× |     0.84× |         1.34× |
| `q16`†                                |               29.0 |                28.8 |             **24.8** |               105.6 |                incompat |          0.85× |         0.86× |      0.23× |         — |         1.01× |
| `q17`                                 |              757.4 |               362.7 |            **420.0** |               173.6 |                  562.0* |          0.55× |         1.16× |      2.42× |     0.75× |         1.41× |
| `q18`                                 |              568.8 |               303.9 |            **265.4** |               289.8 |                   493.0 |          0.47× |         0.87× |      0.92× |     0.54× |         1.34× |
| `q19`                                 |              258.3 |               185.8 |            **180.1** |               155.1 |                   273.0 |          0.70× |         0.97× |      1.16× |     0.66× |         1.45× |
| `q20`                                 |              155.2 |               109.2 |            **122.6** |               105.4 |                   147.0 |          0.79× |         1.12× |      1.16× |     0.83× |         1.19× |
| `q21`‡                                |              198.1 |               210.3 |             **70.9** |                57.8 |                   248.0 |          0.36× |         0.34× |      1.23× |     0.29× |         1.12× |
| `q22`                                 |            3,778.2 |             3,875.7 |            **588.0** |               319.9 |                 1,153.0 |          0.16× |         0.15× |      1.84× |     0.51× |         1.74× |
| `q23`                                 |            6,083.2 |             3,981.1 |          **2,998.4** |             5,056.4 |                 4,334.0 |          0.49× |         0.75× |      0.59× |     0.69× |         1.64× |
| `q24`                                 |            1,819.5 |             1,070.4 |            **880.6** |               559.9 |                 1,885.0 |          0.48× |         0.82× |      1.57× |     0.47× |         1.49× |
| `q25`                                 |              924.7 |               352.5 |            **416.5** |               181.8 |                   521.0 |          0.45× |         1.18× |      2.29× |     0.80× |         1.55× |
| `q26`                                 |              233.1 |               169.7 |            **137.9** |               147.8 |                   285.0 |          0.59× |         0.81× |      0.93× |     0.48× |         1.46× |
| `q27`                                 |               39.2 |                39.3 |             **28.0** |                65.4 |                  153.0* |          0.72× |         0.71× |      0.43× |     0.18× |         1.13× |
| `q28`                                 |            1,284.7 |             1,582.5 |          **1,286.1** |               654.8 |                   748.0 |          1.00× |         0.81× |      1.96× |     1.72× |         1.80× |
| `q29`                                 |              746.2 |               475.7 |            **602.0** |               178.5 |                   652.0 |          0.81× |         1.27× |      3.37× |     0.92× |         1.41× |
| `q30`                                 |              169.5 |               160.3 |            **104.8** |               122.3 |                   268.0 |          0.62× |         0.65× |      0.86× |     0.39× |         0.99× |
| `q31`                                 |              806.1 |             1,069.8 |            **335.5** |               324.4 |                  987.0* |          0.42× |         0.31× |      1.03× |     0.34× |         1.59× |
| `q32`                                 |              140.9 |                78.2 |             **73.4** |                72.3 |                incompat |          0.52× |         0.94× |      1.01× |         — |         1.37× |
| `q33`                                 |              360.8 |               302.5 |            **297.6** |               268.6 |                   433.0 |          0.82× |         0.98× |      1.11× |     0.69× |         1.56× |
| `q34`‡                                |              277.8 |               345.6 |            **258.7** |               216.5 |                   347.0 |          0.93× |         0.75× |      1.19× |     0.75× |         1.59× |
| `q35`                                 |              330.7 |               434.3 |            **400.4** |               306.5 |                   495.0 |          1.21× |         0.92× |      1.31× |     0.81× |         1.37× |
| `q36`                                 |              304.0 |               425.1 |            **283.8** |               265.3 |                  368.0* |          0.93× |         0.67× |      1.07× |     0.77× |         1.68× |
| `q37`                                 |              122.3 |               102.1 |             **63.3** |                69.0 |                   425.0 |          0.52× |         0.62× |      0.92× |     0.15× |         1.07× |
| `q38`                                 |              407.6 |               532.7 |            **683.5** |               470.5 |                   871.0 |          1.68× |         1.28× |      1.45× |     0.78× |         1.59× |
| `q39`                                 |            1,284.0 |             1,441.3 |            **396.8** |               366.4 |                   973.0 |          0.31× |         0.28× |      1.08× |     0.41× |         1.50× |
| `q40`                                 |              299.9 |               141.4 |            **127.4** |               106.0 |                   201.0 |          0.42× |         0.90× |      1.20× |     0.63× |         1.45× |
| `q41`                                 |               53.3 |                46.6 |             **49.4** |                48.5 |                    88.0 |          0.93× |         1.06× |      1.02× |     0.56× |         0.99× |
| `q42`                                 |              135.5 |                95.8 |             **91.4** |                76.3 |                   120.0 |          0.67× |         0.95× |      1.20× |     0.76× |         1.41× |
| `q43`                                 |              163.2 |               248.7 |            **178.1** |               130.4 |                   273.0 |          1.09× |         0.72× |      1.37× |     0.65× |         1.64× |
| `q44`                                 |              385.5 |               341.5 |            **200.7** |               333.9 |                   350.0 |          0.52× |         0.59× |      0.60× |     0.57× |         1.40× |
| `q45`                                 |              236.5 |               161.6 |            **138.1** |               143.0 |                   189.0 |          0.58× |         0.85× |      0.97× |     0.73× |         1.27× |
| `q46`                                 |              513.8 |               437.3 |            **436.1** |               350.7 |                   513.0 |          0.85× |         1.00× |      1.24× |     0.85× |         1.53× |
| `q47`                                 |            1,020.9 |             1,098.6 |            **688.3** |               318.1 |                incompat |          0.67× |         0.63× |      2.16× |         — |         1.59× |
| `q48`                                 |              480.9 |               478.6 |            **451.8** |               321.0 |                   596.0 |          0.94× |         0.94× |      1.41× |     0.76× |         1.66× |
| `q49`                                 |              715.0 |               577.5 |            **609.1** |               405.6 |                   723.0 |          0.85× |         1.05× |      1.50× |     0.84× |         1.56× |
| `q50`                                 |              472.8 |               387.1 |            **343.1** |               251.4 |                incompat |          0.73× |         0.89× |      1.36× |         — |         1.60× |
| `q51`                                 |              830.4 |               791.0 |          **1,153.9** |               810.4 |                 1,126.0 |          1.39× |         1.46× |      1.42× |     1.02× |         1.68× |
| `q52`                                 |              137.2 |                95.0 |             **90.9** |                74.4 |                   121.0 |          0.66× |         0.96× |      1.22× |     0.75× |         1.38× |
| `q53`                                 |              167.6 |               125.0 |            **100.3** |                77.8 |                   225.0 |          0.60× |         0.80× |      1.29× |     0.45× |         1.36× |
| `q54`†                                |              322.1 |               135.9 |            **134.6** |               137.1 |                   271.0 |          0.42× |         0.99× |      0.98× |     0.50× |         1.37× |
| `q55`                                 |              140.3 |                86.3 |             **79.0** |                69.1 |                   116.0 |          0.56× |         0.92× |      1.14× |     0.68× |         1.48× |
| `q56`                                 |              357.2 |               292.4 |            **262.8** |               242.5 |                   361.0 |          0.74× |         0.90× |      1.08× |     0.73× |         1.45× |
| `q57`                                 |              679.8 |               675.4 |            **423.1** |               206.5 |                incompat |          0.62× |         0.63× |      2.05× |         — |         1.55× |
| `q58`                                 |              365.2 |               466.3 |            **190.8** |               196.1 |                incompat |          0.52× |         0.41× |      0.97× |         — |         1.35× |
| `q59`                                 |              898.9 |               934.3 |            **376.5** |               222.3 |                   554.0 |          0.42× |         0.40× |      1.69× |     0.68× |         1.67× |
| `q60`                                 |              378.9 |               337.7 |            **329.9** |               265.1 |                   466.0 |          0.87× |         0.98× |      1.24× |     0.71× |         1.53× |
| `q61`†                                |               35.4 |                34.9 |             **29.1** |               110.7 |                   147.0 |          0.82× |         0.84× |      0.26× |     0.20× |         1.01× |
| `q62`                                 |              102.9 |               117.3 |             **99.1** |                65.2 |                incompat |          0.96× |         0.84× |      1.52× |         — |         1.43× |
| `q63`                                 |              155.6 |               117.0 |             **97.5** |                77.6 |                   197.0 |          0.63× |         0.83× |      1.26× |     0.49× |         1.39× |
| `q64`                                 |            2,557.8 |               672.9 |            **714.5** |               503.2 |                 1,276.0 |          0.28× |         1.06× |      1.42× |     0.56× |         1.33× |
| `q65`                                 |              527.8 |               651.4 |            **314.5** |               320.0 |                   589.0 |          0.60× |         0.48× |      0.98× |     0.53× |         1.55× |
| `q66`                                 |              399.2 |               267.4 |            **242.2** |               227.3 |                incompat |          0.61× |         0.91× |      1.07× |         — |         1.50× |
| `q67`                                 |            1,122.7 |             1,246.3 |          **1,184.9** |             1,240.9 |                 9,569.0 |          1.06× |         0.95× |      0.95× |     0.12× |         1.52× |
| `q68`                                 |              618.2 |               444.5 |            **390.3** |               365.5 |                   546.0 |          0.63× |         0.88× |      1.07× |     0.71× |         1.57× |
| `q69`                                 |              225.6 |               298.0 |            **287.7** |               231.6 |                   469.0 |          1.28× |         0.97× |      1.24× |     0.61× |         1.42× |
| `q70`                                 |              704.6 |               804.8 |            **392.5** |               236.3 |                   465.0 |          0.56× |         0.49× |      1.66× |     0.84× |         1.66× |
| `q71`                                 |              315.6 |               197.4 |            **212.2** |               201.0 |                   323.0 |          0.67× |         1.08× |      1.06× |     0.66× |         1.54× |
| `q72`                                 |           30,754.4 |             1,444.0 |          **1,596.0** |               573.5 |                 3,050.0 |          0.05× |         1.11× |      2.78× |     0.52× |         1.08× |
| `q73`†                                |               27.6 |                26.5 |             **21.7** |                84.8 |                   107.0 |          0.79× |         0.82× |      0.26× |     0.20× |         0.99× |
| `q74`                                 |            1,612.2 |               788.8 |            **533.8** |               724.6 |                 1,294.0 |          0.33× |         0.68× |      0.74× |     0.41× |         1.55× |
| `q75`                                 |              958.6 |               768.3 |            **566.5** |               540.8 |                incompat |          0.59× |         0.74× |      1.05× |         — |         1.55× |
| `q76`                                 |              291.1 |               318.8 |            **279.7** |               236.0 |                   300.0 |          0.96× |         0.88× |      1.19× |     0.93× |         1.52× |
| `q77`                                 |              428.4 |               492.9 |            **512.6** |               305.3 |                   471.0 |          1.20× |         1.04× |      1.68× |     1.09× |         1.51× |
| `q78`‡                                |            6,005.0 |             5,918.5 |          **1,288.4** |               834.5 |                1,354.0* |          0.21× |         0.22× |      1.54× |     0.95× |         1.57× |
| `q79`                                 |              534.2 |               640.0 |            **553.4** |               387.6 |                   580.0 |          1.04× |         0.86× |      1.43× |     0.95× |         1.57× |
| `q80`                                 |            1,117.9 |               514.8 |            **493.8** |               388.5 |                   612.0 |          0.44× |         0.96× |      1.27× |     0.81× |         1.59× |
| `q81`                                 |              165.6 |               179.9 |            **118.3** |                98.7 |                   273.0 |          0.71× |         0.66× |      1.20× |     0.43× |         1.06× |
| `q82`                                 |              172.4 |               182.0 |             **93.5** |                71.4 |                   492.0 |          0.54× |         0.51× |      1.31× |     0.19× |         1.17× |
| `q83`‡                                |               86.7 |               101.4 |             **88.4** |                79.0 |                   257.0 |          1.02× |         0.87× |      1.12× |     0.34× |         1.05× |
| `q84`                                 |               72.7 |                74.2 |             **69.5** |                69.4 |                   189.0 |          0.96× |         0.94× |      1.00× |     0.37× |         1.10× |
| `q85`                                 |              219.5 |               222.4 |            **216.1** |               149.0 |                   400.0 |          0.98× |         0.97× |      1.45× |     0.54× |         1.20× |
| `q86`                                 |               76.8 |                98.6 |             **70.3** |                69.1 |                   131.0 |          0.91× |         0.71× |      1.02× |     0.54× |         1.29× |
| `q87`                                 |              413.3 |               520.2 |            **664.0** |               498.6 |                   887.0 |          1.61× |         1.28× |      1.33× |     0.75× |         1.54× |
| `q88`                                 |              761.5 |               920.3 |            **189.6** |               735.0 |                 1,288.0 |          0.25× |         0.21× |      0.26× |     0.15× |         1.51× |
| `q89`                                 |              172.4 |               150.5 |            **158.2** |               102.4 |                   220.0 |          0.92× |         1.05× |      1.55× |     0.72× |         1.30× |
| `q90`                                 |               83.6 |                84.8 |             **56.8** |                72.9 |                   162.0 |          0.68× |         0.67× |      0.78× |     0.35× |         1.23× |
| `q91`                                 |               81.9 |                83.4 |             **83.0** |                70.6 |                   186.0 |          1.01× |         1.00× |      1.17× |     0.45× |         1.06× |
| `q92`                                 |               89.2 |                61.1 |             **57.3** |                59.1 |                incompat |          0.64× |         0.94× |      0.97× |         — |         1.30× |
| `q93`                                 |              555.3 |               499.8 |            **730.1** |               217.7 |                   914.0 |          1.31× |         1.46× |      3.35× |     0.80× |         1.77× |
| `q94`                                 |              168.7 |               144.5 |            **123.4** |               161.7 |                incompat |          0.73× |         0.85× |      0.76× |         — |         1.33× |
| `q95`                                 |              950.1 |               604.5 |            **308.8** |               354.9 |                incompat |          0.33× |         0.51× |      0.87× |         — |         1.44× |
| `q96`                                 |              131.3 |               158.2 |            **117.8** |               100.5 |                   197.0 |          0.90× |         0.74× |      1.17× |     0.60× |         1.61× |
| `q97`                                 |              336.6 |               356.9 |            **490.1** |               293.1 |                   518.0 |          1.46× |         1.37× |      1.67× |     0.95× |         1.54× |
| `q98`                                 |              225.0 |               149.4 |            **164.3** |               148.1 |                   186.0 |          0.73× |         1.10× |      1.11× |     0.88× |         1.33× |
| `q99`                                 |              177.5 |               200.6 |            **165.7** |               110.0 |                incompat |          0.93× |         0.83× |      1.51× |         — |         1.65× |
| **GeoMean (99/99 all)**               |          **369.3** |           **303.6** |            **240.6** |           **207.8** |                       — |      **0.65×** |     **0.79×** |  **1.16×** |         — |     **1.41×** |
| **Sum (99/99 all)**                   |       **97,678.8** |        **55,761.2** |         **39,448.9** |        **32,444.8** |                       — |      **0.40×** |     **0.71×** |  **1.22×** |         — |     **1.52×** |
| **GeoMean (95/99 non-degenerate)**    |          **400.2** |           **329.5** |            **260.0** |           **213.6** |                       — |      **0.65×** |     **0.79×** |  **1.22×** |         — |     **1.43×** |
| **Sum (95/99 non-degenerate)**        |       **97,264.7** |        **55,535.1** |         **39,238.8** |        **32,006.6** |                       — |      **0.40×** |     **0.71×** |  **1.23×** |         — |     **1.52×** |
| **GeoMean (85/99 ClickHouse-compat)** |          **390.5** |           **317.3** |            **254.8** |           **217.0** |               **440.0** |      **0.65×** |     **0.80×** |  **1.17×** | **0.58×** |     **1.41×** |
| **Sum (85/99 ClickHouse-compat)**     |       **91,967.3** |        **50,690.6** |         **36,044.5** |        **29,682.0** |            **64,579.0** |      **0.39×** |     **0.71×** |  **1.21×** | **0.56×** |     **1.52×** |
| **GeoMean (82/99 non-degen ∩ CH)**    |          **416.3** |           **339.5** |            **271.7** |           **222.5** |               **456.3** |      **0.65×** |     **0.80×** |  **1.22×** | **0.60×** |     **1.43×** |
| **Sum (82/99 non-degen ∩ CH)**        |       **91,582.2** |        **50,493.3** |         **35,859.0** |        **29,349.3** |            **64,054.0** |      **0.39×** |     **0.71×** |  **1.22×** | **0.56×** |     **1.53×** |

## `#138` Work/Wait Telemetry & Top Remaining SF=10 Optimization Opportunities

Across all **99** queries at SF=10, `#138` internal work/wait telemetry shows
strong parallel efficiency and near-zero backpressure:

- **8 Pinned Cores (`57,076.8 ms` Exec wall, `405.82 s` Exec CPU = `7.11×`
  effective cores / `88.9%` core utilization):**
  - `morsel_decode_work_ms`: **`230,900.5 ms`** (`56.9%` of Exec CPU)
  - `morsel_process_work_ms`: **`115,104.3 ms`** (`28.4%` of Exec CPU)
  - `morsel_join_combine_work_ms` + `morsel_join_finalize_work_ms`:
    **`562.2 + 1,400.6 = 1,962.7 ms`** (`0.48%` — Wave 7B eliminated the huge
    SF=1 join-finalize spikes!)
  - `morsel_sort_finalize_work_ms` + `morsel_topn_finalize_work_ms`:
    **`8.1 + 13.0 = 21.1 ms`** (negligible)
  - Unattributed Exec CPU (Window partition sort/eval + aggregate finalization +
    stage runtime): **`57,827.6 ms`** (`14.2%` of Exec CPU, down from `22.5%` at
    SF=1 pre-Wave-7)
  - Wait counters: `morsel_ready_wait_ms` = **`8,634.1 ms`**
    (`morsel_pending_io_ms` = `47,282.1 ms`); `morsel_output_wait_ms` =
    **`42.52 ms`** (**`0.00 ms` on 98 / 99 queries**, with `42.5 ms` solely on
    `q05` `union_2.union_1_probe`)
- **16 Cores (`36,463.1 ms` Exec wall, `432.86 s` Exec CPU = `11.87×` effective
  cores / `74.2%` core utilization):**
  - `morsel_decode_work_ms`: **`244,849.4 ms`** (`56.6%`),
    `morsel_process_work_ms`: **`133,736.7 ms`** (`30.9%`), join
    combine+finalize: **`1,783.8 ms`**, unattributed CPU: **`52,466.3 ms`**
    (`12.1%`), `morsel_ready_wait_ms`: **`22,703.0 ms`**,
    `morsel_output_wait_ms`: **`0.01 ms`** (`0.00 ms` across all 99 queries!).

### `#138` Telemetry on the Top 18 Remaining SF=10 Bottleneck Queries (8c & 16c)

The 18 non-degenerate queries below account for **`+10,738.7 ms`** (exceeding
the net `+8,460.9 ms` 95-query non-degenerate `morsel_pushdown − duckdb_default`
sum gap because Morsel beats DuckDB by `−3,960 ms` on `q23`, `−955 ms` on `q88`,
`−415 ms` on `q74`, `−389 ms` on `q67`, etc.):

| Query | 8c Morsel | 8c DuckDB |   8c Gap |       16c Morsel / DuckDB | 8c CPU ms | `decode` ms | `process` ms | `unattr` ms | `bytes_scanned` | Primary Bottleneck (Plan & `#138` Verified)                                                                                                                                                             |
| ----- | --------: | --------: | -------: | ------------------------: | --------: | ----------: | -----------: | ----------: | --------------: | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `q04` |   3,335.3 |   1,795.1 | +1,540.1 | 2,284.0 / 1,165.2 (1.96×) |    23,427 |       8,971 |       10,604 |       3,780 |      2,050.8 MB | `web_sales` CSE shared (`cse_2`), but `ss`/`cs` unmerged (differing projections & `>0` filter); `2,051 MB` scanned + 8-key wide agg                                                                     |
| `q28` |   2,318.3 |   1,176.2 | +1,142.1 |   1,286.1 / 654.8 (1.96×) |    17,984 |      15,951 |        1,477 |         557 |      1,079.5 MB | 6× unshared `store_sales` bucket scans (`15.95 s` decode on `1,080 MB`; scales `1.80×` to 16c)                                                                                                          |
| `q93` |   1,295.7 |     368.9 |   +926.8 |     730.1 / 217.7 (3.35×) |     9,860 |       2,504 |        6,998 |         327 |        371.4 MB | `store_sales LEFT JOIN store_returns` not simplified to `INNER` via `reason` (`2.88M` unfiltered build + `28.8M` probe)                                                                                 |
| `q72` |   1,719.6 |     825.3 |   +894.3 |   1,596.0 / 573.5 (2.78×) |    12,810 |       3,885 |        8,303 |         582 |        469.1 MB | 133.1M `inventory` probes unfiltered 14.4M `catalog_sales` build before `d_year`/`cd`/`hd` filters; bimodal at 8c (`1.67–1.72 s` fast vs. `2.65 s` slow; `1.08×` 8c→16c is a mode flip, see note below) |
| `q78` |   2,024.4 |   1,347.4 |   +677.0 |   1,288.4 / 834.5 (1.54×) |    14,184 |       5,881 |        6,268 |       1,962 |        812.2 MB | 3-fact outer join + wide-key aggregate (`5.88 s` decode + `6.27 s` process; still `3.14×` faster than `stock_pushdown`)                                                                                 |
| `q47` |   1,097.5 |     478.0 |   +619.5 |     688.3 / 318.1 (2.16×) |     7,695 |       3,713 |        2,538 |       1,411 |        248.9 MB | 3 Window stages (`1.41 s` unattributed CPU) + 2× unshared `store_sales` scan (`2.30×` vs. DuckDB, `1.62×` faster than `stock_pushdown`)                                                                 |
| `q29` |     851.2 |     280.4 |   +570.8 |     602.0 / 178.5 (3.37×) |     5,270 |       3,685 |          417 |       1,067 |        498.1 MB | 3-fact join builds unfiltered `store_returns` + `catalog_sales` and probes `store_sales` before selective `date_dim` filters                                                                            |
| `q09` |   1,840.4 |   1,319.7 |   +520.7 |   1,034.6 / 770.7 (1.34×) |    13,722 |      11,925 |          762 |       1,035 |      1,310.0 MB | 15× unshared `store_sales` bucket scans (`11.93 s` decode on `1,310 MB`; scales `1.78×` to 16c)                                                                                                         |
| `q11` |   1,476.1 |     973.7 |   +502.4 |     934.3 / 653.0 (1.43×) |    10,104 |       4,592 |        4,022 |       1,450 |        819.7 MB | 2-way UNION CTE (`store_sales` + `web_sales`) unmerged across differing projections (`820 MB` scanned)                                                                                                  |
| `q51` |   1,940.8 |   1,459.9 |   +480.9 |   1,153.9 / 810.4 (1.42×) |    13,531 |       1,737 |        2,092 |       9,690 |        127.5 MB | 3 running-frame Window stages (`9.69 s` unattributed CPU = `71.6%` of total CPU on `128 MB` scanned)                                                                                                    |
| `q22` |   1,025.9 |     547.7 |   +478.2 |     588.0 / 319.9 (1.84×) |     7,713 |         420 |        6,609 |         681 |         44.3 MB | 5-set `ROLLUP` over 4 string keys (`6.61 s` process on `44.3 MB`; `3.91×` faster than `stock_pushdown`, `1.74×` 8c→16c)                                                                                 |
| `q24` |   1,309.2 |     875.3 |   +433.9 |     880.6 / 559.9 (1.57×) |     8,802 |       6,561 |        1,357 |         756 |        741.8 MB | 2-statement multi-way `store_sales`/`store_returns` join (`6.56 s` decode on `742 MB`; `1.21×` faster than `stock_pushdown`)                                                                            |
| `q25` |     645.8 |     257.9 |   +387.9 |     416.5 / 181.8 (2.29×) |     4,247 |       3,703 |          141 |         383 |        532.0 MB | 3-fact join builds unfiltered `store_returns` + `catalog_sales` before selective `date_dim` (`d_moy=4`) filter                                                                                          |
| `q17` |     592.6 |     213.3 |   +379.2 |     420.0 / 173.6 (2.42×) |     3,840 |       3,368 |           81 |         369 |        467.5 MB | 3-fact join builds unfiltered `store_returns` + `catalog_sales` before `1998Q1` `date_dim` filter (`3.37 s` decode)                                                                                     |
| `q57` |     657.9 |     325.9 |   +332.0 |     423.1 / 206.5 (2.05×) |     4,310 |       1,277 |        1,719 |       1,276 |        124.3 MB | 3 Window stages (`1.28 s` unattributed CPU) + 2× unshared `catalog_sales` scan (`1.58×` faster than `stock_pushdown`)                                                                                   |
| `q77` |     771.8 |     473.2 |   +298.7 |     512.6 / 305.3 (1.68×) |     5,368 |       5,042 |           36 |         290 |        580.6 MB | 6-branch `UNION` + `ROLLUP` over 3 sales/returns pairs (`5.04 s` decode on `581 MB`)                                                                                                                    |
| `q49` |     951.0 |     664.4 |   +286.5 |     609.1 / 405.6 (1.50×) |     6,565 |       6,089 |           73 |         400 |        813.5 MB | 3-channel sales/returns `UNION` + `RANK() <= 10` (`6.09 s` decode on `814 MB`; `215 ms` `ready_wait`)                                                                                                   |
| `q97` |     756.2 |     488.7 |   +267.5 |     490.1 / 293.1 (1.67×) |     4,667 |       1,628 |        2,055 |         960 |        265.5 MB | Full outer join of two distinct `(customer, item)` aggregates (`2.06 s` process + `0.96 s` unattributed CPU)                                                                                            |

#### `q72` Bimodal Execution Note (Raw Scorecard Trials & 5-Repeat Check)

With the exact same plan and `469.1 MB` `bytes_scanned`, `q72`
`morsel_pushdown` is bimodal at 8 threads — landing either in a **fast mode**
(`~1.67–1.74 s`, `~12.4–12.9 s` CPU, `~8.1–8.3 s` `process_work_ms`, lower
`adaptive_row_filter_rgs`) or a **slow mode** (`~2.65–3.05 s`, `~20.1–23.4 s`
CPU, `~15.1–17.9 s` `process_work_ms`, higher `adaptive_row_filter_rgs`),
whereas all 16-thread trials ran in the `~20.2–22.4 s` CPU slow mode (and
`stock_pushdown` stayed rock-steady across every repeat):

| Run (SF=10 `q72`)     | Cores | Arm               | Raw Trial Wall Times (ms)                             | Median (ms) | CPU Range (s)                        | `process_work_ms` Range                | `adaptive_row_filter_rgs`      |
| --------------------- | ----: | ----------------- | ----------------------------------------------------- | ----------: | ------------------------------------ | -------------------------------------- | ------------------------------ |
| Scorecard (3 reps)    |    8c | `morsel_pushdown` | `1,668.3`, `1,719.6`, `2,645.0`                       | **1,719.6** | `12.36`, `12.81`, `20.14`            | `8,244`, `8,303`, `15,591`             | `60`, `154`, `240`             |
| Scorecard (3 reps)    |    8c | `stock_pushdown`  | `2,456.2`, `2,397.8`, `2,444.4`                       |     2,444.4 | `16.91–16.92`                        | —                                      | `0`                            |
| Scorecard (3 reps)    |   16c | `morsel_pushdown` | `1,714.1`, `1,520.1`, `1,596.0`                       | **1,596.0** | `22.23`, `20.97`, `22.37`            | `17,245`, `16,317`, `16,857`           | `815`, `319`, `578`            |
| Scorecard (3 reps)    |   16c | `stock_pushdown`  | `1,456.3`, `1,431.0`, `1,444.0`                       |     1,444.0 | `17.24–17.54`                        | —                                      | `0`                            |
| Dedicated 5-rep check |    8c | `morsel_pushdown` | `3,046.2`, `1,743.1`, `2,662.7`, `2,759.4`, `2,650.9` | **2,662.7** | `12.94` (fast); `20.28–23.36` (slow) | `8,106` (fast); `15,148–17,860` (slow) | `252` (fast); `275–686` (slow) |
| Dedicated 5-rep check |    8c | `stock_pushdown`  | `2,373.7`, `2,379.9`, `2,331.5`, `2,334.4`, `2,327.2` |     2,334.4 | `16.78–17.15`                        | —                                      | `0`                            |
| Dedicated 5-rep check |   16c | `morsel_pushdown` | `1,538.7`, `1,508.4`, `1,497.3`, `1,456.4`, `1,585.9` | **1,508.4** | `20.24–21.30`                        | `15,898–16,541`                        | `231–593`                      |
| Dedicated 5-rep check |   16c | `stock_pushdown`  | `1,452.8`, `1,397.3`, `1,487.4`, `1,445.0`, `1,428.1` |     1,445.0 | `17.21–17.37`                        | —                                      | `0`                            |

Consequently, both `q72`'s **`0.70×` vs. `stock_pushdown`** ratio at 8c
(`0.70×` in fast mode vs. `1.08–1.14×` in slow mode, matching 16c's
`1.04–1.11×`) and its **`1.08×` 8c→16c scaling** figure in Table 2 depend on
which mode a run hits: the `1.08×` reflects a **mode flip** (8c median in the
`~12.8 s` CPU fast mode vs. 16c consistently in the `~21–22 s` CPU slow mode),
whereas within the slow mode 8c→16c scales **`1.66×`** in the scorecard run
(`2,645.0 → 1,596.0 ms`) and **`1.77×`** in the 5-repeat rerun (`2,662.7 →
1,508.4 ms`).

### Ranked Post-Wave-7 Engineering Priorities (SF=10 Findings)

1. **Selective Join Reordering & `LEFT`→`INNER` / Semi-Join Pushdown (`q93`,
   `q72`, `q29`, `q25`, `q17` — `+3,159.0 ms` vs. DuckDB at 8c):** At SF=10,
   multi-fact join order becomes the single clearest opportunity: `q72` probes
   133.1M `inventory` rows into an unfiltered 14.4M-row `catalog_sales` build
   table before applying the selective `d_year`, `cd_marital_status`, and
   `hd_buy_potential` filters (leaving even its fast mode `2.08×` behind DuckDB
   and exposing bimodal probe-side `process_work_ms` / `adaptive_row_filter_rgs`
   sensitivity across `12–13 s` vs. `20–23 s` CPU modes, where the `1.08×`
   8c→16c headline is a mode flip rather than a scaling wall); `q93` builds all
   2.88M `store_returns` rows and probes 28.8M `store_sales` rows before
   applying the single-row `reason` filter; and `q29`/`q25`/`q17` build
   unfiltered `store_returns` and `catalog_sales` before probing `date_dim`.
   Filtering fact tables through selective dimension joins first (plus
   `LEFT`→`INNER` reduction when a downstream filter rejects NULLs, and
   stabilizing adaptive row-filter mode selection on `q72`) cuts build sizes
   `20–100×`.
2. **Generalized CTE / Multi-Branch Scan Sharing Across Differing Projections &
   Bucket Predicates (`q04`, `q28`, `q09`, `q11` — `+3,705.3 ms` vs. DuckDB at
   8c):** Wave 7A shared `web_sales` on `q04` (`Stage cse_2`), but `store_sales`
   and `catalog_sales` still scan twice (`2,051 MB` total) because year-1 and
   year-2 consumers differ in post-aggregate filter (`> 0`) and projected
   customer columns (`q11` has the same pattern). Likewise `q28` (`6×`
   `store_sales`, `1,080 MB`) and `q09` (`15×` `store_sales`, `1,310 MB`)
   re-decode identical Parquet columns across disjoint `ss_quantity` buckets.
3. **Running-Frame `Window` Fast-Path & `#138` Window Instrumentation (`q51`,
   `q47`, `q57` — `+1,432.4 ms` vs. DuckDB at 8c):** `q51` burns **`9.69 s`** of
   unattributed CPU (`71.6%` of total CPU on `127.5 MB` scanned) inside its 3
   running-frame `SUM`/`MAX` Window stages. A linear-pass running-frame
   evaluator (and dedicated `morsel_window_finalize_work_ms` metric) directly
   targets the largest remaining non-join compute gap.

## Cross-Engine Parity & Degenerate Query Shift (SF=1 → SF=10)

- **Stock DataFusion parity (`morsel_pushdown == stock_default` and
  `stock_pushdown == stock_default`):** **`99 / 99`** queries pass strict
  lossless Arrow IPC parity across every statement at both 8 and 16 threads.
- **DuckDB `2.0.1` parity:** **`95 / 99`** queries match DuckDB identically. The
  4 remaining queries (`q21`, `q34`, `q78`, `q83`) reflect DataFusion's
  PostgreSQL truncating `INT / INT` division vs. DuckDB's floating-point
  `INT / INT` promotion (with all three DataFusion arms verified identical).
  Notably, `q34` (`hd_dep_count / hd_vehicle_count > 1.2`) returned `0` rows at
  SF=1 (where `store` has 12 rows) and surfaces at SF=10 (`2,305` rows in
  DataFusion vs. `3,015` rows in DuckDB/ClickHouse).
- **Degenerate query reduction (`18 / 99` at SF=1 → `4 / 99` at SF=10):** **14
  queries** became non-degenerate at SF=10 (`q01`, `q08`, `q23`, `q24`, `q25`,
  `q29`, `q34`, `q37`, `q41`, `q43`, `q44`, `q46`, `q58`, `q68`), leaving only
  **4 degenerate queries** (`q16`, `q54`, `q61`, `q73`) and bringing the
  non-degenerate suite from `81 / 99` to **`95 / 99`** (`96.0%`).
- **ClickHouse `26.11.1.833` compatibility (`85 / 99` executable, `0` runtime
  errors, `14 / 99` dialect-incompatible):** Identical set to SF=1:
  - **14 dialect-incompatible queries:** `q01`, `q16`, `q32`, `q47`, `q50`,
    `q57`, `q58`, `q62`, `q66`, `q75`, `q92`, `q94`, `q95`, `q99`.
  - **7 executable queries with documented semantic parity notes (`*`):** `q02`,
    `q11`, `q17`, `q27`, `q31`, `q36`, `q78`; the other **`78 / 85`** executable
    ClickHouse queries match DuckDB and DataFusion identically.
