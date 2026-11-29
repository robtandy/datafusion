<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Morsel ClickBench 43-Query 4-Way Re-Scorecard Post Easy Wins (#239)

This scorecard re-runs the full **43-query 4-way ClickBench Parquet benchmark**
(`q0`–`q42`) on quiet `rob-tandy-dduck2` under the exact `#230` protocol
(`README.md` preserves the original `#230` baseline intact) after all three
ClickBench easy-win optimizations merged onto `morsel-execution`:

- **`#236` (PR `#241`, `899971323`):** Wide-projection `RowFilter` bypass &
  buffered offset-index loading ([fix_q23.md](fix_q23.md))
- **`#237` (PR `#243`, `05998f272`):** Dynamic TopN threshold pushdown into
  `NativeParquet` ([fix_topk_pushdown.md](fix_topk_pushdown.md))
- **`#238` (PR `#244`, `e971de92d`):** Early-stop `LimitedDistinct`,
  frozen-group `LimitedAggregate` with dynamic `IN` pushdown, and exact Parquet
  metadata folding ([fix_q0_q6_q17.md](fix_q0_q6_q17.md))

## Executive Summary

- **43-Query Total GeoMean — Morsel DataFusion is now #1 fastest of all 4
  engines:** **`morsel_pushdown`** (`morsel_mode=required`) drops from
  `154.1 ms` (`#230`) to **`136.4 ms`** (`136.421 ms`, **`−11.5%`**,
  **`1.13×` faster**), overtaking **ClickHouse `26.11.5.8`** (`142.8 ms`,
  **`0.96×`** / **`1.05×` faster**) and widening its lead over **DuckDB
  `2.0.1`** (`158.1 ms`, **`0.86×`** / **`1.16×` faster**), **Stock DataFusion
  `stock_pushdown`** (`161.8 ms`, **`0.84×`** / **`1.19×` faster**), and **Stock
  DataFusion `stock_default`** (`163.2 ms`, **`0.84×`** / **`1.20×` faster**).
- **43-Query & 41-Query Exec-Only GeoMean — Morsel DataFusion is also #1
  fastest of all 4 engines:** Excluding registration and planning,
  **`morsel_pushdown`** leads on **both** all 43 queries (**`88.3 ms`** vs.
  `stock_default` `98.9 ms` [`0.89×`], `stock_pushdown` `100.0 ms` [`0.88×`],
  `clickhouse_default` `121.0 ms` [`0.73×`], `duckdb_default` `152.4 ms`
  [`0.58×`]) **and** the 41 non-metadata-folded queries (`q0`, `q6` excluded:
  **`117.7 ms`** vs. `clickhouse_default` `130.0 ms` [`0.91×` / `1.10×` faster],
  `stock_default` `142.9 ms` [`0.82×`], `stock_pushdown` `144.6 ms` [`0.81×`],
  `duckdb_default` `166.3 ms` [`0.71×`]).
- **43-Query Total Sum — Morsel DataFusion ranks #2 overall (gap to ClickHouse
  cut by `45.6%`):** **`morsel_pushdown`** drops by **`−1,517.6 ms`**
  (`−12.4%`, `1.14×` faster) from `12,254.1 ms` to **`10,736.5 ms`**, widening
  its lead over **`stock_pushdown`** (`12,507.9 ms`, **`0.86×`**, `−1.77 s`),
  **`stock_default`** (`13,900.4 ms`, **`0.77×`**, `−3.16 s`), and **DuckDB
  `2.0.1`** (`14,295.8 ms`, **`0.75×`**, `−3.56 s`). **ClickHouse `26.11.5.8`**
  retains #1 on Total Sum at **`8,929.0 ms`** (`1.20×`, down from `1.37×` in
  `#230`), with a single regex-heavy query (`q28`: `+901.1 ms`) accounting for
  **`49.9%`** of the remaining `+1,807.5 ms` sum difference.
- **Pairwise query wins — Morsel now beats every competitor on a majority of
  queries:** `morsel_pushdown` beats **`stock_pushdown`** on **`34 / 43`** (plus
  1 tie on `q1` at `26.9 ms`, up from `31 / 43`), **`stock_default`** on
  **`32 / 43`** (up from `29 / 43`), **DuckDB `2.0.1`** on **`26 / 43`** (up
  from `22 / 43`), and **ClickHouse `26.11.5.8`** on **`22 / 43`** (up from
  `18 / 43`). Among all 5 arms, `morsel_pushdown` is outright #1 fastest on
  `14 / 43` queries (and `15 / 43` in the 4-way `morsel_pushdown` /
  `stock_pushdown` / `duckdb_default` / `clickhouse_default` comparison),
  sweeping **#1 fastest of all 4 engines** on `q23`, `q17`, `q24`, and `q26`.
- **100% admission, 100% 4-way Arrow parity, 100% `mincore`, zero spills:**
  `43 / 43` queries admitted under `morsel_mode=required` (`0` rejections on
  both the 20-file and 100-file datasets), `0` Arrow parity mismatches across
  all 5 arms, `661,990 / 661,990` 4 KiB pages resident before and after all
  `1,075` measured trials (`0` drops), `0` spills and `<= 0.000024 ms`
  `morsel_output_wait_ms` across all `215` measured Morsel trials, and `1.98%`
  median IQR/median spread on `morsel_pushdown`.

| Arm                                               | 43/43 Total GeoMean | 43/43 Total Sum | 43/43 Exec GeoMean | 41/41 Non-Meta Exec GM | Total Exec CPU | vs. `stock_pushdown` (GM / Sum) | vs. `duckdb_default` (GM / Sum) | vs. `clickhouse_default` (GM / Sum) |
| ------------------------------------------------- | ------------------: | --------------: | -----------------: | ---------------------: | -------------: | ------------------------------: | ------------------------------: | ----------------------------------: |
| **Morsel DataFusion (`morsel_pushdown`, `req`)**  |        **136.4 ms** | **10,736.5 ms** |        **88.3 ms** |           **117.7 ms** |    **61.02 s** |               **0.84× / 0.86×** |               **0.86× / 0.75×** |                   **0.96×** / 1.20× |
| **ClickHouse `26.11.5.8` (`clickhouse_default`)** |            142.8 ms |  **8,929.0 ms** |           121.0 ms |               130.0 ms |              — |               **0.88× / 0.71×** |               **0.90× / 0.62×** |                       1.00× / 1.00× |
| DuckDB `2.0.1` (`duckdb_default`)                 |            158.1 ms |     14,295.8 ms |           152.4 ms |               166.3 ms |        91.30 s |                   0.98× / 1.14× |                   1.00× / 1.00× |                       1.11× / 1.60× |
| Stock DataFusion (`stock_pushdown`, `off`)        |            161.8 ms |     12,507.9 ms |           100.0 ms |               144.6 ms |        71.58 s |                   1.00× / 1.00× |                   1.02× / 0.87× |                       1.13× / 1.40× |
| Stock DataFusion (`stock_default`, `off`)         |            163.2 ms |     13,900.4 ms |            98.9 ms |               142.9 ms |        80.40 s |                   1.01× / 1.11× |                   1.03× / 0.97× |                       1.14× / 1.56× |

## Before (`#230`) vs. After (`#239`) Easy-Win Deltas (`q23`, `q17`, `q24`, `q26`, `q6`, `q0`)

The 6 targeted queries saved **`1,558.5 ms`** on Morsel (`1,999.4 ms` →
`440.9 ms`), accounting for the entire **`−1,517.6 ms`** 43-query sum drop and
**`−17.7 ms`** GeoMean improvement, while the 37 non-targeted control queries
remained flat within noise (`+0.42%` GeoMean / `+0.40%` Sum) and unchanged
competitor baselines reproduced `#230` within `0.02%–1.0%` (`clickhouse_default`
`142.1 → 142.8 ms` GM / `8,931.0 → 8,929.0 ms` Sum; `duckdb_default`
`157.6 → 158.1 ms` GM / `14,260.3 → 14,295.8 ms` Sum).

| Query / Aggregate Metric                                                        | Optimization    | `#230` Morsel (ms) | `#239` Morsel (ms) |        Delta (ms / %) |   Speedup | `#239` Rank (of 5) | `#239` Morsel / Stock-PD | `#239` Morsel / DuckDB | `#239` Morsel / ClickHouse |
| ------------------------------------------------------------------------------- | --------------- | -----------------: | -----------------: | --------------------: | --------: | -----------------: | -----------------------: | ---------------------: | -------------------------: |
| **`q23`** (`SELECT * WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10`)    | `#236` + `#237` |            1,198.9 |          **214.3** |   **−984.6 (−82.1%)** | **5.59×** |           **#1/5** |                **0.82×** |              **0.59×** |                  **0.57×** |
| **`q17`** (`SELECT UserID, SearchPhrase, COUNT(*) GROUP BY ... LIMIT 10`)       | `#238`          |              523.3 |           **56.8** |   **−466.5 (−89.2%)** | **9.22×** |           **#1/5** |                **0.13×** |              **0.17×** |                  **0.39×** |
| **`q24`** (`SELECT SearchPhrase ... ORDER BY EventTime LIMIT 10`)               | `#237`          |              116.8 |           **65.8** |    **−51.0 (−43.7%)** | **1.78×** |           **#1/5** |                **0.90×** |              **0.64×** |                  **0.77×** |
| **`q26`** (`SELECT SearchPhrase ... ORDER BY EventTime, SearchPhrase LIMIT 10`) | `#237`          |              119.1 |           **69.5** |    **−49.6 (−41.7%)** | **1.71×** |           **#1/5** |                **0.73×** |              **0.65×** |                  **0.77×** |
| **`q6`** (`SELECT MIN(EventDate), MAX(EventDate) FROM hits`)                    | `#238`          |               22.9 |           **17.0** |     **−5.9 (−25.9%)** | **1.35×** |               #3/5 |                    1.01× |              **0.43×** |                  **0.40×** |
| **`q0`** (`SELECT COUNT(*) FROM hits`)                                          | `#238`          |               18.4 |           **17.5** |      **−0.9 (−5.0%)** | **1.05×** |               #3/5 |                    1.03× |              **0.85×** |                  **0.40×** |
| _37 non-targeted control queries (GeoMean)_                                     | _(control)_     |              159.6 |              160.3 |          +0.7 (+0.4%) |     1.00× |                  — |                        — |                      — |                          — |
| _37 non-targeted control queries (Sum)_                                         | _(control)_     |           10,254.6 |           10,295.7 |         +41.1 (+0.4%) |     1.00× |                  — |                        — |                      — |                          — |
| **43-Query Total GeoMean**                                                      | `#236`–`#238`   |              154.1 |          **136.4** |    **−17.7 (−11.5%)** | **1.13×** |           **#1/5** |                **0.84×** |              **0.86×** |                  **0.96×** |
| **43-Query Total Sum**                                                          | `#236`–`#238`   |           12,254.1 |       **10,736.5** | **−1,517.6 (−12.4%)** | **1.14×** |               #2/5 |                **0.86×** |              **0.75×** |                      1.20× |
| **43-Query Exec-Only GeoMean**                                                  | `#236`–`#238`   |              115.0 |           **88.3** |    **−26.7 (−23.2%)** | **1.30×** |           **#1/5** |                **0.88×** |              **0.58×** |                  **0.73×** |
| **41-Query Non-Meta Exec-Only GeoMean (`q0`, `q6` excluded)**                   | `#236`–`#238`   |              135.9 |          **117.7** |    **−18.2 (−13.4%)** | **1.15×** |           **#1/5** |                **0.81×** |              **0.71×** |                  **0.91×** |

### Internal Morsel Execution Metrics on the 6 Targeted Queries (`#239`)

| Query     | Morsel Exec (ms) | Stock-PD Exec (ms) | Morsel `bytes_scanned` | Stock-PD `bytes_scanned` | Morsel RGs Claimed (of 61) | `rf_rgs` / `bulk_rgs` | `decode_cpu` (ms) | `process_cpu` (ms) | Key Mechanism                                                                                                                                                                                 |
| --------- | ---------------: | -----------------: | ---------------------: | -----------------------: | -------------------------: | --------------------: | ----------------: | -----------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **`q23`** |       **195.83** |             238.50 |        **215,585,945** |              479,069,642 |                     **21** |              `21 / 0` |             405.9 |                1.0 | Wide-payload `RowFilter` bypass (`#236`) + live TopN `EventTime` pruning & 2-lane seeding (`#237`); scans `2.22×` fewer bytes than `stock_pushdown` and `12.4×` fewer than `#230` (`2.67 GB`) |
| **`q17`** |        **39.64** |             434.52 |         **44,825,563** |              112,942,503 |                     **49** |              `49 / 0` |             228.6 |                6.4 | Frozen-group `LimitedAggregateSink` + dynamic `IN` `RowFilter` (`#238`); cuts `bytes_scanned` by `60.3%` and `process_cpu` by `99.4%` (`1,147 → 6.4 ms`)                                      |
| **`q24`** |        **48.34** |              54.64 |             56,481,721 |               53,167,714 |                     **21** |              `2 / 19` |             251.1 |               12.3 | Dynamic TopN `EventTime` threshold pruning (`#237`); prunes `40 / 61` row groups (`−60.7%` bytes vs. `#230`'s `143.8 MB`)                                                                     |
| **`q26`** |        **52.04** |              77.31 |             58,409,832 |               57,584,080 |                     **22** |              `2 / 20` |             272.5 |               13.4 | Lexicographic multi-key TopN (`EventTime`, `SearchPhrase`) pushdown (`#237`); prunes `39 / 61` row groups (`−59.4%` bytes vs. `#230`'s `143.8 MB`)                                            |
| **`q6`**  |         **0.24** |               0.06 |                  **0** |                        0 |                      **0** |               `0 / 0` |               0.0 |                0.0 | Exact Parquet metadata folding through `EventDate` cast (`#238`); `Source::MetadataValues`, `0` RGs / `0` bytes; total (`17.0 ms`) dominated by `12.6 ms` register + `4.1 ms` plan            |
| **`q0`**  |         **0.25** |               0.05 |                  **0** |                        0 |                      **0** |               `0 / 0` |               0.0 |                0.0 | Exact Parquet row-count metadata folding (`#238`); `Source::MetadataValues`, `0` RGs / `0` bytes; total (`17.5 ms`) dominated by `13.3 ms` register + `3.9 ms` plan                           |

## Environment, Dataset Layout, Warm-Cache Evidence, and Reproduction

- **Host:** `rob-tandy-dduck2`, Ubuntu 24.04.5 LTS, Linux `7.0.0-1012-aws`, 16
  ARM Neoverse-N1 vCPUs (1 thread per core), 61 GiB RAM (`cgroup memory.max =
63.78 GiB`).
- **CPU pinning and threads:** `taskset -c 0-7` (8 dedicated logical CPUs),
  `--threads 8`, batch size `8,192`.
- **Host idle check (`vmstat -y 1 3`):** `92–93%` idle prior to launch
  (`82–87%` idle at launch tick) and `86–93%` idle immediately after completion
  (no concurrent builds or competing workloads).
- **Engine versions & build:**
  - DataFusion revision: `e971de92da83914aec4caac7eea93d63c1d55eff`
    (`release-nonlto`, `--locked --no-default-features --features
parquet,sql,datetime_expressions,string_expressions,unicode_expressions,regex_expressions`)
  - Rust `1.99.1` (`58cf8f9c3`, `aarch64-unknown-linux-gnu`), Cargo `1.99.1`
    (`5f94df478`)
  - DuckDB `2.0.1`, PyArrow `26.0.1`, NumPy `2.5.5`, Python `3.12.10`
  - ClickHouse `26.11.5.8 (official build)` (`v26.11.5.8-stable`, Linux `arm64`)
- **Dataset layout (identical 20-file official ClickBench partitioned subset as
  `#230`):**
  - `20` official partitioned Parquet files (`hits_0.parquet`..`hits_19.parquet`),
    `20,000,000` rows, `61` row groups, `105` columns, `2,711,471,866` bytes
    (`2.53 GiB`) on `/dev/mapper/vg_ws_ephemeral-volume1p1` (local EC2 NVMe
    Btrfs).
  - **`mincore` warm page cache:** **`661,990 / 661,990` (100.000%) 4 KiB pages
    resident** before and after all `1,075` measured trials (`0` residency
    drops).
- **Protocol:** Full 43-query 4-way Arrow IPC parity verification across all 5
  arms (`0` mismatches), followed by 1 unmeasured warmup round + 5 measured
  rounds per query/arm with alternating arm order (`1,075` measured trials).

### Exact Reproduction Commands

```bash
set -euo pipefail
work="/tmp/morsel-clickbench-239"
revision=$(git rev-parse HEAD)
git worktree add --detach "$work/pinned" "$revision"
mkdir -p "$work/pinned/datafusion/core/examples"
cp benchmarks/morsel_clickbench/clickbench_runner.rs \
  "$work/pinned/datafusion/core/examples/morsel_clickbench_runner.rs"
(
  cd "$work/pinned"
  MORSEL_BENCH_REVISION="$revision" CARGO_TARGET_DIR="$work/target" \
    RUSTC_WRAPPER=sccache \
    timeout --kill-after=20s 25m cargo build --locked --profile release-nonlto -j 10 \
      -p datafusion --no-default-features \
      --features parquet,sql,datetime_expressions,string_expressions,unicode_expressions,regex_expressions \
      --example morsel_clickbench_runner
)
runner="$work/target/release-nonlto/examples/morsel_clickbench_runner"
timeout 120s uv venv --python 3.12.10 "$work/venv"
timeout 180s uv pip install --python "$work/venv/bin/python" -r benchmarks/morsel_clickbench/requirements.txt
py="$work/venv/bin/python"
ch="$HOME/.cache/morsel-clickbench/bin/clickhouse"
data_dir="$HOME/.cache/morsel-clickbench/hits_20"

# 1. Unit + 50K-row 43-query 4-way smoke parity & rejection suite (12/12 tests)
MORSEL_CLICKBENCH_RUNNER="$runner" MORSEL_CLICKBENCH_CLICKHOUSE="$ch" \
  timeout 300s "$py" -B -m unittest discover -s benchmarks/morsel_clickbench -v

# 2. Morsel admission matrix on 20-file (and 100-file) datasets (43/43 admitted)
"$py" -B benchmarks/morsel_clickbench/harness.py plan-matrix "$data_dir" --runner "$runner" --threads 8

# 3. Full 43-query 4-way warm-cache benchmark on 8 pinned cores
vmstat -y 1 3
timeout --kill-after=15s 2400s taskset -c 0-7 "$py" -B benchmarks/morsel_clickbench/harness.py bench \
  "$data_dir" --runner "$runner" --clickhouse "$ch" --revision "$revision" \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  > "$work/clickbench_20_warm.jsonl"
vmstat -y 1 3
"$py" -B benchmarks/morsel_clickbench/harness.py summarize "$work/clickbench_20_warm.jsonl"
git worktree remove --force "$work/pinned"
```

## Full 43-Query 4-Way Warm-Cache Scorecard (Medians in ms, Total In-Process Query Time)

| Query                               | Rows | `#230` Morsel ms | `morsel_pushdown` ms | Morsel Δ vs `#230` | `stock_default` ms | `stock_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock-PD | Morsel / DuckDB | Morsel / ClickHouse |
| ----------------------------------- | ---: | ---------------: | -------------------: | -----------------: | -----------------: | ------------------: | ------------------: | ----------------------: | ----------------: | --------------: | ------------------: |
| **`q0`**                            |    1 |             18.4 |             **17.5** |  **−5.0% (1.05×)** |               17.0 |                16.9 |                20.6 |                    44.0 |             1.03x |           0.85x |               0.40x |
| `q1`                                |    1 |             25.1 |                 26.9 |              +7.4% |               27.1 |                26.9 |                26.3 |                    40.0 |             1.00x |           1.03x |               0.67x |
| `q2`                                |    1 |             38.9 |                 39.6 |              +1.8% |               41.6 |                40.7 |                46.6 |                    51.0 |             0.97x |           0.85x |               0.78x |
| `q3`                                |    1 |             42.2 |                 42.3 |              +0.2% |               41.9 |                41.8 |                50.7 |                    56.0 |             1.01x |           0.83x |               0.75x |
| `q4`                                |    1 |            147.3 |                144.7 |              −1.7% |              172.9 |               172.2 |               134.9 |                    72.0 |             0.84x |           1.07x |               2.01x |
| `q5`                                |    1 |            223.4 |                224.1 |              +0.3% |              252.2 |               248.3 |               219.3 |                   125.0 |             0.90x |           1.02x |               1.79x |
| **`q6`**                            |    1 |             22.9 |             **17.0** | **−25.9% (1.35×)** |               16.6 |                16.8 |                39.8 |                    42.0 |             1.01x |           0.43x |               0.40x |
| `q7`                                |   12 |             25.8 |                 26.4 |              +2.4% |               29.5 |                34.5 |                29.1 |                    45.0 |             0.77x |           0.91x |               0.59x |
| `q8`                                |   10 |            229.9 |                221.5 |              −3.7% |              239.6 |               234.4 |               182.4 |                   193.0 |             0.95x |           1.21x |               1.15x |
| `q9`                                |   10 |            259.7 |                277.9 |              +7.0% |              283.2 |               288.9 |               245.7 |                   239.0 |             0.96x |           1.13x |               1.16x |
| `q10`                               |   10 |             71.4 |                 71.1 |              −0.4% |               74.0 |                97.0 |                71.6 |                    84.0 |             0.73x |           0.99x |               0.85x |
| `q11`                               |   10 |             79.3 |                 78.0 |              −1.7% |               81.4 |               102.7 |                83.7 |                    94.0 |             0.76x |           0.93x |               0.83x |
| `q12`                               |   10 |            194.8 |                193.9 |              −0.5% |              251.1 |               238.8 |               220.5 |                   168.0 |             0.81x |           0.88x |               1.15x |
| `q13`                               |   10 |            343.4 |                341.5 |              −0.6% |              323.7 |               326.2 |               315.9 |                   216.0 |             1.05x |           1.08x |               1.58x |
| `q14`                               |   10 |            213.2 |                209.7 |              −1.6% |              247.8 |               258.1 |               241.8 |                   195.0 |             0.81x |           0.87x |               1.08x |
| `q15`                               |   10 |            131.1 |                129.4 |              −1.3% |              191.8 |               194.3 |               154.3 |                   100.0 |             0.67x |           0.84x |               1.29x |
| `q16`                               |   10 |            390.5 |                394.3 |              +1.0% |              460.1 |               464.1 |               393.3 |                   355.0 |             0.85x |           1.00x |               1.11x |
| **`q17`**                           |   10 |            523.3 |             **56.8** | **−89.2% (9.22×)** |              448.5 |               451.6 |               339.7 |                   147.0 |             0.13x |           0.17x |               0.39x |
| `q18`                               |   10 |            754.7 |                741.2 |              −1.8% |              947.9 |               948.9 |               711.5 |                   565.0 |             0.78x |           1.04x |               1.31x |
| `q19`                               |    0 |             40.6 |                 40.8 |              +0.5% |               37.5 |                44.3 |                30.1 |                    47.0 |             0.92x |           1.35x |               0.87x |
| `q20`                               |    1 |            283.9 |                283.4 |              −0.2% |              301.1 |               302.0 |               354.6 |                   311.0 |             0.94x |           0.80x |               0.91x |
| `q21`                               |   10 |            301.1 |                319.8 |              +6.2% |              297.6 |               387.6 |               322.8 |                   332.0 |             0.83x |           0.99x |               0.96x |
| `q22`                               |   10 |            653.1 |                673.1 |              +3.1% |              667.9 |               814.3 |               727.0 |                   527.0 |             0.83x |           0.93x |               1.28x |
| **`q23`**                           |   10 |          1,198.9 |            **214.3** | **−82.1% (5.59×)** |            1,966.8 |               260.9 |               364.9 |                   377.0 |             0.82x |           0.59x |               0.57x |
| **`q24`**                           |   10 |            116.8 |             **65.8** | **−43.7% (1.78×)** |               80.5 |                73.0 |               102.4 |                    85.0 |             0.90x |           0.64x |               0.77x |
| `q25`                               |   10 |             91.4 |                 85.7 |              −6.2% |              113.4 |               117.7 |               137.8 |                   157.0 |             0.73x |           0.62x |               0.55x |
| **`q26`**                           |   10 |            119.1 |             **69.5** | **−41.7% (1.71×)** |               82.2 |                95.7 |               106.5 |                    90.0 |             0.73x |           0.65x |               0.77x |
| `q27`                               |   25 |            267.1 |                266.1 |              −0.4% |              300.7 |               318.4 |               295.2 |                   227.0 |             0.84x |           0.90x |               1.17x |
| `q28`                               |   25 |          1,648.0 |              1,651.1 |              +0.2% |            1,814.3 |             1,820.9 |             4,711.4 |                   750.0 |             0.91x |           0.35x |               2.20x |
| `q29`                               |    1 |             48.2 |                 47.2 |              −2.1% |               55.9 |                57.3 |                67.2 |                    72.0 |             0.82x |           0.70x |               0.66x |
| `q30`                               |   10 |            176.1 |                181.2 |              +2.9% |              227.8 |               219.2 |               248.6 |                   204.0 |             0.83x |           0.73x |               0.89x |
| `q31`                               |   10 |            213.0 |                217.3 |              +2.0% |              237.1 |               231.8 |               282.3 |                   254.0 |             0.94x |           0.77x |               0.86x |
| `q32`                               |   10 |            844.3 |                855.9 |              +1.4% |              797.6 |               826.7 |               669.3 |                   813.0 |             1.04x |           1.28x |               1.05x |
| `q33`                               |   10 |            800.7 |                804.5 |              +0.5% |              879.7 |               864.8 |               718.7 |                   528.0 |             0.93x |           1.12x |               1.52x |
| `q34`                               |   10 |            812.7 |                800.9 |              −1.5% |              868.9 |               853.5 |               744.5 |                   529.0 |             0.94x |           1.08x |               1.51x |
| `q35`                               |   10 |            131.4 |                124.2 |              −5.5% |              192.9 |               193.0 |               153.2 |                    96.0 |             0.64x |           0.81x |               1.29x |
| `q36`                               |   10 |            155.5 |                155.9 |              +0.3% |              177.3 |               171.8 |               140.2 |                   128.0 |             0.91x |           1.11x |               1.22x |
| `q37`                               |   10 |             97.7 |                 97.7 |              +0.0% |               87.7 |                99.9 |               121.5 |                    91.0 |             0.98x |           0.80x |               1.07x |
| `q38`                               |   10 |             89.0 |                 90.9 |              +2.2% |               95.4 |                86.4 |                67.1 |                    77.0 |             1.05x |           1.36x |               1.18x |
| `q39`                               |   10 |            286.0 |                290.7 |              +1.6% |              339.8 |               320.9 |               273.3 |                   223.0 |             0.91x |           1.06x |               1.30x |
| `q40`                               |   10 |             52.4 |                 53.0 |              +1.2% |               44.8 |                52.3 |                40.8 |                    65.0 |             1.01x |           1.30x |               0.82x |
| `q41`                               |    0 |             50.4 |                 51.7 |              +2.6% |               43.3 |                49.4 |                38.9 |                    61.0 |             1.05x |           1.33x |               0.85x |
| `q42`                               |   10 |             41.3 |                 41.8 |              +1.3% |               41.9 |                42.9 |                49.7 |                    54.0 |             0.97x |           0.84x |               0.77x |
| **GeoMean (43/43 Morsel-admitted)** |    — |        **154.1** |            **136.4** | **−11.5% (1.13×)** |          **163.2** |           **161.8** |           **158.1** |               **142.8** |         **0.84x** |       **0.86x** |           **0.96x** |
| **Sum (43/43 Morsel-admitted)**     |    — |     **12,254.1** |         **10,736.5** | **−12.4% (1.14×)** |       **13,900.4** |        **12,507.9** |        **14,295.8** |             **8,929.0** |         **0.86x** |       **0.75x** |           **1.20x** |

## Execution-Only Geometric Mean Breakdown

Median per-query view/footer registration (`register_seconds`) across the 43
queries was `12.5–12.6 ms` for DataFusion (plus `4.8 ms` planning for Morsel,
`5.7–5.8 ms` for Stock), `3.2 ms` for DuckDB, and `15.0 ms` for ClickHouse.
Excluding registration and planning:

- **All 43 queries (`exec_seconds` GeoMean):** **`morsel_pushdown` = `88.3 ms`**
  (`#1` fastest — down from `115.0 ms` in `#230`, **`1.30×` faster**), ahead of
  `stock_default` (`98.9 ms`, `0.89×`), `stock_pushdown` (`100.0 ms`, `0.88×`),
  `clickhouse_default` (`121.0 ms`, `0.73×`), and `duckdb_default` (`152.4 ms`,
  `0.58×`). Metadata folding on `q0` (`0.25 ms` exec) and `q6` (`0.24 ms` exec)
  brought Morsel into parity with Stock's metadata folding while keeping native
  `MorselExec` admission (`Source::MetadataValues`).
- **41 non-metadata-folded queries (`q0`, `q6` excluded; `exec_seconds`
  GeoMean):** **`morsel_pushdown` = `117.7 ms`** (`#1` fastest — down from
  `135.9 ms` in `#230`, **`1.15×` faster**), beating **`clickhouse_default`**
  (`130.0 ms`, **`0.91×`**, **`1.10×` faster**), **`stock_default`**
  (`142.9 ms`, **`0.82×`**, `1.21×` faster), **`stock_pushdown`** (`144.6 ms`,
  **`0.81×`**, `1.23×` faster), and **`duckdb_default`** (`166.3 ms`,
  **`0.71×`**, `1.41×` faster).
- **43-query `exec_seconds` Sum:** `clickhouse_default` = `8,279.0 ms`,
  **`morsel_pushdown` = `9,964.7 ms`** (`1.20×` vs. ClickHouse, `0.85×` vs.
  `stock_pushdown` `11,701.3 ms`, `0.76×` vs. `stock_default` `13,080.6 ms`,
  `0.70×` vs. `duckdb_default` `14,156.4 ms`).

## Morsel Admission & Suite Verification

- **`morsel_mode=required` admission:** **`43 / 43` admitted (`0` rejections)**
  verified via `harness.py plan-matrix` on both the 20-file (20M-row) and
  100-file (100M-row) datasets.
- **4-way Arrow IPC parity:** `43 / 43` queries verified lossless Arrow parity
  across all 5 arms (`0` mismatches) immediately before timing.
- **Deterministic harness test suite:** `12 / 12` tests in
  `benchmarks/morsel_clickbench/test_harness.py` passed (`62.99 s`), including
  full 43-query 4-way 50K-row smoke parity, scaled `q27`/`q28`/`q41` threshold
  variants, negative `q28` newline-regex check, and warm/cold `mincore` tests.
- **Zero spills & zero backpressure:** `spill_count = 0` and
  `morsel_output_wait_ms <= 0.000024 ms` across all `215 / 215` measured
  `morsel_pushdown` trials.

## Remaining Gap Analysis vs. ClickHouse on Total Sum

With `#236`–`#238` complete, Morsel DataFusion leads ClickHouse `26.11.5.8` on
43-query Total GeoMean (`136.4` vs. `142.8 ms`), 43-query Exec-Only GeoMean
(`88.3` vs. `121.0 ms`), 41-query Non-Metadata Exec-Only GeoMean (`117.7` vs.
`130.0 ms`), and head-to-head query wins (`22 / 43`). Closing the remaining
`+1,807.5 ms` Total Sum gap (`10,736.5` vs. `8,929.0 ms`) concentrates heavily
in a handful of long-tail queries:

| Query | `morsel_pushdown` (ms) | `clickhouse_default` (ms) | Delta (ms) | Share of Sum Gap | Primary Bottleneck                                                                                                                                                                                  |
| ----- | ---------------------: | ------------------------: | ---------: | ---------------: | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `q28` |                1,651.1 |                     750.0 |     +901.1 |          `49.9%` | `REGEXP_REPLACE` throughput (`regex` crate vs. ClickHouse RE2 fast path)                                                                                                                            |
| `q33` |                  804.5 |                     528.0 |     +276.5 |          `15.3%` | High-cardinality single-string `GROUP BY "URL"` hash table                                                                                                                                          |
| `q34` |                  800.9 |                     529.0 |     +271.9 |          `15.0%` | High-cardinality `GROUP BY 1, "URL"` (redundant constant key + string hashing)                                                                                                                      |
| `q18` |                  741.2 |                     565.0 |     +176.2 |           `9.7%` | Multi-key high-cardinality `GROUP BY ("UserID", minute, "SearchPhrase")`                                                                                                                            |
| `q22` |                  673.1 |                     527.0 |     +146.1 |           `8.1%` | Filter `"Title" LIKE '%Google%' AND "URL" NOT LIKE '%.google.%' AND "SearchPhrase" <> ''` + `GROUP BY "SearchPhrase"` with `MIN("URL")`, `MIN("Title")`, `COUNT(*)`, and `COUNT(DISTINCT "UserID")` |
| `q13` |                  341.5 |                     216.0 |     +125.5 |           `6.9%` | `GROUP BY "SearchPhrase"` with `COUNT(DISTINCT "UserID")` (`WHERE "SearchPhrase" <> ''`)                                                                                                            |
| `q5`  |                  224.1 |                     125.0 |      +99.1 |           `5.5%` | `COUNT(DISTINCT "SearchPhrase")` (high-cardinality string distinct)                                                                                                                                 |
| `q4`  |                  144.7 |                      72.0 |      +72.7 |           `4.0%` | `COUNT(DISTINCT "UserID")` (`uniq` specialized hash set)                                                                                                                                            |

Notably, excluding just `q28` (`REGEXP_REPLACE`), the remaining 42-query sum gap
to ClickHouse is only `+906.4 ms` (`9,085.4` vs. `8,179.0 ms`, `1.11×`), while
Morsel's biggest individual wins over ClickHouse are `q23` (`−162.7 ms`,
`0.57×`), `q17` (`−90.2 ms`, `0.39×`), `q25` (`−71.3 ms`, `0.55×`), and `q31`
(`−36.7 ms`, `0.86×`).
