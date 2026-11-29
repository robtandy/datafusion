<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# TPC-H SF5 4-Way 22/22 Scorecard: Morsel DataFusion vs. Stock DataFusion vs. DuckDB 2.0.1 vs. ClickHouse 26.11 (#232)

This scorecard adds **ClickHouse (`clickhouse-local`, `clickhouse_default`)** as
a **4th engine** to our **22/22 standard TPC-H (`q1`–`q22`) Scale Factor 5
(`--sf 5`) Parquet benchmark suite** on quiet `rob-tandy-dduck2` (8 pinned ARM
Neoverse-N1 cores, verified 100% warm Linux page cache via `mincore`), comparing
**Morsel DataFusion (`morsel_pushdown`, `morsel_mode=required`)**, **Stock
DataFusion (`stock_default` and `stock_pushdown`, `morsel_mode=off`)**,
**DuckDB 2.0.1 (`duckdb_default`)**, and **ClickHouse `clickhouse local`
26.11.1.833 (`clickhouse_default`)** on the exact same multi-file SF5 Parquet
tables.

All existing scorecards (including Wave-6
[sf5_22q_wave6_scorecard.md](sf5_22q_wave6_scorecard.md)) remain preserved
intact.

## Executive Summary

- **Morsel DataFusion (`morsel_pushdown`, `morsel_mode=required`) ties DuckDB
  2.0.1 on 22/22 geometric mean (`303.5` vs. `303.5 ms`, `1.000×`, `−0.02 ms`),
  sweeps both Stock DataFusion arms `22 / 22`, and beats ClickHouse
  `clickhouse-local` 26.11.1.833 on `21 / 22` queries (`1.90×` faster geomean,
  `2.63×` faster sum):**
  - **22/22 Geometric Mean:** **`morsel_pushdown` `303.5 ms`** (`303.504 ms`)
    vs. **`duckdb_default` `303.5 ms`** (`303.525 ms`, **`1.000×`**,
    `−0.021 ms` / `−0.01%`) vs. **`stock_pushdown` `422.6 ms`** (**`0.72×`**,
    `1.39×` faster) vs. **`stock_default` `458.4 ms`** (**`0.66×`**, `1.51×`
    faster) vs. **`clickhouse_default` `577.0 ms`** (**`0.53×`**, **`1.90×`
    faster**).
  - **22/22 Sum of Medians:** **`duckdb_default` `7,683.3 ms`** vs.
    **`morsel_pushdown` `7,887.2 ms`** (`1.03×`, `+203.9 ms` / `+2.65%`) vs.
    **`stock_pushdown` `11,623.3 ms`** (**`0.68×`**, `1.47×` faster, `−3.74 s`)
    vs. **`stock_default` `12,937.2 ms`** (**`0.61×`**, `1.64×` faster,
    `−5.05 s`) vs. **`clickhouse_default` `20,747.0 ms`** (**`0.38×`**,
    **`2.63×` faster**, `−12.86 s`).
  - **Excluding ClickHouse's `q9` join-order outlier (`21 / 22` queries):**
    `morsel_pushdown` (`289.3 ms` GM / `7,055.3 ms` sum) and `duckdb_default`
    (`290.2 ms` GM / `6,904.8 ms` sum) remain **`1.76×` faster on geomean** and
    **`1.84–1.88×` faster on sum** than `clickhouse_default` (`509.7 ms` GM /
    `12,961.0 ms` sum).
  - **Total 22/22 Exec CPU work:** `morsel_pushdown` (`54.27 s`) and
    `duckdb_default` (`54.25 s`) consume virtually identical total CPU across
    all 22 queries (`0.04%` apart), vs. `stock_pushdown` (`76.89 s`),
    `stock_default` (`88.80 s`), and `clickhouse_default` (`102.42 s`).
- **4-Way Head-to-Head Query Wins:**
  - **Fastest engine overall per query:** **`morsel_pushdown` wins `12 / 22`**
    (`q3`, `q4`, `q7`, `q8`, `q11`, `q12`, `q13`, `q14`, `q16`, `q17`, `q20`,
    `q22`) and **`duckdb_default` wins `10 / 22`** (`q1`, `q2`, `q5`, `q6`,
    `q9`, `q10`, `q15`, `q18`, `q19`, `q21`).
  - **`morsel_pushdown` vs. each competitor:** beats `stock_default`
    **`22 / 22`**, beats `stock_pushdown` **`22 / 22`**, beats `duckdb_default`
    **`12 / 22`**, and beats `clickhouse_default` **`21 / 22`** (trailing
    ClickHouse only on scan-bound `q6`: `348.5` vs. `227.0 ms`).
  - **`clickhouse_default` strengths & Parquet-view bottlenecks:** ClickHouse's
    native C++ Parquet v3 reader (`input_format_parquet_use_native_reader_v3=1`)
    is very fast on scan/filter-bound `q6` (`227.0 ms`, beating Morsel and both
    Stock arms, matching DuckDB's `1,520 ms` CPU at `1,518 ms` CPU) and edges
    DuckDB on `q14` (`314.0` vs. `324.9 ms`) while beating `stock_default` on
    `9 / 22` queries (`q1`, `q6`, `q7`, `q8`, `q14`, `q15`, `q17`, `q18`,
    `q19`) and `stock_pushdown` on `5 / 22` (`q4`, `q6`, `q8`, `q15`, `q18`).
    However, on external `file('...', Parquet)` views (without MergeTree
    primary keys or pre-computed table statistics), ClickHouse's join planner
    sees `estimated no stats` and builds large right-side hash tables before
    selective dimension filters on multi-way joins (`q9` `7,786.0 ms`, `q5`
    `1,863.0 ms`, `q21` `1,630.0 ms`, `q11` `259.0 ms`), and does not apply
    Stage CSE on `q15` (`481` RGs / `606.3 MB` scanned vs. Morsel's `241` RGs /
    `303.5 MB`) or `q11` (`68` RGs / `70.5 MB` vs. Morsel's `34` RGs /
    `38.4 MB`).
- **100% Arrow IPC parity, 100% warm-cache `mincore`, zero spills:** All
  **`22 / 22`** standard TPC-H queries verified exact lossless Arrow IPC parity
  against **DuckDB 2.0.1** across all 5 arms at both `--sf 0.01` (`26 / 26`
  `morsel_tpch` unittests passing) and `--sf 5`, verified **100% `mincore` 4 KiB
  page residency before and after all `550 / 550` measured trials**, and
  recorded **`0` spills** and **`0.0 ms` `morsel_output_wait`** (max
  `0.000048 ms`) on all `110 / 110` measured Morsel trials.

| Arm                                              | 22/22 GeoMean | 22/22 Sum (ms) | 21/22 ex-`q9` GeoMean / Sum | Total Exec CPU | vs. `stock_default` (GM / Sum) | vs. `stock_pushdown` (GM / Sum) | vs. `duckdb_default` (GM / Sum) | vs. `clickhouse_default` (GM / Sum) |
| ------------------------------------------------ | ------------: | -------------: | --------------------------: | -------------: | -----------------------------: | ------------------------------: | ------------------------------: | ----------------------------------: |
| **Morsel DataFusion (`morsel_pushdown`, `req`)** |  **303.5 ms** | **7,887.2 ms** |   **289.3 ms / 7,055.3 ms** |    **54.27 s** |              **0.66× / 0.61×** |               **0.72× / 0.68×** |               **1.00×** / 1.03× |                   **0.53× / 0.38×** |
| **DuckDB 2.0.1 (`duckdb_default`)**              |  **303.5 ms** | **7,683.3 ms** |   **290.2 ms / 6,904.8 ms** |    **54.25 s** |              **0.66× / 0.59×** |               **0.72× / 0.66×** |                   1.00× / 1.00× |                   **0.53× / 0.37×** |
| Stock DataFusion (`stock_pushdown`, `off`)       |      422.6 ms |    11,623.3 ms |      397.7 ms / 10,108.7 ms |        76.89 s |                  0.92× / 0.90× |                   1.00× / 1.00× |                   1.39× / 1.51× |                   **0.73× / 0.56×** |
| Stock DataFusion (`stock_default`, `off`)        |      458.4 ms |    12,937.2 ms |      441.4 ms / 11,923.8 ms |        88.80 s |                  1.00× / 1.00× |                   1.08× / 1.11× |                   1.51× / 1.68× |                   **0.79× / 0.62×** |
| ClickHouse 26.11.1.833 (`clickhouse_default`)    |      577.0 ms |    20,747.0 ms |      509.7 ms / 12,961.0 ms |       102.42 s |                  1.26× / 1.60× |                   1.37× / 1.79× |                   1.90× / 2.70× |                       1.00× / 1.00× |

## Environment, Controls, ClickHouse Protocol, and Reproduction Commands

### Host, Versions, and ClickHouse Flags

- **Host:** `rob-tandy-dduck2`, Ubuntu 24.04.5 LTS, Linux `7.0.0-1012-aws`,
  16 ARM Neoverse-N1 cores (1 thread/core, 64 KiB L1d / 1 MiB L2 per core,
  32 MiB shared L3), 61 GiB RAM.
- **CPU pinning and threads:** `taskset -c 0-7` (8 dedicated CPUs),
  `--threads 8` (DataFusion: Tokio `worker_threads=8`, `max_blocking_threads=8`,
  `target_partitions=8`; DuckDB: `SET threads = 8`; ClickHouse:
  `--max_threads 8`), batch size `8,192`.
- **Host idle verification (`vmstat -y 1 3`):**
  - Immediately before 22/22 scorecard: **89–93% idle** (`us 6–9%, sy 0–2%`).
  - Immediately after 22/22 scorecard: **97–100% idle** (`us 0–2%, sy 0–1%`).
- **Build & versions:**
  - DataFusion revision: `f290037ccb3f439ff3c24fb47ea0cea5eef52c32` (identical
    `datafusion/` engine code to Wave-6 `7be141d946` / `6b30256f12`), built with
    `--locked --profile release-nonlto -p datafusion --no-default-features --features parquet,sql,datetime_expressions,unicode_expressions --example morsel_tpch_runner`.
  - Rust `1.99.1` (`58cf8f9c3 2026-10-13`, `aarch64-unknown-linux-gnu`), Cargo
    `1.99.1` (`5f94df478 2026-08-27`), Python `3.12.10`, DuckDB `2.0.1`,
    PyArrow `26.0.1`, NumPy `2.5.5`.
  - **ClickHouse:** `ClickHouse local version 26.11.1.833 (official build)`
    (`$HOME/.cache/clickhouse/clickhouse local`).
  - **Exact ClickHouse flags:**
    `clickhouse local --max_threads 8 --time --print-profile-events --profile-events-delay-ms -1 --query "CREATE VIEW <table> AS SELECT * FROM file('<data_dir>/<table>/part-*.parquet', Parquet)" ... --query "<sql> FORMAT ArrowStream"`.
    All ClickHouse Parquet and join optimizer defaults remain unmodified
    (`input_format_parquet_use_native_reader_v3=1`,
    `input_format_parquet_filter_push_down=1`,
    `input_format_parquet_page_filter_push_down=1`,
    `input_format_parquet_dictionary_filter_push_down=1048576`,
    `enable_join_runtime_filters=1`, `allow_general_join_planning=1`).
- **ClickHouse fresh-session / Arrow-drain timing protocol:** Matches DuckDB's
  protocol — each trial spawns a fresh `clickhouse local` process, binds only
  the queried tables via lazy `CREATE VIEW ... AS SELECT * FROM file('.../part-*.parquet', Parquet)`
  views, executes `<sql> FORMAT ArrowStream`, and drains all Arrow IPC
  `RecordBatch`es through `pyarrow.ipc.open_stream` while recording
  ClickHouse's exact in-process query duration (`--time` for the final SELECT
  statement, excluding the ~120 ms ELF startup/teardown and view registration so
  process launch overhead does not penalize ClickHouse vs. DataFusion/DuckDB)
  alongside `UserTimeMicroseconds + SystemTimeMicroseconds` (`exec_cpu_seconds`),
  `ParquetPrefetcherReadBytes` (`bytes_scanned`), and `ParquetReadRowGroups`.
- **ClickHouse SQL compatibility note (exact semantics preserved):** **21 / 22**
  standard TPC-H queries (including `EXTRACT(YEAR FROM ...)` in `q7`/`q8`/`q9`,
  `SUBSTRING(c_phone FROM 1 FOR 2)` in `q22`, correlated subqueries in
  `q2`/`q17`/`q20`, `EXISTS`/`NOT EXISTS` in `q4`/`q21`/`q22`, `q11`'s
  `0.0001 / SF`, and `q15`'s shared `WITH revenue0 (...) AS (...)` CTE) execute
  **completely unmodified** in ClickHouse 26.11.1.833 with exact Arrow IPC
  parity against DuckDB 2.0.1. Only **`q6`** requires a single literal-type
  adjustment: ClickHouse parses `0.06` and `0.01` as `Float64`, so IEEE-754
  `0.06 + 0.01` evaluates to `0.06999999999999999 < Decimal('0.07')`, silently
  dropping all `l_discount = 0.07` rows. `render_clickhouse_sql` rewrites
  `0.06 - 0.01 and 0.06 + 0.01` to
  `CAST('0.06' AS DECIMAL(15, 2)) - CAST('0.01' AS DECIMAL(15, 2)) and CAST('0.06' AS DECIMAL(15, 2)) + CAST('0.01' AS DECIMAL(15, 2))`,
  preserving exact SQL decimal semantics; ClickHouse constant-folds this into
  the identical Parquet Prewhere range filter
  `l_discount >= '0.05' AND l_discount <= '0.07'`.
- **Dataset & page-cache verification:** Identical deterministic SF5 TPC-H
  Parquet dataset (`43,299,825` rows, `35` Zstd level-3 files, `353` row groups
  at `row_group_size=131,072`, `1,400,570,073` bytes / `1,335.7 MiB` on local
  NVMe Btrfs storage under `$HOME/.cache/issue189/tpch_sf5`). All
  **`550 / 550` measured trials** started and ended with **100% of 4 KiB Parquet
  file pages resident** via Linux `mincore`.
- **Protocol:** Fresh process per trial, `1` unmeasured warmup round + `5`
  measured counterbalanced rounds (alternating arm order between odd and even
  rounds), `MORSEL_METRICS=1` enabled on every Morsel trial, lossless Arrow IPC
  parity verified against DuckDB 2.0.1 across all 5 arms before timing.

### Exact Reproduction Commands

```bash
set -euo pipefail
b=benchmarks/morsel_tpch
work="$HOME/.cache/issue232"
mkdir -p "$work"
revision=$(git rev-parse HEAD)

# 1. Build detached tpch_runner with full TPC-H expression features.
git worktree add --detach "$work/pinned" "$revision"
mkdir -p "$work/pinned/datafusion/core/examples"
cp "$b/tpch_runner.rs" "$work/pinned/datafusion/core/examples/morsel_tpch_runner.rs"
(
  cd "$work/pinned"
  MORSEL_BENCH_REVISION="$revision" CARGO_TARGET_DIR="$work/target" \
    RUSTC_WRAPPER=sccache \
    timeout --kill-after=20s 35m cargo build --locked --profile release-nonlto -j 10 \
      -p datafusion --no-default-features \
      --features parquet,sql,datetime_expressions,unicode_expressions \
      --example morsel_tpch_runner
)
git worktree remove --force "$work/pinned"
runner="$work/target/release-nonlto/examples/morsel_tpch_runner"

# 2. Create pinned Python venv and run all 26/26 SF=0.01 unit + 22/22 4-way parity tests.
timeout 120s uv venv --python 3.12.10 "$work/venv"
timeout 180s uv pip install --python "$work/venv/bin/python" -r "$b/requirements.txt"
py="$work/venv/bin/python"
MORSEL_TPCH_RUNNER="$runner" MORSEL_BENCH_REVISION="$revision" \
  timeout 300s "$py" -B -m unittest discover -s "$b" -v

# 3. Reuse deterministic SF5 TPC-H Parquet tables outside Git (or generate fresh).
data_dir="$HOME/.cache/issue189/tpch_sf5"
# timeout 600s "$py" -B "$b/harness.py" generate "$data_dir" --sf 5 --row-group-size 131072

# 4. Run quiet-host warm-cache SF5 22/22 4-way scorecard (550 timed trials).
vmstat -y 1 3
timeout --kill-after=10s 2400s taskset -c 0-7 "$py" -B "$b/harness.py" bench \
  "$data_dir" --runner "$runner" --revision "$revision" \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  --queries all \
  --morsel-arms stock_default,stock_pushdown,morsel_pushdown,duckdb_default,clickhouse_default \
  > "$work/sf5_22q_4way_clickhouse.jsonl"
vmstat -y 1 3

# 5. Print summary and 4-way geometric mean table.
"$py" -B "$b/harness.py" summarize "$work/sf5_22q_4way_clickhouse.jsonl"
```

## 1. Full 22/22 TPC-H SF5 4-Way Warm-Cache Scorecard

Every query verified exact Arrow IPC parity against DuckDB 2.0.1 across all 5
arms before timing and ran with `100%` `mincore` warm-cache page residency on
all `550 / 550` measured trials (`0` Morsel fallbacks, `0` spills). In the
timing columns, **bold** marks the fastest engine overall per query
(`morsel_pushdown` wins `12 / 22`, `duckdb_default` wins `10 / 22`). In the
ratio columns, `< 1.00×` (bold) means single-config `morsel_pushdown` is faster
than the named baseline (**22/22 vs. `stock_default`**, **22/22 vs.
`stock_pushdown`**, **12/22 vs. `duckdb_default`**, and **21/22 vs.
`clickhouse_default`**).

| Query               |   Rows | `stock_default` ms (min–max) | `stock_pushdown` ms (min–max) | `morsel_pushdown` ms (min–max) | `duckdb_default` ms (min–max) | `clickhouse_default` ms (min–max) | `morsel_pd` / Stock Def | `morsel_pd` / Stock PD | `morsel_pd` / DuckDB | `morsel_pd` / ClickHouse |
| ------------------- | -----: | ---------------------------: | ----------------------------: | -----------------------------: | ----------------------------: | --------------------------------: | ----------------------: | ---------------------: | -------------------: | -----------------------: |
| `q1`                |      4 |          794.7 (762.0–797.5) |           767.6 (761.5–772.5) |            595.5 (588.0–620.8) |       **471.9** (465.3–474.1) |               788.0 (738.0–816.0) |               **0.75×** |              **0.78×** |                1.26× |                **0.76×** |
| `q2`                |    100 |          178.3 (170.2–188.5) |           171.9 (165.6–176.8) |            145.4 (143.4–149.3) |       **120.8** (119.4–122.8) |               387.0 (384.0–401.0) |               **0.82×** |              **0.85×** |                1.20× |                **0.38×** |
| `q3`                |     10 |          525.6 (514.2–534.8) |           383.2 (377.1–390.8) |        **323.3** (310.1–329.9) |           346.7 (340.5–348.7) |               637.0 (622.0–646.0) |               **0.62×** |              **0.84×** |            **0.93×** |                **0.51×** |
| `q4`                |      5 |          198.7 (190.9–227.9) |           285.8 (283.6–287.4) |        **165.6** (162.6–174.3) |           185.6 (182.8–190.0) |               264.0 (258.0–267.0) |               **0.83×** |              **0.58×** |            **0.89×** |                **0.63×** |
| `q5`                |      5 |          706.4 (679.9–718.8) |           485.4 (481.1–489.7) |            407.9 (401.3–450.0) |       **380.1** (371.1–416.5) |         1,863.0 (1,799.0–1,905.0) |               **0.58×** |              **0.84×** |                1.07× |                **0.22×** |
| `q6`                |      1 |          365.0 (357.5–381.6) |           504.3 (498.9–518.2) |            348.5 (343.2–388.7) |       **202.6** (202.1–223.6) |               227.0 (225.0–248.0) |               **0.95×** |              **0.69×** |                1.72× |                    1.54× |
| `q7`                |      4 |          870.1 (864.4–903.1) |           505.3 (499.5–528.1) |        **369.8** (365.1–373.1) |           411.0 (405.0–421.6) |               678.0 (672.0–682.0) |               **0.43×** |              **0.73×** |            **0.90×** |                **0.55×** |
| `q8`                |      2 |          660.7 (649.1–670.1) |           647.3 (640.6–691.9) |        **448.8** (445.5–452.1) |           451.7 (445.1–456.4) |               635.0 (627.0–639.0) |               **0.68×** |              **0.69×** |            **0.99×** |                **0.71×** |
| `q9`                |    175 |      1,013.4 (990.9–1,022.6) |     1,514.5 (1,498.7–1,530.8) |            831.8 (826.5–853.2) |       **778.4** (763.4–785.2) |         7,786.0 (7,491.0–7,875.0) |               **0.82×** |              **0.55×** |                1.07× |                **0.11×** |
| `q10`               |     20 |          623.8 (617.5–636.1) |           510.2 (505.3–525.9) |            473.8 (470.1–483.2) |       **448.2** (441.1–483.0) |               671.0 (664.0–673.0) |               **0.76×** |              **0.93×** |                1.06× |                **0.71×** |
| `q11`               |  4,606 |          109.2 (107.0–114.8) |           123.9 (115.9–127.3) |           **68.1** (66.6–69.1) |             99.0 (92.7–132.2) |               259.0 (253.0–262.0) |               **0.62×** |              **0.55×** |            **0.69×** |                **0.26×** |
| `q12`               |      2 |          216.4 (213.8–219.7) |           290.5 (284.0–302.9) |        **194.1** (193.0–197.2) |           215.7 (214.1–247.8) |               512.0 (502.0–529.0) |               **0.90×** |              **0.67×** |            **0.90×** |                **0.38×** |
| `q13`               |     42 |          465.4 (455.5–505.2) |           528.1 (526.8–533.1) |        **341.6** (340.9–363.5) |           515.0 (503.8–526.3) |               602.0 (587.0–616.0) |               **0.73×** |              **0.65×** |            **0.66×** |                **0.57×** |
| `q14`               |      1 |          402.8 (395.8–446.1) |           296.3 (292.9–302.0) |        **263.6** (262.4–297.5) |           324.9 (323.1–332.7) |               314.0 (305.0–315.0) |               **0.65×** |              **0.89×** |            **0.81×** |                **0.84×** |
| `q15`               |      1 |          707.8 (702.7–722.2) |           897.0 (888.7–905.9) |            353.2 (347.9–356.0) |       **262.4** (257.4–270.1) |               487.0 (484.0–493.0) |               **0.50×** |              **0.39×** |                1.35× |                **0.73×** |
| `q16`               | 27,724 |          130.4 (128.8–132.5) |           141.1 (139.0–143.7) |        **124.4** (122.3–124.9) |           135.7 (135.2–143.2) |               158.0 (155.0–162.0) |               **0.95×** |              **0.88×** |            **0.92×** |                **0.79×** |
| `q17`               |      1 |    1,164.1 (1,145.3–1,179.6) |           451.5 (439.4–472.3) |        **382.3** (380.1–394.4) |           398.3 (395.7–398.8) |               880.0 (856.0–914.0) |               **0.33×** |              **0.85×** |            **0.96×** |                **0.43×** |
| `q18`               |    100 |    1,380.9 (1,356.9–1,398.4) |           808.5 (783.6–842.4) |            576.8 (561.3–585.1) |       **461.6** (452.6–470.4) |               677.0 (671.0–682.0) |               **0.42×** |              **0.71×** |                1.25× |                **0.85×** |
| `q19`               |      1 |          552.0 (542.4–555.6) |           408.6 (406.1–419.6) |            354.7 (349.7–357.6) |       **326.0** (323.5–331.8) |               489.0 (483.0–522.0) |               **0.64×** |              **0.87×** |                1.09× |                **0.73×** |
| `q20`               |    901 |          454.1 (442.5–467.0) |           314.5 (311.6–335.9) |        **283.2** (274.9–284.3) |           292.1 (288.8–303.6) |               593.0 (590.0–603.0) |               **0.62×** |              **0.90×** |            **0.97×** |                **0.48×** |
| `q21`               |    100 |    1,298.4 (1,281.8–1,327.0) |     1,451.7 (1,433.7–1,474.6) |            722.4 (716.3–754.6) |       **716.6** (715.3–739.6) |         1,630.0 (1,621.0–1,671.0) |               **0.56×** |              **0.50×** |                1.01× |                **0.44×** |
| `q22`               |      7 |          119.1 (116.5–122.4) |           135.9 (132.0–148.6) |        **112.3** (108.2–117.5) |           139.0 (136.9–139.2) |               210.0 (203.0–210.0) |               **0.94×** |              **0.83×** |            **0.81×** |                **0.53×** |
| **GeoMean (22/22)** |      — |                 **458.4 ms** |                  **422.6 ms** |                   **303.5 ms** |                  **303.5 ms** |                      **577.0 ms** |               **0.66×** |              **0.72×** |            **1.00×** |                **0.53×** |
| **Sum (22/22)**     |      — |              **12,937.2 ms** |               **11,623.3 ms** |                 **7,887.2 ms** |                **7,683.3 ms** |                   **20,747.0 ms** |               **0.61×** |              **0.68×** |            **1.03×** |                **0.38×** |

## 2. Scan Volume, CPU Efficiency, and Warm-Cache Verification

The table below pairs exact Linux `mincore` 4 KiB page counts (100% resident
before and after all `550 / 550` measured trials) with Parquet row-group
claims, compressed bytes scanned (`bytes_scanned` for Morsel,
`ParquetPrefetcherReadBytes` for ClickHouse, in decimal MB = `10⁶` bytes), and
total multi-core `exec_cpu_seconds` (`util` = `CPU / wall` out of 8 pinned
cores):

| Query             | `mincore` pages (100%) | Morsel RGs | ClickHouse RGs | Morsel Scanned MB | ClickHouse Scanned MB | Morsel CPU ms (util) | DuckDB CPU ms (util) | ClickHouse CPU ms (util) | ClickHouse / Morsel |
| ----------------- | ---------------------: | ---------: | -------------: | ----------------: | --------------------: | -------------------: | -------------------: | -----------------------: | ------------------: |
| `q1`              |                229,147 |        240 |            240 |             259.7 |                 260.8 |       4,486.0 (7.5×) |       3,467.3 (7.3×) |           5,622.6 (7.1×) |               1.32× |
| `q2`              |                 44,595 |         78 |             78 |              69.1 |                  69.5 |         711.5 (4.9×) |         586.0 (4.9×) |           1,321.7 (3.4×) |               2.66× |
| `q3`              |                297,360 |        310 |            310 |             334.4 |                 336.1 |       2,217.4 (6.9×) |       2,355.9 (6.8×) |           4,530.2 (7.1×) |               1.97× |
| `q4`              |                286,442 |        304 |            304 |             175.1 |                 176.7 |       1,067.3 (6.4×) |       1,183.7 (6.4×) |           1,740.6 (6.6×) |               1.59× |
| `q5`              |                298,107 |        313 |            313 |             374.0 |                 375.8 |       2,754.1 (6.8×) |       2,677.8 (7.0×) |           8,468.6 (4.5×) |               4.57× |
| `q6`              |                229,147 |        240 |            240 |             238.7 |                 239.7 |       2,567.3 (7.4×) |       1,520.2 (7.5×) |           1,518.2 (6.7×) |           **0.65×** |
| `q7`              |                298,106 |        313 |            313 |             408.9 |                 410.7 |       2,558.4 (6.9×) |       2,871.0 (7.0×) |           4,556.7 (6.7×) |               1.83× |
| `q8`              |                303,951 |        322 |            322 |             531.6 |                 533.5 |       3,111.7 (6.9×) |       3,222.4 (7.1×) |           3,999.1 (6.3×) |               1.41× |
| `q9`              |                331,036 |        346 |            346 |             554.7 |                 556.9 |       6,092.1 (7.3×) |       5,798.5 (7.4×) |          20,907.1 (2.7×) |               9.36× |
| `q10`             |                297,361 |        311 |            311 |             335.2 |                 336.9 |       3,183.7 (6.7×) |       2,872.6 (6.4×) |           4,611.8 (6.9×) |               1.42× |
| `q11`             |                 38,750 |         34 |             68 |              38.4 |                  70.5 |         339.4 (5.0×) |         569.7 (5.8×) |           1,207.9 (4.7×) |               3.80× |
| `q12`             |                286,442 |        304 |            304 |             221.3 |                 222.9 |       1,296.0 (6.7×) |       1,519.7 (7.0×) |           3,628.2 (7.1×) |               2.64× |
| `q13`             |                 68,213 |         70 |             70 |             163.2 |                 163.8 |       2,434.1 (7.1×) |       3,748.5 (7.3×) |           4,162.3 (6.9×) |               1.76× |
| `q14`             |                234,991 |        248 |            248 |             373.5 |                 374.7 |       1,805.3 (6.8×) |       2,255.4 (6.9×) |           2,051.8 (6.5×) |               1.19× |
| `q15`             |                229,892 |        241 |            481 |             303.5 |                 606.3 |       2,473.5 (7.0×) |       1,966.6 (7.5×) |           3,327.1 (6.8×) |               1.38× |
| `q16`             |                 44,593 |         41 |             41 |              22.6 |                  23.0 |         650.5 (5.2×) |         630.5 (4.6×) |             669.7 (4.2×) |               1.27× |
| `q17`             |                234,991 |        488 |            488 |             513.3 |                 514.5 |       2,719.4 (7.1×) |       2,978.3 (7.5×) |           6,282.0 (7.1×) |               2.30× |
| `q18`             |                297,360 |        547 |            478 |             249.5 |                 239.2 |       4,016.4 (7.0×) |       3,378.8 (7.3×) |           4,664.9 (6.9×) |               1.17× |
| `q19`             |                234,991 |        248 |            248 |             368.3 |                 369.5 |       2,466.4 (7.0×) |       2,434.9 (7.5×) |           3,413.0 (7.0×) |               1.38× |
| `q20`             |                273,741 |        282 |            298 |             347.0 |                 374.8 |       1,800.5 (6.4×) |       2,090.9 (7.2×) |           3,445.1 (5.8×) |               2.09× |
| `q21`             |                287,188 |        786 |            786 |             606.5 |                 608.1 |       4,912.3 (6.8×) |       5,379.1 (7.5×) |          11,391.6 (7.0×) |               2.26× |
| `q22`             |                 68,213 |         76 |             76 |              59.1 |                  80.7 |         604.9 (5.4×) |         740.4 (5.3×) |             904.2 (4.3×) |               1.87× |
| **Total (22/22)** |                      — |  **6,142** |      **6,363** |       **6,547.5** |           **6,944.6** |  **54,268.2** (6.9×) |  **54,248.5** (7.1×) |     **102,424.3** (4.9×) |           **2.63×** |

## 3. Architectural Analysis: Where Each Engine Wins

1. **Parquet Scan & Filter Throughput (`q6`, `q1`, `q14`, `q15`):**
   - On `q6` (pure filtered `SUM(l_extendedprice * l_discount)` over 30M
     `lineitem` rows), **ClickHouse (`227.0 ms`, `1,518 ms` CPU)** and **DuckDB
     (`202.6 ms`, `1,520 ms` CPU)** decode Zstd `Decimal(15,2)` Parquet pages
     with `1.69×` less CPU than Arrow-rs / DataFusion (`morsel_pushdown`
     `348.5 ms` / `2,567 ms` CPU; `stock_default` `365.0 ms`). ClickHouse's
     native Parquet v3 reader (`input_format_parquet_use_native_reader_v3=1`)
     pushes the entire `l_shipdate`/`l_discount`/`l_quantity` predicate into
     Prewhere.
   - On `q14`, ClickHouse (`314.0 ms`) edges DuckDB (`324.9 ms`), while
     `morsel_pushdown` (`263.6 ms`) wins the 4-way field via dynamic join filter
     pushdown + adaptive Parquet row filtering.
2. **External Parquet Join Ordering Without Table Statistics (`q9`, `q5`, `q21`,
   `q11`):**
   - ClickHouse's `EXPLAIN` plans confirm that `file('...', Parquet)` views
     report `Output rows: estimated no stats` to ClickHouse's join reorderer
     (`allow_general_join_planning=1`). On multi-way joins this causes
     `SpillingHashJoin(ConcurrentHashJoin)` (`FillRightFirst`) to build massive
     hash tables on `lineitem` (30M rows), `orders` (7.5M rows), and `partsupp`
     (4M rows) before applying selective dimension filters:
     - **`q9` (`7,786.0 ms`, `20.91 s` CPU, `2.7×` util):** Joins
       `((((supplier ⋈ nation) ⋈ lineitem) ⋈ orders) ⋈ partsupp) ⋈ part`,
       deferring `p_name LIKE '%green%'` (~5.5% selectivity) to the top join.
     - **`q5` (`1,863.0 ms`, `8.47 s` CPU, `4.5×` util):** Joins
       `(((nation ⋈ region) ⋈ supplier) ⋈ lineitem) ⋈ orders ⋈ customer`,
       materializing 30M-row `lineitem` on the right before filtering `orders`
       by `o_orderdate`.
     - **`q11` (`259.0 ms`, `68` RGs, `70.5 MB`):** Evaluates the scalar
       subquery in a separate pass (no Stage CSE) and places `partsupp` on the
       right (`FillRightFirst`) build side (`3.80×` slower than Morsel's
       `68.1 ms`).
   - By contrast, both **Morsel DataFusion** (using Parquet footer row-count
     metadata + dynamic join filter pushdown + `#228` Stage CSE) and **DuckDB
     2.0.1** choose small-build join trees and sustain `6.9–7.1×` average CPU
     utilization across all 22 queries. Note that ingesting the dataset into
     ClickHouse's native `MergeTree` storage engine with sorting keys and column
     statistics would address ClickHouse's external-Parquet statistics gap, but
     this benchmark specifically measures ad-hoc query execution directly over
     identical shared Parquet files across all four engines.
3. **Stage CSE & Dynamic Filter Pushdown (`q15`, `q11`, `q17`, `q18`, `q20`):**
   - On `q15`, Morsel (`353.2 ms`, `241` RGs, `303.5 MB`) scans `lineitem` once
     via `#228` Stage CSE, while ClickHouse (`487.0 ms`, `481` RGs, `606.3 MB`)
     scans `lineitem` twice (yet still beats both `stock_default` `707.8 ms` and
     `stock_pushdown` `897.0 ms`).
   - On `q18`, ClickHouse's `CreatingSets` semi-join prunes `lineitem` to `478`
     RGs (`239.2 MB`, `677.0 ms`), beating both `stock_default` (`1,380.9 ms`)
     and `stock_pushdown` (`808.5 ms`) while trailing `morsel_pushdown`
     (`576.8 ms`) and `duckdb_default` (`461.6 ms`).

## Summary

Adding **ClickHouse `clickhouse-local` 26.11.1.833 (`clickhouse_default`,
`--max_threads 8`)** to `benchmarks/morsel_tpch/harness.py` completes a quiet-host
**4-way 22/22 TPC-H SF=5 Parquet scorecard** with exact Arrow IPC parity against
DuckDB 2.0.1 at both `--sf 0.01` and `--sf 5` and 100% `mincore` warm-cache
verification across all `550 / 550` measured trials. On the exact same SF5
Parquet files, **Morsel DataFusion (`morsel_pushdown`, `303.5 ms` GM /
`7,887.2 ms` sum) ties DuckDB 2.0.1 (`303.5 ms` GM / `7,683.3 ms` sum) on 22/22
geometric mean while winning `12 / 22` queries overall, sweeps both Stock
DataFusion arms `22 / 22` (`0.66×` vs. `stock_default`, `0.72×` vs.
`stock_pushdown`), and beats ClickHouse `clickhouse-local` on `21 / 22` queries
(`0.53×` / `1.90×` faster geomean, `0.38×` / `2.63×` faster sum; `1.76×` geomean
excluding `q9`)**.
