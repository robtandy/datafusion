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
26.11.1.2942 (`v26.11.1.2942-stable`, `clickhouse_default`)** on the exact same
multi-file SF5 Parquet tables.

All existing scorecards (including Wave-6
[sf5_22q_wave6_scorecard.md](sf5_22q_wave6_scorecard.md)) remain preserved
intact.

## Executive Summary

- **Morsel DataFusion (`morsel_pushdown`, `morsel_mode=required`) reaches
  virtual 22/22 geometric-mean parity with DuckDB 2.0.1 (`303.1` vs. `302.2 ms`,
  `1.003×`, `+0.95 ms`), sweeps both Stock DataFusion arms `22 / 22`, and beats
  ClickHouse `clickhouse-local` 26.11.1.2942 on `20 / 22` queries (`1.65×`
  faster geomean, `2.37×` faster sum):**
  - **22/22 Geometric Mean:** **`duckdb_default` `302.2 ms`** (`302.164 ms`) vs.
    **`morsel_pushdown` `303.1 ms`** (`303.113 ms`, **`1.003×`**, `+0.95 ms` /
    `+0.31%`) vs. **`stock_pushdown` `419.3 ms`** (**`0.72×`**, `1.38×` faster)
    vs. **`stock_default` `455.4 ms`** (**`0.67×`**, `1.50×` faster) vs.
    **`clickhouse_default` `501.6 ms`** (**`0.60×`**, **`1.65×` faster**).
  - **22/22 Sum of Medians:** **`duckdb_default` `7,668.4 ms`** vs.
    **`morsel_pushdown` `7,878.8 ms`** (`1.03×`, `+210.4 ms` / `+2.74%`) vs.
    **`stock_pushdown` `11,524.8 ms`** (**`0.68×`**, `1.46×` faster, `−3.65 s`)
    vs. **`stock_default` `12,818.6 ms`** (**`0.61×`**, `1.63×` faster,
    `−4.94 s`) vs. **`clickhouse_default` `18,704.0 ms`** (**`0.42×`**,
    **`2.37×` faster**, `−10.83 s`).
  - **Excluding ClickHouse's `q9` join-order outlier (`21 / 22` queries):**
    `morsel_pushdown` (`288.6 ms` GM / `7,030.9 ms` sum) and `duckdb_default`
    (`288.7 ms` GM / `6,884.0 ms` sum) remain **`1.53×` faster on geomean** and
    **`1.59–1.63×` faster on sum** than `clickhouse_default` (`441.0 ms` GM /
    `11,196.0 ms` sum).
  - **Total 22/22 Exec CPU work:** `morsel_pushdown` (`54.00 s`) uses slightly
    less total CPU than `duckdb_default` (`54.15 s`, `−0.28%`), vs.
    `stock_pushdown` (`76.33 s`), `stock_default` (`88.18 s`), and
    `clickhouse_default` (`90.83 s`).
- **4-Way Head-to-Head Query Wins:**
  - **Fastest engine overall per query:** **`morsel_pushdown` wins `12 / 22`**
    (`q3`, `q4`, `q7`, `q8`, `q11`, `q12`, `q13`, `q14`, `q16`, `q17`, `q20`,
    `q22`) and **`duckdb_default` wins `10 / 22`** (`q1`, `q2`, `q5`, `q6`,
    `q9`, `q10`, `q15`, `q18`, `q19`, `q21`).
  - **`morsel_pushdown` vs. each competitor:** beats `stock_default`
    **`22 / 22`**, beats `stock_pushdown` **`22 / 22`**, beats `duckdb_default`
    **`12 / 22`**, and beats `clickhouse_default` **`20 / 22`** (trailing
    ClickHouse on scan-bound `q6`: `334.9` vs. `204.0 ms`, and essentially tied
    on `q18`: `574.3` vs. `574.0 ms`).
  - **`clickhouse_default` strengths & Parquet-view bottlenecks:** ClickHouse's
    native C++ Parquet v3 reader (`input_format_parquet_use_native_reader_v3=1`)
    excels on scan/filter-bound `q6` (`204.0 ms`, matching DuckDB's `202.6 ms`
    with `1,380.6 ms` CPU vs. DuckDB's `1,502.9 ms`), beats DuckDB on `q14`
    (`276.0` vs. `325.0 ms`), ties `morsel_pushdown` on `q18` (`574.0` vs.
    `574.3 ms`), and beats `stock_default` on `10 / 22` queries (`q1`, `q6`,
    `q7`, `q8`, `q10`, `q14`, `q15`, `q17`, `q18`, `q19`) and `stock_pushdown`
    on `9 / 22` (`q1`, `q4`, `q6`, `q8`, `q14`, `q15`, `q18`, `q19`, `q21`).
    However, on external `file('...', Parquet)` views (without MergeTree
    primary keys or pre-computed table statistics), ClickHouse's join planner
    sees `estimated no stats` and builds large right-side hash tables before
    selective dimension filters on multi-way joins (`q9` `7,508.0 ms`, `q5`
    `1,677.0 ms`, `q21` `1,390.0 ms`, `q11` `218.0 ms`), and does not apply
    Stage CSE on `q15` (`481` RGs / `606.3 MB` scanned vs. Morsel's `241` RGs /
    `303.5 MB`) or `q11` (`68` RGs / `70.5 MB` vs. Morsel's `34` RGs /
    `38.4 MB`).
- **100% Arrow IPC parity, 100% warm-cache `mincore`, zero spills:** All
  **`22 / 22`** standard TPC-H queries verified exact lossless Arrow IPC parity
  against **DuckDB 2.0.1** across all 5 arms at both `--sf 0.01` (`27 / 27`
  `morsel_tpch` unittests passing with ClickHouse `26.11.1.2942`) and `--sf 5`,
  verified **100% `mincore` 4 KiB page residency before and after all
  `550 / 550` measured trials**, and recorded **`0` spills** and **`0.0 ms`
  `morsel_output_wait`** (max `0.000048 ms`) on all `110 / 110` measured Morsel
  trials.

| Arm                                              | 22/22 GeoMean | 22/22 Sum (ms) | 21/22 ex-`q9` GeoMean / Sum | Total Exec CPU | vs. `stock_default` (GM / Sum) | vs. `stock_pushdown` (GM / Sum) | vs. `duckdb_default` (GM / Sum) | vs. `clickhouse_default` (GM / Sum) |
| ------------------------------------------------ | ------------: | -------------: | --------------------------: | -------------: | -----------------------------: | ------------------------------: | ------------------------------: | ----------------------------------: |
| **DuckDB 2.0.1 (`duckdb_default`)**              |  **302.2 ms** | **7,668.4 ms** |   **288.7 ms / 6,884.0 ms** |    **54.15 s** |              **0.66× / 0.60×** |               **0.72× / 0.67×** |                   1.00× / 1.00× |                   **0.60× / 0.41×** |
| **Morsel DataFusion (`morsel_pushdown`, `req`)** |  **303.1 ms** | **7,878.8 ms** |   **288.6 ms / 7,030.9 ms** |    **54.00 s** |              **0.67× / 0.61×** |               **0.72× / 0.68×** |               **1.00×** / 1.03× |                   **0.60× / 0.42×** |
| Stock DataFusion (`stock_pushdown`, `off`)       |      419.3 ms |    11,524.8 ms |      394.6 ms / 10,024.1 ms |        76.33 s |                  0.92× / 0.90× |                   1.00× / 1.00× |                   1.39× / 1.50× |                   **0.84× / 0.62×** |
| Stock DataFusion (`stock_default`, `off`)        |      455.4 ms |    12,818.6 ms |      438.2 ms / 11,799.0 ms |        88.18 s |                  1.00× / 1.00× |                   1.09× / 1.11× |                   1.51× / 1.67× |                   **0.91× / 0.69×** |
| ClickHouse 26.11.1.2942 (`clickhouse_default`)   |      501.6 ms |    18,704.0 ms |      441.0 ms / 11,196.0 ms |        90.83 s |                  1.10× / 1.46× |                   1.20× / 1.62× |                   1.66× / 2.44× |                       1.00× / 1.00× |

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
  - Immediately before 22/22 scorecard: **84–93% idle** (`us 6–14%, sy 1–2%`).
  - Immediately after 22/22 scorecard: **94–99% idle** (`us 1–5%, sy 0–1%`).
- **Build & versions:**
  - DataFusion revision: `e311fffc3b105a0494852f47dd8832015aab26ae`
    (`morsel-execution` after `#236` / PR `#241` + `#232` harness updates),
    built with `--locked --profile release-nonlto -p datafusion --no-default-features --features parquet,sql,datetime_expressions,unicode_expressions --example morsel_tpch_runner`.
  - Rust `1.99.1` (`58cf8f9c3 2026-10-13`, `aarch64-unknown-linux-gnu`), Cargo
    `1.99.1` (`5f94df478 2026-08-27`), Python `3.12.10`, DuckDB `2.0.1`,
    PyArrow `26.0.1`, NumPy `2.5.5`.
  - **ClickHouse:** `ClickHouse local version 26.11.1.2942 (official build)`
    from the pinned official release tarball
    `v26.11.1.2942-stable` (`clickhouse-common-static-26.11.1.2942-arm64.tgz`).
  - **Exact ClickHouse flags:**
    `clickhouse local --path <fresh temp dir> --max_threads 8 --time --print-profile-events --profile-events-delay-ms -1 --query "CREATE VIEW <table> AS SELECT * FROM file('<data_dir>/<table>/part-*.parquet', Parquet)" ... --query "<sql> FORMAT ArrowStream"`.
    Each `query`, `plan`, and `measure` invocation passes `--path` pointing to a
    fresh empty temporary directory (removed in a `finally` block) so
    `ClickHouse#116042`+ builds never persist or collide on views in
    `~/.local/share/clickhouse-local`. All ClickHouse Parquet and join
    optimizer defaults remain unmodified
    (`input_format_parquet_use_native_reader_v3=1`,
    `input_format_parquet_filter_push_down=1`,
    `input_format_parquet_page_filter_push_down=1`,
    `input_format_parquet_dictionary_filter_push_down=1048576`,
    `enable_join_runtime_filters=1`, `allow_general_join_planning=1`).
- **ClickHouse fresh-session / Arrow-drain timing protocol:** Matches DuckDB's
  protocol — each trial spawns a fresh `clickhouse local` process with an
  isolated `--path <fresh temp dir>`, binds only the queried tables via lazy
  `CREATE VIEW ... AS SELECT * FROM file('.../part-*.parquet', Parquet)` views,
  executes `<sql> FORMAT ArrowStream`, and drains all Arrow IPC `RecordBatch`es
  through `pyarrow.ipc.open_stream` while recording ClickHouse's exact
  in-process query duration (`--time` for the final SELECT statement, excluding
  process startup/teardown and view registration so process launch overhead does
  not penalize ClickHouse vs. DataFusion/DuckDB) alongside
  `UserTimeMicroseconds + SystemTimeMicroseconds` (`exec_cpu_seconds`),
  `ParquetPrefetcherReadBytes` (`bytes_scanned`), and `ParquetReadRowGroups`.
- **ClickHouse SQL compatibility note (exact semantics preserved):** **21 / 22**
  standard TPC-H queries (including `EXTRACT(YEAR FROM ...)` in `q7`/`q8`/`q9`,
  `SUBSTRING(c_phone FROM 1 FOR 2)` in `q22`, correlated subqueries in
  `q2`/`q17`/`q20`, `EXISTS`/`NOT EXISTS` in `q4`/`q21`/`q22`, `q11`'s
  `0.0001 / SF`, and `q15`'s shared `WITH revenue0 (...) AS (...)` CTE) execute
  **completely unmodified** in ClickHouse `26.11.1.2942` with exact Arrow IPC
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

# 1. Download and verify the pinned official ClickHouse v26.11.1.2942-stable arm64 release.
ch_dir="$work/ch-26.11.1.2942"
mkdir -p "$ch_dir"
ch_url="https://github.com/ClickHouse/ClickHouse/releases/download/v26.11.1.2942-stable"
(
  cd "$ch_dir"
  curl -fL --retry 3 -o clickhouse-common-static-26.11.1.2942-arm64.tgz \
    "$ch_url/clickhouse-common-static-26.11.1.2942-arm64.tgz"
  curl -fL --retry 3 -o clickhouse-common-static-26.11.1.2942-arm64.tgz.sha512 \
    "$ch_url/clickhouse-common-static-26.11.1.2942-arm64.tgz.sha512"
  sha512sum -c clickhouse-common-static-26.11.1.2942-arm64.tgz.sha512
  tar -xzf clickhouse-common-static-26.11.1.2942-arm64.tgz
)
ch_bin="$ch_dir/clickhouse-common-static-26.11.1.2942/usr/bin/clickhouse"

# 2. Build detached tpch_runner with full TPC-H expression features.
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

# 3. Create pinned Python venv and run all 27/27 SF=0.01 unit + 22/22 4-way parity tests.
timeout 120s uv venv --python 3.12.10 "$work/venv"
timeout 180s uv pip install --python "$work/venv/bin/python" -r "$b/requirements.txt"
py="$work/venv/bin/python"
CLICKHOUSE_BIN="$ch_bin" MORSEL_TPCH_RUNNER="$runner" MORSEL_BENCH_REVISION="$revision" \
  timeout 300s "$py" -B -m unittest discover -s "$b" -v

# 4. Reuse deterministic SF5 TPC-H Parquet tables outside Git (or generate fresh).
data_dir="$HOME/.cache/issue189/tpch_sf5"
# timeout 600s "$py" -B "$b/harness.py" generate "$data_dir" --sf 5 --row-group-size 131072

# 5. Run quiet-host warm-cache SF5 22/22 4-way scorecard (550 timed trials).
vmstat -y 1 3
timeout --kill-after=10s 2400s taskset -c 0-7 "$py" -B "$b/harness.py" bench \
  "$data_dir" --runner "$runner" --revision "$revision" \
  --clickhouse-bin "$ch_bin" \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  --queries all \
  --morsel-arms stock_default,stock_pushdown,morsel_pushdown,duckdb_default,clickhouse_default \
  > "$work/sf5_22q_4way_clickhouse_2942.jsonl"
vmstat -y 1 3

# 6. Print summary and 4-way geometric mean table.
"$py" -B "$b/harness.py" summarize "$work/sf5_22q_4way_clickhouse_2942.jsonl"
```

## 1. Full 22/22 TPC-H SF5 4-Way Warm-Cache Scorecard

Every query verified exact Arrow IPC parity against DuckDB 2.0.1 across all 5
arms before timing and ran with `100%` `mincore` warm-cache page residency on
all `550 / 550` measured trials (`0` Morsel fallbacks, `0` spills). In the
timing columns, **bold** marks the fastest engine overall per query
(`morsel_pushdown` wins `12 / 22`, `duckdb_default` wins `10 / 22`). In the
ratio columns, `< 1.00×` (bold) means single-config `morsel_pushdown` is faster
than the named baseline (**22/22 vs. `stock_default`**, **22/22 vs.
`stock_pushdown`**, **12/22 vs. `duckdb_default`**, and **20/22 vs.
`clickhouse_default`**).

| Query               |   Rows | `stock_default` ms (min–max) | `stock_pushdown` ms (min–max) | `morsel_pushdown` ms (min–max) | `duckdb_default` ms (min–max) | `clickhouse_default` ms (min–max) | `morsel_pd` / Stock Def | `morsel_pd` / Stock PD | `morsel_pd` / DuckDB | `morsel_pd` / ClickHouse |
| ------------------- | -----: | ---------------------------: | ----------------------------: | -----------------------------: | ----------------------------: | --------------------------------: | ----------------------: | ---------------------: | -------------------: | -----------------------: |
| `q1`                |      4 |          765.9 (749.7–769.5) |           741.6 (736.9–759.5) |            591.0 (587.1–604.9) |       **463.3** (456.8–468.3) |               716.0 (705.0–740.0) |               **0.77×** |              **0.80×** |                1.28× |                **0.83×** |
| `q2`                |    100 |          179.5 (172.4–186.8) |           168.3 (166.5–172.6) |            146.6 (145.4–149.5) |       **121.6** (117.4–125.5) |               301.0 (293.0–308.0) |               **0.82×** |              **0.87×** |                1.21× |                **0.49×** |
| `q3`                |     10 |          508.8 (498.7–519.2) |           376.9 (372.6–390.1) |        **322.6** (315.4–328.2) |           339.1 (337.8–340.1) |               564.0 (559.0–596.0) |               **0.63×** |              **0.86×** |            **0.95×** |                **0.57×** |
| `q4`                |      5 |          196.3 (194.3–201.2) |           283.4 (281.2–315.3) |        **164.1** (162.8–173.7) |           187.8 (182.9–191.6) |               232.0 (229.0–238.0) |               **0.84×** |              **0.58×** |            **0.87×** |                **0.71×** |
| `q5`                |      5 |          684.1 (676.8–689.6) |           479.2 (466.0–489.0) |            402.6 (398.5–405.5) |       **371.3** (370.4–378.4) |         1,677.0 (1,670.0–1,690.0) |               **0.59×** |              **0.84×** |                1.08× |                **0.24×** |
| `q6`                |      1 |          358.6 (351.6–366.4) |           504.7 (501.2–515.9) |            334.9 (331.1–342.4) |       **202.6** (198.6–205.7) |               204.0 (201.0–209.0) |               **0.93×** |              **0.66×** |                1.65× |                    1.64× |
| `q7`                |      4 |          865.3 (857.1–887.9) |           494.0 (488.2–495.1) |        **367.0** (364.6–368.6) |           404.2 (401.3–419.5) |               612.0 (607.0–639.0) |               **0.42×** |              **0.74×** |            **0.91×** |                **0.60×** |
| `q8`                |      2 |          654.0 (650.8–657.5) |           631.7 (628.4–638.7) |        **441.3** (438.4–444.4) |           449.3 (443.0–460.6) |               526.0 (521.0–534.0) |               **0.67×** |              **0.70×** |            **0.98×** |                **0.84×** |
| `q9`                |    175 |    1,019.5 (1,002.7–1,042.2) |     1,500.7 (1,498.8–1,525.0) |            847.9 (839.8–859.9) |       **784.3** (762.6–795.6) |         7,508.0 (7,322.0–7,765.0) |               **0.83×** |              **0.57×** |                1.08× |                **0.11×** |
| `q10`               |     20 |          637.5 (604.6–659.5) |           511.8 (508.4–535.4) |            483.1 (478.3–485.7) |       **444.3** (438.0–446.2) |               606.0 (600.0–632.0) |               **0.76×** |              **0.94×** |                1.09× |                **0.80×** |
| `q11`               |  4,606 |          113.6 (106.5–116.1) |           120.6 (119.0–126.8) |           **67.7** (66.0–69.9) |              90.9 (87.6–96.6) |               218.0 (217.0–222.0) |               **0.60×** |              **0.56×** |            **0.75×** |                **0.31×** |
| `q12`               |      2 |          216.3 (206.0–219.3) |           292.6 (288.7–299.8) |        **198.8** (191.7–204.4) |           215.7 (213.1–218.4) |               465.0 (457.0–490.0) |               **0.92×** |              **0.68×** |            **0.92×** |                **0.43×** |
| `q13`               |     42 |          463.0 (460.5–529.2) |           530.8 (509.8–538.6) |        **353.8** (340.3–361.4) |           529.1 (513.7–558.5) |               550.0 (545.0–588.0) |               **0.76×** |              **0.67×** |            **0.67×** |                **0.64×** |
| `q14`               |      1 |          398.5 (397.4–400.2) |           291.2 (289.1–304.3) |        **262.7** (260.0–263.5) |           325.0 (322.5–367.9) |               276.0 (273.0–283.0) |               **0.66×** |              **0.90×** |            **0.81×** |                **0.95×** |
| `q15`               |      1 |          697.3 (689.9–700.1) |           897.0 (887.0–942.7) |            351.8 (340.4–401.5) |       **263.1** (259.2–307.3) |               439.0 (439.0–446.0) |               **0.50×** |              **0.39×** |                1.34× |                **0.80×** |
| `q16`               | 27,724 |          128.7 (126.7–135.3) |           139.8 (137.4–143.4) |        **122.5** (120.1–125.5) |           134.5 (130.0–140.8) |               142.0 (133.0–147.0) |               **0.95×** |              **0.88×** |            **0.91×** |                **0.86×** |
| `q17`               |      1 |    1,154.6 (1,149.7–1,161.7) |           450.1 (444.2–463.0) |        **382.6** (379.2–409.5) |           398.8 (393.2–402.3) |               562.0 (558.0–565.0) |               **0.33×** |              **0.85×** |            **0.96×** |                **0.68×** |
| `q18`               |    100 |    1,356.5 (1,351.9–1,387.7) |           794.7 (786.9–833.3) |            574.3 (564.1–576.0) |       **460.3** (452.4–473.5) |               574.0 (562.0–591.0) |               **0.42×** |              **0.72×** |                1.25× |                    1.00× |
| `q19`               |      1 |          553.3 (545.9–557.3) |           415.4 (410.4–488.3) |            353.2 (348.4–365.1) |       **327.6** (322.5–338.1) |               414.0 (413.0–418.0) |               **0.64×** |              **0.85×** |                1.08× |                **0.85×** |
| `q20`               |    901 |          453.5 (438.6–494.7) |           315.3 (306.3–317.5) |        **278.3** (277.1–280.9) |           298.7 (291.3–304.5) |               539.0 (535.0–542.0) |               **0.61×** |              **0.88×** |            **0.93×** |                **0.52×** |
| `q21`               |    100 |    1,294.8 (1,276.5–1,314.4) |     1,446.9 (1,425.5–1,497.4) |            717.0 (711.1–755.7) |       **716.6** (709.6–743.7) |         1,390.0 (1,387.0–1,393.0) |               **0.55×** |              **0.50×** |                1.00× |                **0.52×** |
| `q22`               |      7 |          118.8 (116.8–169.7) |           138.1 (132.7–185.3) |        **115.0** (111.8–115.6) |           140.1 (137.5–141.9) |               189.0 (186.0–196.0) |               **0.97×** |              **0.83×** |            **0.82×** |                **0.61×** |
| **GeoMean (22/22)** |      — |                 **455.4 ms** |                  **419.3 ms** |                   **303.1 ms** |                  **302.2 ms** |                      **501.6 ms** |               **0.67×** |              **0.72×** |            **1.00×** |                **0.60×** |
| **Sum (22/22)**     |      — |              **12,818.6 ms** |               **11,524.8 ms** |                 **7,878.8 ms** |                **7,668.4 ms** |                   **18,704.0 ms** |               **0.61×** |              **0.68×** |            **1.03×** |                **0.42×** |

## 2. Scan Volume, CPU Efficiency, and Warm-Cache Verification

The table below pairs exact Linux `mincore` 4 KiB page counts (100% resident
before and after all `550 / 550` measured trials) with Parquet row-group
claims, compressed bytes scanned (`bytes_scanned` for Morsel,
`ParquetPrefetcherReadBytes` for ClickHouse, in decimal MB = `10⁶` bytes), and
total multi-core `exec_cpu_seconds` (`util` = `CPU / wall` out of 8 pinned
cores):

| Query             | `mincore` pages (100%) | Morsel RGs | ClickHouse RGs | Morsel Scanned MB | ClickHouse Scanned MB | Morsel CPU ms (util) | DuckDB CPU ms (util) | ClickHouse CPU ms (util) | ClickHouse / Morsel |
| ----------------- | ---------------------: | ---------: | -------------: | ----------------: | --------------------: | -------------------: | -------------------: | -----------------------: | ------------------: |
| `q1`              |                229,147 |        240 |            240 |             259.7 |                 260.8 |       4,435.0 (7.5×) |       3,404.2 (7.3×) |           5,222.3 (7.3×) |               1.21× |
| `q2`              |                 44,595 |         78 |             78 |              69.1 |                  69.5 |         715.0 (4.9×) |         580.4 (4.8×) |           1,084.9 (3.6×) |               2.05× |
| `q3`              |                297,360 |        310 |            310 |             334.4 |                 336.1 |       2,185.4 (6.8×) |       2,339.9 (6.9×) |           4,026.9 (7.1×) |               1.75× |
| `q4`              |                286,442 |        304 |            304 |             175.1 |                 176.7 |       1,059.7 (6.5×) |       1,180.0 (6.3×) |           1,538.9 (6.6×) |               1.41× |
| `q5`              |                298,107 |        313 |            313 |             374.0 |                 375.8 |       2,726.1 (6.8×) |       2,643.3 (7.1×) |           7,493.7 (4.5×) |               4.17× |
| `q6`              |                229,147 |        240 |            240 |             238.7 |                 239.7 |       2,502.3 (7.5×) |       1,502.9 (7.4×) |           1,380.6 (6.8×) |           **0.61×** |
| `q7`              |                298,106 |        313 |            313 |             408.9 |                 410.7 |       2,534.6 (6.9×) |       2,841.4 (7.0×) |           4,139.3 (6.8×) |               1.67× |
| `q8`              |                303,951 |        322 |            322 |             531.6 |                 533.5 |       3,068.4 (7.0×) |       3,199.6 (7.1×) |           3,320.7 (6.3×) |               1.19× |
| `q9`              |                331,036 |        346 |            346 |             554.7 |                 556.9 |       6,112.7 (7.2×) |       5,896.8 (7.5×) |          20,444.1 (2.7×) |               8.85× |
| `q10`             |                297,361 |        311 |            311 |             335.2 |                 336.9 |       3,180.5 (6.6×) |       2,873.8 (6.5×) |           4,199.6 (6.9×) |               1.25× |
| `q11`             |                 38,750 |         34 |             68 |              38.4 |                  70.5 |         333.0 (4.9×) |         569.7 (6.3×) |           1,035.7 (4.8×) |               3.22× |
| `q12`             |                286,442 |        304 |            304 |             221.3 |                 222.9 |       1,310.1 (6.6×) |       1,515.9 (7.0×) |           3,303.6 (7.1×) |               2.34× |
| `q13`             |                 68,213 |         70 |             70 |             163.2 |                 163.8 |       2,436.3 (6.9×) |       3,755.8 (7.1×) |           3,945.2 (7.2×) |               1.55× |
| `q14`             |                234,991 |        248 |            248 |             373.5 |                 374.7 |       1,805.3 (6.9×) |       2,257.0 (6.9×) |           1,821.7 (6.6×) |               1.05× |
| `q15`             |                229,892 |        241 |            481 |             303.5 |                 606.3 |       2,479.4 (7.0×) |       1,973.6 (7.5×) |           3,054.9 (7.0×) |               1.25× |
| `q16`             |                 44,593 |         41 |             41 |              22.6 |                  23.0 |         647.9 (5.3×) |         629.1 (4.7×) |             577.1 (4.1×) |               1.16× |
| `q17`             |                234,991 |        488 |            488 |             513.3 |                 514.5 |       2,726.6 (7.1×) |       2,975.8 (7.5×) |           3,974.7 (7.1×) |               1.47× |
| `q18`             |                297,360 |        547 |            478 |             249.5 |                 239.2 |       3,947.1 (6.9×) |       3,365.6 (7.3×) |           3,899.6 (6.8×) |           **1.00×** |
| `q19`             |                234,991 |        248 |            248 |             368.3 |                 369.5 |       2,476.5 (7.0×) |       2,424.5 (7.4×) |           2,833.0 (6.8×) |               1.17× |
| `q20`             |                273,741 |        282 |            298 |             347.0 |                 374.8 |       1,811.0 (6.5×) |       2,099.5 (7.0×) |           3,128.8 (5.8×) |               1.94× |
| `q21`             |                287,188 |        786 |            786 |             606.5 |                 608.1 |       4,898.8 (6.8×) |       5,380.7 (7.5×) |           9,595.1 (6.9×) |               1.94× |
| `q22`             |                 68,213 |         76 |             76 |              59.1 |                  80.7 |         608.0 (5.3×) |         744.4 (5.3×) |             811.1 (4.3×) |               1.64× |
| **Total (22/22)** |                      — |  **6,142** |      **6,363** |       **6,547.5** |           **6,944.6** |  **53,999.6** (6.9×) |  **54,154.1** (7.1×) |      **90,831.6** (4.9×) |           **2.37×** |

## 3. Architectural Analysis: Where Each Engine Wins

1. **Parquet Scan & Filter Throughput (`q6`, `q1`, `q14`, `q15`):**
   - On `q6` (pure filtered `SUM(l_extendedprice * l_discount)` over 30M
     `lineitem` rows), **ClickHouse (`204.0 ms`, `1,381 ms` CPU)** and **DuckDB
     (`202.6 ms`, `1,503 ms` CPU)** decode Zstd `Decimal(15,2)` Parquet pages
     with `1.67–1.81×` less CPU than Arrow-rs / DataFusion (`morsel_pushdown`
     `334.9 ms` / `2,502 ms` CPU; `stock_default` `358.6 ms`). ClickHouse's
     native Parquet v3 reader (`input_format_parquet_use_native_reader_v3=1`)
     pushes the entire `l_shipdate`/`l_discount`/`l_quantity` predicate into
     Prewhere.
   - On `q14`, ClickHouse (`276.0 ms`) beats DuckDB (`325.0 ms`, `1.18×`), while
     `morsel_pushdown` (`262.7 ms`) wins the 4-way field via dynamic join filter
     pushdown + adaptive Parquet row filtering.
2. **External Parquet Join Ordering Without Table Statistics (`q9`, `q5`, `q21`,
   `q11`):**
   - ClickHouse's `EXPLAIN` plans confirm that `file('...', Parquet)` views
     report `Output rows: estimated no stats` to ClickHouse's join reorderer
     (`allow_general_join_planning=1`). On multi-way joins this causes
     `SpillingHashJoin(HashJoin)` (`FillRightFirst`) to build massive hash
     tables on `lineitem` (30M rows), `orders` (7.5M rows), and `partsupp` (4M
     rows) before applying selective dimension filters:
     - **`q9` (`7,508.0 ms`, `20.44 s` CPU, `2.7×` util):** Joins
       `((((supplier ⋈ nation) ⋈ lineitem) ⋈ orders) ⋈ partsupp) ⋈ part`,
       deferring `p_name LIKE '%green%'` (~5.5% selectivity) to the top join.
     - **`q5` (`1,677.0 ms`, `7.49 s` CPU, `4.5×` util):** Joins
       `(((nation ⋈ region) ⋈ supplier) ⋈ lineitem) ⋈ orders ⋈ customer`,
       materializing 30M-row `lineitem` on the right before filtering `orders`
       by `o_orderdate`.
     - **`q11` (`218.0 ms`, `68` RGs, `70.5 MB`):** Evaluates the scalar
       subquery in a separate pass (no Stage CSE) and places `partsupp` on the
       right (`FillRightFirst`) build side (`3.22×` slower than Morsel's
       `67.7 ms`).
   - By contrast, both **Morsel DataFusion** (using Parquet footer row-count
     metadata + dynamic join filter pushdown + `#228` Stage CSE) and **DuckDB
     2.0.1** choose small-build join trees and sustain `6.9–7.1×` average CPU
     utilization across all 22 queries. Note that ingesting the dataset into
     ClickHouse's native `MergeTree` storage engine with sorting keys and column
     statistics would address ClickHouse's external-Parquet statistics gap, but
     this benchmark specifically measures ad-hoc query execution directly over
     identical shared Parquet files across all four engines.
3. **Stage CSE & Dynamic Filter Pushdown (`q15`, `q11`, `q17`, `q18`, `q20`):**
   - On `q15`, Morsel (`351.8 ms`, `241` RGs, `303.5 MB`) scans `lineitem` once
     via `#228` Stage CSE, while ClickHouse (`439.0 ms`, `481` RGs, `606.3 MB`)
     scans `lineitem` twice (yet still beats both `stock_default` `697.3 ms` and
     `stock_pushdown` `897.0 ms`).
   - On `q18`, ClickHouse's `CreatingSets` semi-join prunes `lineitem` to `478`
     RGs (`239.2 MB`, `574.0 ms`), matching `morsel_pushdown` (`574.3 ms`) and
     beating both `stock_default` (`1,356.5 ms`) and `stock_pushdown`
     (`794.7 ms`), while trailing `duckdb_default` (`460.3 ms`).

## Summary

Adding **ClickHouse `clickhouse-local` 26.11.1.2942 (`v26.11.1.2942-stable`,
`clickhouse_default`, `--path <fresh temp dir> --max_threads 8`)** to
`benchmarks/morsel_tpch/harness.py` completes a quiet-host **4-way 22/22 TPC-H
SF=5 Parquet scorecard** with exact Arrow IPC parity against DuckDB 2.0.1 at
both `--sf 0.01` (`27 / 27` unittests) and `--sf 5` and 100% `mincore`
warm-cache verification across all `550 / 550` measured trials. On the exact
same SF5 Parquet files, **Morsel DataFusion (`morsel_pushdown`, `303.1 ms` GM /
`7,878.8 ms` sum) matches DuckDB 2.0.1 (`302.2 ms` GM / `7,668.4 ms` sum) within
`+0.31%` on 22/22 geometric mean while winning `12 / 22` queries overall, sweeps
both Stock DataFusion arms `22 / 22` (`0.67×` vs. `stock_default`, `0.72×` vs.
`stock_pushdown`), and beats ClickHouse `clickhouse-local` 26.11.1.2942 on
`20 / 22` queries (`0.60×` / `1.65×` faster geomean, `0.42×` / `2.37×` faster
sum; `1.53×` geomean excluding `q9`)**.
