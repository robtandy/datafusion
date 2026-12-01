<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Full Official ClickBench 100M-Row (100-File, 14 GB) 4-Way Scorecard: 8c & 16c (#261)

This scorecard scales our **43-query 4-way ClickBench Parquet benchmark suite**
(`q0`–`q42`) **5×** from the 20-file subset (`20,000,000` rows, `2.53 GiB`) to
the **full official ClickBench dataset (`100` partitioned Parquet files,
`99,997,497` rows, `325` row groups, `105` columns, `14,737,666,736` bytes /
`13.73 GiB` / `14.74 GB`)** on quiet `rob-tandy-dduck2` (16 ARM Neoverse-N1
cores, 61 GiB RAM, verified **100.000% warm Linux page cache via `mincore`**),
comparing **Morsel DataFusion (`morsel_pushdown`, `morsel_mode=required`)**,
**Stock DataFusion (`stock_default` and `stock_pushdown`, `morsel_mode=off`)**,
**DuckDB `2.0.1` (`duckdb_default`)**, and **ClickHouse `clickhouse local`
`26.11.5.8` (`clickhouse_default`)** across:

1. **8 pinned cores (`taskset -c 0-7`, `--threads 8`)** — direct 5× data-scaling
   comparison against [post_easy_wins_scorecard.md](post_easy_wins_scorecard.md)
   (20M rows, `#239`).
2. **16 cores (`--threads 16`)** — full-machine Neoverse-N1 scaling comparison.

All prior 20-file scorecards (`README.md` `#230` baseline and
`post_easy_wins_scorecard.md` `#239`) remain preserved intact.

## Executive Summary

- **8 Pinned Cores (`taskset -c 0-7`, `--threads 8`) — Morsel DataFusion ranks
  #2 overall behind ClickHouse on Total GeoMean & Total Sum, beats DuckDB 2.0.1
  on BOTH Total GeoMean (`0.95×`) and Total Sum (`0.87×`, `−7.65 s`), beats
  Stock DataFusion by `1.19×–1.24×` GeoMean / `1.17×–1.32×` Sum, and is #1
  fastest of all 4 engines on 43-query Exec-Only GeoMean (`286.8 ms`):**
  - **43/43 Total GeoMean (8c):** `clickhouse_default` **`389.3 ms`** vs.
    **`morsel_pushdown` `485.0 ms`** (`1.25×` vs. ClickHouse, **`0.95×`** vs.
    `duckdb_default` `512.9 ms`, **`0.84×`** / `1.19×` faster vs.
    `stock_pushdown` `577.3 ms`, **`0.81×`** / `1.24×` faster vs.
    `stock_default` `600.4 ms`).
  - **43/43 Total Sum (8c):** `clickhouse_default` **`36,286.0 ms`** vs.
    **`morsel_pushdown` `49,989.9 ms`** (`1.38×` vs. ClickHouse, **`0.87×`** /
    `−7.65 s` faster vs. `duckdb_default` `57,635.3 ms`, **`0.86×`** / `−8.40 s`
    faster vs. `stock_pushdown` `58,392.5 ms`, **`0.76×`** / `−15.78 s` faster
    vs. `stock_default` `65,770.9 ms`).
  - **43/43 Exec-Only GeoMean (8c):** **`morsel_pushdown` `286.8 ms` (#1)** vs.
    `stock_pushdown` `325.9 ms` (`0.88×`), `stock_default` `332.7 ms` (`0.86×`),
    `clickhouse_default` `353.5 ms` (`0.81×`), and `duckdb_default` `502.4 ms`
    (`0.57×`).
  - **41/41 Non-Metadata Exec-Only GeoMean (`q0`, `q6` excluded, 8c):**
    `clickhouse_default` `385.4 ms` vs. **`morsel_pushdown` `403.3 ms`**
    (**`1.05×`**, within `+17.9 ms` of ClickHouse!), ahead of `stock_pushdown`
    `491.6 ms` (**`0.82×`**), `stock_default` `505.1 ms` (**`0.80×`**), and
    `duckdb_default` `547.4 ms` (**`0.74×`**, `1.36×` faster).
  - **Pairwise query wins (8c):** `morsel_pushdown` beats **`stock_pushdown`**
    on **`33 / 43`**, **`stock_default`** on **`31 / 43`** (plus 1 tie on `q6`
    at `54.1 ms`; `54.098` vs. `54.102 ms` raw), **DuckDB `2.0.1`** on
    **`22 / 43`**, and **ClickHouse `26.11.5.8`** on **`7 / 43`** (`q0`, `q6`,
    `q17`, `q21`, `q23`, `q25`, `q32`), winning **`5 / 43`** outright #1 fastest
    (`q6`, `q17`, `q21`, `q23`, `q25`).
- **16 Cores (`--threads 16`) — Morsel DataFusion completes all 43 official
  100M-row queries in `32.15 s` Total Sum (`1.55×` total / `1.60×` exec-only
  8c→16c speedup; `79.9%` exec parallel efficiency), stays #1 on 43/43 Exec-Only
  GeoMean (`203.9 ms`), matches ClickHouse within `1.02×` (`+5.2 ms`) on 41/41
  Non-Metadata Exec-Only GeoMean (`279.5` vs. `274.3 ms`), and continues beating
  DuckDB (`34.19 s`, `0.94×`) and Stock (`36.61–40.25 s`, `0.80×–0.88×`) on
  Total Sum:**
  - **43/43 Total GeoMean (16c):** `clickhouse_default` **`284.0 ms`** vs.
    `duckdb_default` `340.5 ms` vs. **`morsel_pushdown` `362.3 ms`** (`1.28×`
    vs. ClickHouse, `1.06×` vs. DuckDB due to DataFusion's fixed `~45.9 ms`
    100-file footer registration vs. DuckDB's `4.7 ms`, **`0.86×`** vs.
    `stock_pushdown` `421.4 ms`, **`0.85×`** vs. `stock_default` `427.3 ms`).
  - **43/43 Total Sum (16c):** `clickhouse_default` **`22,863.0 ms`** vs.
    **`morsel_pushdown` `32,154.1 ms`** (`1.41×` vs. ClickHouse, **`0.94×`** /
    `−2.04 s` faster vs. `duckdb_default` `34,192.3 ms`, **`0.88×`** / `−4.45 s`
    faster vs. `stock_pushdown` `36,608.9 ms`, **`0.80×`** / `−8.09 s` faster
    vs. `stock_default` `40,248.8 ms`).
  - **43/43 Exec-Only GeoMean (16c):** **`morsel_pushdown` `203.9 ms` (#1)** vs.
    `stock_default` `224.6 ms` (`0.91×`), `stock_pushdown` `227.5 ms` (`0.90×`),
    `clickhouse_default` `253.7 ms` (`0.80×`), and `duckdb_default` `331.1 ms`
    (`0.62×`).
  - **41/41 Non-Metadata Exec-Only GeoMean (`q0`, `q6` excluded, 16c):**
    `clickhouse_default` `274.3 ms` vs. **`morsel_pushdown` `279.5 ms`**
    (**`1.02×`**, `+5.2 ms`), ahead of `stock_default` `333.7 ms` (**`0.84×`**),
    `stock_pushdown` `337.4 ms` (**`0.83×`**), and `duckdb_default` `360.0 ms`
    (**`0.78×`**, `1.29×` faster).
  - **Pairwise query wins (16c):** `morsel_pushdown` beats **`stock_pushdown`**
    on **`33 / 43`**, **`stock_default`** on **`27 / 43`**, **DuckDB `2.0.1`**
    on **`13 / 43`**, and **ClickHouse `26.11.5.8`** on **`6 / 43`** (`q0`,
    `q6`, `q17`, `q23`, `q25`, `q32`), winning **`3 / 43`** outright #1 fastest
    (`q17`, `q23`, `q25`).
- **Lowest Memory Footprint of All 4 Engines & Zero Spills at Full 100M-Row
  Scale:**
  - Across all 43 queries, **`morsel_pushdown`** achieves the **lowest median
    peak RSS** (`472.2 MiB` at 8c / `579.6 MiB` at 16c) and **lowest worst-case
    peak RSS at 8c (`6.56 GiB` on `q34`)** of all 5 arms (vs. `stock_default`
    `8.95 GiB`, `stock_pushdown` `8.85 GiB`, `clickhouse_default` `7.09 GiB`,
    `duckdb_default` `7.00 GiB`). On `q17`, Morsel peaks at **`0.19 GiB` (8c) /
    `0.28 GiB` (16c)** — **`17.8×–17.9×` less RAM than Stock (`3.46–3.48 GiB`)
    and `13.7×` less than DuckDB (`2.66 GiB`) at 8c**, and **`13.3×–13.8×` less
    RAM than Stock (`3.75–3.89 GiB`) and `10.0×` less than DuckDB (`2.81 GiB`)
    at 16c**.
  - **Zero spills & zero backpressure:** `spill_count = 0`, `spilled_bytes = 0`,
    `spilled_rows = 0`, and `morsel_output_wait_ms <= 0.000048 ms` across all
    `258 / 258` measured Morsel trials (`129` at 8c + `129` at 16c).
- **100% Native Admission, 43/43 4-Way Arrow IPC Parity, 100% `mincore` Warm
  Cache:** All **`43 / 43`** official ClickBench queries run natively under
  `morsel_mode=required` (`0` rejections), **`43 / 43`** queries return non-zero
  rows and pass exact lossless 4-way Arrow IPC parity against DuckDB `2.0.1` on
  all `99,997,497` rows (`0` mismatches), and all **`1,290 / 1,290`** measured
  trials (`645` at 8c + `645` at 16c) verified **`3,598,114 / 3,598,114`
  (100.000%) 4 KiB pages resident** before and after every trial (`0` drops).

### Top-Line 4-Way Summary (Full 100M Rows, 8c & 16c)

| Arm                                               | Cores | 43/43 Total GM | 43/43 Total Sum | 43/43 Exec GM | 41/41 Non-Meta Exec GM | 43/43 Exec Sum | Exec CPU (s) |     Med / Max Peak RSS | vs. `stock_pushdown` (GM / Sum) | vs. `duckdb_default` (GM / Sum) | vs. `clickhouse_default` (GM / Sum) | 8c→16c (Total Sum / Exec Sum) |
| ------------------------------------------------- | ----: | -------------: | --------------: | ------------: | ---------------------: | -------------: | -----------: | ---------------------: | ------------------------------: | ------------------------------: | ----------------------------------: | ----------------------------: |
| **ClickHouse `26.11.5.8` (`clickhouse_default`)** |    8c |   **389.3 ms** | **36,286.0 ms** |      353.5 ms |           **385.4 ms** |   **35,543.0** |            — |     636 MiB / 7.09 GiB |               **0.67× / 0.62×** |               **0.76× / 0.63×** |                       1.00× / 1.00× |                             — |
| **Morsel DataFusion (`morsel_pushdown`, `req`)**  |    8c |       485.0 ms |     49,989.9 ms |  **286.8 ms** |               403.3 ms |       47,536.4 |   **319.54** | **472 MiB / 6.56 GiB** |               **0.84× / 0.86×** |               **0.95× / 0.87×** |                       1.25× / 1.38× |                             — |
| DuckDB `2.0.1` (`duckdb_default`)                 |    8c |       512.9 ms |     57,635.3 ms |      502.4 ms |               547.4 ms |       57,433.4 |       439.41 |     816 MiB / 7.00 GiB |               **0.89× / 0.99×** |                   1.00× / 1.00× |                       1.32× / 1.59× |                             — |
| Stock DataFusion (`stock_pushdown`, `off`)        |    8c |       577.3 ms |     58,392.5 ms |      325.9 ms |               491.6 ms |       55,877.5 |       382.23 |     921 MiB / 8.85 GiB |                   1.00× / 1.00× |                   1.13× / 1.01× |                       1.48× / 1.61× |                             — |
| Stock DataFusion (`stock_default`, `off`)         |    8c |       600.4 ms |     65,770.9 ms |      332.7 ms |               505.1 ms |       63,248.7 |       441.51 |     535 MiB / 8.95 GiB |                   1.04× / 1.13× |                   1.17× / 1.14× |                       1.54× / 1.81× |                             — |
| **ClickHouse `26.11.5.8` (`clickhouse_default`)** |   16c |   **284.0 ms** | **22,863.0 ms** |      253.7 ms |           **274.3 ms** |   **22,128.0** |            — |     764 MiB / 8.21 GiB |               **0.67× / 0.62×** |               **0.83× / 0.67×** |                       1.00× / 1.00× |                 1.59× / 1.61× |
| DuckDB `2.0.1` (`duckdb_default`)                 |   16c |       340.5 ms |     34,192.3 ms |      331.1 ms |               360.0 ms |       33,989.6 |       452.59 |     915 MiB / 7.51 GiB |               **0.81× / 0.93×** |                   1.00× / 1.00× |                       1.20× / 1.50× |             **1.69× / 1.69×** |
| **Morsel DataFusion (`morsel_pushdown`, `req`)**  |   16c |       362.3 ms |     32,154.1 ms |  **203.9 ms** |               279.5 ms |       29,748.8 |   **335.60** | **580 MiB / 7.60 GiB** |               **0.86× / 0.88×** |               1.06× / **0.94×** |                       1.28× / 1.41× |                 1.55× / 1.60× |
| Stock DataFusion (`stock_pushdown`, `off`)        |   16c |       421.4 ms |     36,608.9 ms |      227.5 ms |               337.4 ms |       34,135.8 |       391.74 |     975 MiB / 8.86 GiB |                   1.00× / 1.00× |                   1.24× / 1.07× |                       1.48× / 1.60× |                 1.60× / 1.64× |
| Stock DataFusion (`stock_default`, `off`)         |   16c |       427.3 ms |     40,248.8 ms |      224.6 ms |               333.7 ms |       37,804.8 |       450.81 |     853 MiB / 8.86 GiB |                   1.01× / 1.10× |                   1.25× / 1.18× |                       1.50× / 1.76× |                 1.63× / 1.67× |

_Process-level total CPU (`wait4` `ru_utime + ru_stime`, including startup and
registration; DuckDB arm includes its Python/PyArrow `_duckdb-exec` host
process) summed across 43 queries: **8c:** `clickhouse_default` `276.47 s`,
`morsel_pushdown` `330.25 s`, `stock_pushdown` `392.32 s`, `stock_default`
`451.49 s`, `duckdb_default` `504.26 s`; **16c:** `clickhouse_default`
`297.25 s`, `morsel_pushdown` `347.82 s`, `stock_pushdown` `403.86 s`,
`stock_default` `462.64 s`, `duckdb_default` `543.84 s`._

## Environment, Full 100M-Row Dataset Layout, Warm-Cache Evidence, and Reproduction

### Host, Versions, and Controls

- **Host:** `rob-tandy-dduck2`, Ubuntu `24.04.5 LTS`, Linux `7.0.0-1012-aws`, 16
  ARM Neoverse-N1 cores (1 thread per core), 61 GiB RAM (`cgroup memory.max =
63,778,586,624` bytes / `59.40 GiB`).
- **CPU pinning & thread budgets:**
  - **8c run:** `taskset -c 0-7` (8 dedicated cores), `--threads 8`, batch size
    `8,192`.
  - **16c run:** full 16-core affinity (`0–15`), `--threads 16`, batch size
    `8,192`.
- **Host idle verification (`vmstat -y 1 3`):**
  - 8c run: pre-run `91–93%` idle, post-run `86–93%` idle.
  - 16c run: pre-run `88–92%` idle, post-run `94–98%` idle.
- **Engine versions & build:**
  - DataFusion revision: `688a409d464507b7a11f7ae2ae17733360462ff6`
    (`morsel-execution`, `release-nonlto`, `--locked --no-default-features
--features parquet,sql,datetime_expressions,string_expressions,unicode_expressions,regex_expressions`)
  - Rust `1.99.1` (`58cf8f9c3 2026-10-13`, `aarch64-unknown-linux-gnu`), Cargo
    `1.99.1` (`5f94df478 2026-08-27`)
  - DuckDB `2.0.1`, PyArrow `26.0.1`, NumPy `2.5.5`, Python `3.12.10`
  - ClickHouse `26.11.5.8 (official build)` (`v26.11.5.8-stable`, Linux `arm64`)
- **Dataset layout (`~/.cache/morsel-clickbench/hits_partitioned/`):**
  - `100` official ClickBench partitioned Parquet files
    (`hits_0.parquet`..`hits_99.parquet`), `99,997,497` rows, `325` row groups,
    `105` columns, `14,737,666,736` bytes (`13.73 GiB` / `14.74 GB`) on local
    EC2 NVMe Btrfs (`/dev/mapper/vg_ws_ephemeral-volume1p1`).
  - Unlike the 20-file subset where `q19` and `q41` returned `0` rows, **all
    `43 / 43` queries return non-empty results** at full 100M-row scale (`q19`:
    `4` rows, `q27`: `25` rows, `q28`: `25` rows, `q41`: `10` rows).
- **`mincore` warm page-cache verification:**
  - Evicting unrelated stale cached files (`hits_20`, `morsel-tpch-sf20`, build
    intermediates) via non-destructive `posix_fadvise(POSIX_FADV_DONTNEED)`
    before warming gave `~22 GiB` of free cgroup RAM headroom (above the
    `13.73 GiB` dataset), allowing even the largest high-cardinality hash
    aggregations (`q32`, `q33`, `q34`) to run with **zero page-cache
    evictions**.
  - **`3,598,114 / 3,598,114` (100.000%) 4 KiB pages resident** before and after
    **all `1,290 / 1,290` measured trials** (`645` at 8c + `645` at 16c, `0`
    residency drops).
- **Protocol:** Full 43-query 4-way lossless Arrow IPC parity verified across
  all 5 arms (`harness.py verify`, `0` mismatches) and `43 / 43` native Morsel
  admission verified (`harness.py plan-matrix`, `0` rejections) on all 100M rows
  before timing; `1` unmeasured warmup round + `3` counterbalanced measured
  rounds per query/arm (alternating arm order between odd and even rounds),
  fresh process per trial, OS peak RSS (`peak_rss_bytes`) and process CPU
  (`process_cpu_seconds`) captured via `wait4` after child exit. Note that the
  initial 16c invocation hit its `2400s` outer timeout after completing
  `q0`–`q35` because the unvectorized Python `mincore` page-count loop took
  `1.39 s` per check across `3.6M` pages; after vectorizing `cache_pages` with
  `np.frombuffer` (`2.7×` faster, identical semantics), `q36`–`q42` completed
  immediately on the same quiet host (`94–98%` idle, `100%` `mincore`) and were
  merged with `q0`–`q35` into the complete 645-trial 16c JSONL.

### Exact Reproduction Commands

```bash
set -euo pipefail
work="$HOME/.cache/morsel-clickbench-261"
mkdir -p "$work"
revision=$(git rev-parse HEAD)

# 1. Build detached clickbench_runner at HEAD (no workspace edits).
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
data_dir="$HOME/.cache/morsel-clickbench/hits_partitioned"

# 2. Run all 15/15 morsel_clickbench unit + 50K-row 43-query 4-way smoke tests.
MORSEL_CLICKBENCH_RUNNER="$runner" MORSEL_CLICKBENCH_CLICKHOUSE="$ch" \
  timeout 300s "$py" -B -m unittest discover -s benchmarks/morsel_clickbench -v

# 3. Verify 43/43 native Morsel admission and 43/43 4-way Arrow IPC parity on all 100M rows.
"$py" -B benchmarks/morsel_clickbench/harness.py plan-matrix "$data_dir" --runner "$runner" --threads 8
timeout --kill-after=15s 1800s "$py" -B benchmarks/morsel_clickbench/harness.py verify \
  "$data_dir" --runner "$runner" --clickhouse "$ch" --threads 8 --timeout 300 \
  > "$work/verify_100m.json"

# 4. Run 8-core pinned 43/43 4-way warm-cache benchmark (645 measured trials).
vmstat -y 1 3
timeout --kill-after=15s 3600s taskset -c 0-7 "$py" -B benchmarks/morsel_clickbench/harness.py bench \
  "$data_dir" --runner "$runner" --clickhouse "$ch" --revision "$revision" \
  --threads 8 --timeout 300 --cache warm --warmups 1 --repeats 3 --skip-parity \
  > "$work/clickbench_100m_8c_warm.jsonl"
vmstat -y 1 3

# 5. Run 16-core full-machine 43/43 4-way warm-cache benchmark (645 measured trials).
vmstat -y 1 3
timeout --kill-after=15s 3600s "$py" -B benchmarks/morsel_clickbench/harness.py bench \
  "$data_dir" --runner "$runner" --clickhouse "$ch" --revision "$revision" \
  --threads 16 --timeout 300 --cache warm --warmups 1 --repeats 3 --skip-parity \
  > "$work/clickbench_100m_16c_warm.jsonl"
vmstat -y 1 3

# 6. Post-hoc check: verify every trial's output_rows matches verify_100m.json
#    and confirm 100% mincore residency (0 drops) across all 1,290 trials.
"$py" -B -c "
import json
from pathlib import Path
work = Path('$work')
expected = {q: info['rows'] for q, info in json.loads((work / 'verify_100m.json').read_text())['queries'].items()}
total_trials = 0
for name in ('clickbench_100m_8c_warm.jsonl', 'clickbench_100m_16c_warm.jsonl'):
    for line in (work / name).read_text().splitlines()[1:]:
        t = json.loads(line)
        if t.get('record_type') != 'trial':
            continue
        total_trials += 1
        assert t['output_rows'] == expected[t['case']], (name, t['case'], t['arm'], t['output_rows'], expected[t['case']])
        for k in ('cache_pages_before', 'cache_pages_after'):
            cp = t[k]
            assert cp['resident'] == cp['total'] == 3598114, (name, t['case'], t['arm'], k, cp)
assert total_trials == 1290, total_trials
print(f'Verified {total_trials}/1290 trials: 0 output_rows mismatches, 0 mincore drops')
"

"$py" -B benchmarks/morsel_clickbench/harness.py summarize "$work/clickbench_100m_8c_warm.jsonl"
"$py" -B benchmarks/morsel_clickbench/harness.py summarize "$work/clickbench_100m_16c_warm.jsonl"
git worktree remove --force "$work/pinned"
```

## 1. 8-Core Pinned (`taskset -c 0-7`, `--threads 8`) 43/43 Full-100M 4-Way Scorecard

Medians of 3 counterbalanced measured rounds (after 1 warmup), total in-process
query time in milliseconds (`mincore` 100.000% warm before and after all `645`
trials; **bold** marks the fastest arm per query and ratios `< 1.00x` where
Morsel is faster).

| Query                               | Rows | `morsel_pushdown` ms | `stock_default` ms | `stock_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock-PD | Morsel / DuckDB | Morsel / ClickHouse |
| ----------------------------------- | ---: | -------------------: | -----------------: | ------------------: | ------------------: | ----------------------: | ----------------: | --------------: | ------------------: |
| `q0`                                |    1 |                 56.2 |           **53.9** |                55.3 |                59.1 |                    86.0 |             1.02x |       **0.95x** |           **0.65x** |
| `q1`                                |    1 |                 90.3 |               91.2 |                90.8 |                75.6 |                **67.0** |         **0.99x** |           1.19x |               1.35x |
| `q2`                                |    1 |                148.7 |              157.5 |               153.8 |               159.0 |               **113.0** |         **0.97x** |       **0.94x** |               1.32x |
| `q3`                                |    1 |                154.0 |              155.0 |               155.5 |               175.7 |               **130.0** |         **0.99x** |       **0.88x** |               1.18x |
| `q4`                                |    1 |              1,219.7 |            1,194.6 |             1,194.0 |               609.5 |               **235.0** |             1.02x |           2.00x |               5.19x |
| `q5`                                |    1 |              1,191.4 |            1,169.2 |             1,186.7 |               987.9 |               **466.0** |             1.00x |           1.21x |               2.56x |
| `q6`                                |    1 |             **54.1** |               54.1 |                56.8 |               142.3 |                    69.0 |         **0.95x** |       **0.38x** |           **0.78x** |
| `q7`                                |   18 |                 93.2 |               94.8 |               106.9 |                77.9 |                **74.0** |         **0.87x** |           1.20x |               1.26x |
| `q8`                                |   10 |              1,215.3 |            1,565.4 |             1,579.6 |           **844.6** |                   889.0 |         **0.77x** |           1.44x |               1.37x |
| `q9`                                |   10 |              1,300.3 |            1,701.2 |             1,699.9 |         **1,122.2** |                 1,139.0 |         **0.76x** |           1.16x |               1.14x |
| `q10`                               |   10 |                271.0 |              282.5 |               361.0 |               260.5 |               **257.0** |         **0.75x** |           1.04x |               1.05x |
| `q11`                               |   10 |                307.7 |              318.6 |               401.3 |               294.5 |               **289.0** |         **0.77x** |           1.04x |               1.06x |
| `q12`                               |   10 |                915.0 |            1,097.3 |             1,118.5 |             1,004.3 |               **631.0** |         **0.82x** |       **0.91x** |               1.45x |
| `q13`                               |   10 |              1,804.4 |            1,430.6 |             1,583.3 |             1,549.5 |               **891.0** |             1.14x |           1.16x |               2.03x |
| `q14`                               |   10 |              1,036.2 |            1,097.6 |             1,144.1 |             1,107.8 |               **775.0** |         **0.91x** |       **0.94x** |               1.34x |
| `q15`                               |   10 |                730.5 |            1,393.7 |             1,406.9 |               758.8 |               **342.0** |         **0.52x** |       **0.96x** |               2.14x |
| `q16`                               |   10 |              2,150.2 |            2,659.6 |             2,642.9 |             1,943.2 |             **1,559.0** |         **0.81x** |           1.11x |               1.38x |
| `q17`                               |   10 |            **191.0** |            2,702.1 |             2,711.1 |             1,599.5 |                   525.0 |         **0.07x** |       **0.12x** |           **0.36x** |
| `q18`                               |   10 |              3,882.7 |            5,070.0 |             5,155.2 |             3,360.0 |             **2,752.0** |         **0.75x** |           1.16x |               1.41x |
| `q19`                               |    4 |                143.5 |              140.1 |               152.3 |                90.6 |                **90.0** |         **0.94x** |           1.58x |               1.59x |
| `q20`                               |    1 |              1,475.2 |            1,503.3 |             1,518.9 |             1,740.0 |             **1,370.0** |         **0.97x** |       **0.85x** |               1.08x |
| `q21`                               |   10 |          **1,465.8** |            1,510.1 |             1,740.9 |             1,571.3 |                 1,478.0 |         **0.84x** |       **0.93x** |           **0.99x** |
| `q22`                               |   10 |              2,698.4 |            2,742.8 |             2,592.5 |             2,756.6 |             **2,032.0** |             1.04x |       **0.98x** |               1.33x |
| `q23`                               |   10 |            **338.7** |            8,547.4 |               388.7 |               693.8 |                 1,549.0 |         **0.87x** |       **0.49x** |           **0.22x** |
| `q24`                               |   10 |                146.2 |              163.6 |               161.4 |               205.6 |               **120.0** |         **0.91x** |       **0.71x** |               1.22x |
| `q25`                               |   10 |            **332.3** |              354.2 |               386.7 |               529.0 |                   591.0 |         **0.86x** |       **0.63x** |           **0.56x** |
| `q26`                               |   10 |                150.0 |              169.3 |               194.3 |               207.5 |               **119.0** |         **0.77x** |       **0.72x** |               1.26x |
| `q27`                               |   25 |              1,340.3 |            1,459.3 |             1,586.9 |             1,444.1 |             **1,063.0** |         **0.84x** |       **0.93x** |               1.26x |
| `q28`                               |   25 |              7,240.7 |            7,740.2 |             7,680.7 |            17,621.6 |             **3,030.0** |         **0.94x** |       **0.41x** |               2.39x |
| `q29`                               |    1 |                141.5 |              154.7 |               155.8 |               158.2 |               **127.0** |         **0.91x** |       **0.89x** |               1.11x |
| `q30`                               |   10 |                810.1 |            1,059.1 |             1,066.2 |             1,080.2 |               **802.0** |         **0.76x** |       **0.75x** |               1.01x |
| `q31`                               |   10 |              1,053.9 |          **993.3** |             1,006.0 |             1,214.8 |                 1,027.0 |             1.05x |       **0.87x** |               1.03x |
| `q32`                               |   10 |              4,734.9 |            4,069.5 |             4,087.7 |         **3,039.9** |                 5,011.0 |             1.16x |           1.56x |           **0.94x** |
| `q33`                               |   10 |              4,660.2 |            5,269.7 |             5,252.6 |             3,711.6 |             **2,744.0** |         **0.89x** |           1.26x |               1.70x |
| `q34`                               |   10 |              4,773.2 |            5,262.9 |             5,312.6 |             3,820.9 |             **2,754.0** |         **0.90x** |           1.25x |               1.73x |
| `q35`                               |   10 |                582.3 |            1,215.1 |             1,189.4 |               695.9 |               **296.0** |         **0.49x** |       **0.84x** |               1.97x |
| `q36`                               |   10 |                204.3 |              219.7 |               215.6 |               165.2 |               **139.0** |         **0.95x** |           1.24x |               1.47x |
| `q37`                               |   10 |                140.2 |              131.2 |               141.9 |               152.6 |               **105.0** |         **0.99x** |       **0.92x** |               1.34x |
| `q38`                               |   10 |                131.2 |              137.7 |               126.0 |                95.3 |                **87.0** |             1.04x |           1.38x |               1.51x |
| `q39`                               |   10 |                347.1 |              389.0 |               368.9 |               299.9 |               **252.0** |         **0.94x** |           1.16x |               1.38x |
| `q40`                               |   10 |                 93.8 |               85.9 |                92.0 |            **67.5** |                    77.0 |             1.02x |           1.39x |               1.22x |
| `q41`                               |   10 |                 92.6 |               82.6 |                87.9 |                66.2 |                **66.0** |             1.05x |           1.40x |               1.40x |
| `q42`                               |   10 |                 81.8 |               81.7 |                83.1 |                75.1 |                **68.0** |         **0.98x** |           1.09x |               1.20x |
| **GeoMean (43/43 Morsel-admitted)** |    — |            **485.0** |          **600.4** |           **577.3** |           **512.9** |               **389.3** |         **0.84x** |       **0.95x** |           **1.25x** |
| **Sum (43/43 Morsel-admitted)**     |    — |         **49,989.9** |       **65,770.9** |        **58,392.5** |        **57,635.3** |            **36,286.0** |         **0.86x** |       **0.87x** |           **1.38x** |

## 2. 16-Core Full-Machine (`--threads 16`) 43/43 Full-100M 4-Way Scorecard

Medians of 3 counterbalanced measured rounds (after 1 warmup), total in-process
query time in milliseconds (`mincore` 100.000% warm before and after all `645`
trials).

| Query                               | Rows | `morsel_pushdown` ms | `stock_default` ms | `stock_pushdown` ms | `duckdb_default` ms | `clickhouse_default` ms | Morsel / Stock-PD | Morsel / DuckDB | Morsel / ClickHouse |
| ----------------------------------- | ---: | -------------------: | -----------------: | ------------------: | ------------------: | ----------------------: | ----------------: | --------------: | ------------------: |
| `q0`                                |    1 |                 54.0 |               55.0 |                54.5 |            **46.4** |                    77.0 |         **0.99x** |           1.16x |           **0.70x** |
| `q1`                                |    1 |                 74.3 |               73.0 |                75.7 |            **57.4** |                    63.0 |         **0.98x** |           1.29x |               1.18x |
| `q2`                                |    1 |                104.4 |              111.3 |               114.6 |               104.7 |                **88.0** |         **0.91x** |       **1.00x** |               1.19x |
| `q3`                                |    1 |                122.5 |              112.8 |               116.3 |               110.4 |               **102.0** |             1.05x |           1.11x |               1.20x |
| `q4`                                |    1 |                767.4 |              707.8 |               749.2 |               417.5 |               **162.0** |             1.02x |           1.84x |               4.74x |
| `q5`                                |    1 |                793.9 |              755.5 |               727.0 |               608.1 |               **295.0** |             1.09x |           1.31x |               2.69x |
| `q6`                                |    1 |                 56.0 |               56.1 |            **53.5** |                89.7 |                    62.0 |             1.05x |       **0.62x** |           **0.90x** |
| `q7`                                |   18 |                 77.7 |               77.9 |                85.6 |            **56.4** |                    71.0 |         **0.91x** |           1.38x |               1.09x |
| `q8`                                |   10 |                755.4 |              895.4 |               961.0 |           **510.3** |                   530.0 |         **0.79x** |           1.48x |               1.43x |
| `q9`                                |   10 |                948.9 |              968.3 |             1,025.3 |           **662.6** |                   685.0 |         **0.93x** |           1.43x |               1.39x |
| `q10`                               |   10 |                186.8 |              187.0 |               245.1 |           **166.0** |                   168.0 |         **0.76x** |           1.13x |               1.11x |
| `q11`                               |   10 |                221.6 |              210.0 |               315.4 |           **193.6** |                   196.0 |         **0.70x** |           1.14x |               1.13x |
| `q12`                               |   10 |                613.7 |              689.9 |               695.3 |               609.7 |               **425.0** |         **0.88x** |           1.01x |               1.44x |
| `q13`                               |   10 |              1,190.5 |              917.9 |             1,028.9 |               887.2 |               **573.0** |             1.16x |           1.34x |               2.08x |
| `q14`                               |   10 |                658.2 |              679.7 |               686.3 |               625.7 |               **486.0** |         **0.96x** |           1.05x |               1.35x |
| `q15`                               |   10 |                496.7 |              828.8 |               840.2 |               462.1 |               **231.0** |         **0.59x** |           1.07x |               2.15x |
| `q16`                               |   10 |              1,294.2 |            1,560.8 |             1,627.2 |             1,130.2 |               **990.0** |         **0.80x** |           1.15x |               1.31x |
| `q17`                               |   10 |            **142.7** |            1,634.2 |             1,597.0 |               996.9 |                   350.0 |         **0.09x** |       **0.14x** |           **0.41x** |
| `q18`                               |   10 |              2,393.8 |            3,088.3 |             3,116.3 |             1,950.9 |             **1,617.0** |         **0.77x** |           1.23x |               1.48x |
| `q19`                               |    4 |                113.2 |              109.4 |               120.7 |            **69.3** |                    79.0 |         **0.94x** |           1.63x |               1.43x |
| `q20`                               |    1 |                928.2 |              934.5 |               944.8 |               981.5 |               **823.0** |         **0.98x** |       **0.95x** |               1.13x |
| `q21`                               |   10 |              1,087.4 |              940.4 |             1,108.5 |               918.0 |               **890.0** |         **0.98x** |           1.18x |               1.22x |
| `q22`                               |   10 |              1,676.0 |            1,662.9 |             1,630.6 |             1,662.1 |             **1,219.0** |             1.03x |           1.01x |               1.37x |
| `q23`                               |   10 |            **273.3** |            5,091.0 |               376.3 |               473.4 |                   968.0 |         **0.73x** |       **0.58x** |           **0.28x** |
| `q24`                               |   10 |                127.5 |              133.3 |               136.6 |               143.4 |               **105.0** |         **0.93x** |       **0.89x** |               1.21x |
| `q25`                               |   10 |            **229.1** |              247.3 |               264.9 |               306.2 |                   393.0 |         **0.86x** |       **0.75x** |           **0.58x** |
| `q26`                               |   10 |                133.6 |              146.3 |               167.0 |               139.4 |               **104.0** |         **0.80x** |       **0.96x** |               1.28x |
| `q27`                               |   25 |                865.4 |              919.2 |             1,050.0 |               800.9 |               **672.0** |         **0.82x** |           1.08x |               1.29x |
| `q28`                               |   25 |              4,125.4 |            4,179.7 |             4,413.2 |            10,017.8 |             **1,895.0** |         **0.93x** |       **0.41x** |               2.18x |
| `q29`                               |    1 |                111.4 |              121.4 |               123.7 |               116.7 |               **107.0** |         **0.90x** |       **0.95x** |               1.04x |
| `q30`                               |   10 |                525.4 |              641.2 |               606.4 |               613.6 |               **460.0** |         **0.87x** |       **0.86x** |               1.14x |
| `q31`                               |   10 |                680.2 |              650.0 |               683.3 |               754.3 |               **635.0** |         **1.00x** |       **0.90x** |               1.07x |
| `q32`                               |   10 |              2,844.3 |            2,775.5 |             2,798.2 |         **1,830.1** |                 2,941.0 |             1.02x |           1.55x |           **0.97x** |
| `q33`                               |   10 |              2,978.8 |            3,263.1 |             3,105.2 |             2,161.9 |             **1,692.0** |         **0.96x** |           1.38x |               1.76x |
| `q34`                               |   10 |              3,024.4 |            3,021.0 |             3,127.6 |             2,261.8 |             **1,737.0** |         **0.97x** |           1.34x |               1.74x |
| `q35`                               |   10 |                403.4 |              679.8 |               705.8 |               420.5 |               **202.0** |         **0.57x** |       **0.96x** |               2.00x |
| `q36`                               |   10 |                195.9 |              215.4 |               212.2 |               156.5 |               **137.0** |         **0.92x** |           1.25x |               1.43x |
| `q37`                               |   10 |                140.3 |              128.3 |               141.1 |               135.1 |               **104.0** |         **0.99x** |           1.04x |               1.35x |
| `q38`                               |   10 |                134.6 |              134.9 |               126.4 |            **81.5** |                    87.0 |             1.07x |           1.65x |               1.55x |
| `q39`                               |   10 |                339.0 |              397.7 |               390.3 |               282.1 |               **239.0** |         **0.87x** |           1.20x |               1.42x |
| `q40`                               |   10 |                 93.0 |               86.3 |                91.7 |            **57.7** |                    73.0 |             1.01x |           1.61x |               1.27x |
| `q41`                               |   10 |                 90.9 |               81.4 |                87.9 |            **54.4** |                    65.0 |             1.03x |           1.67x |               1.40x |
| `q42`                               |   10 |                 80.8 |               79.2 |                82.2 |                68.7 |                **65.0** |         **0.98x** |           1.18x |               1.24x |
| **GeoMean (43/43 Morsel-admitted)** |    — |            **362.3** |          **427.3** |           **421.4** |           **340.5** |               **284.0** |         **0.86x** |       **1.06x** |           **1.28x** |
| **Sum (43/43 Morsel-admitted)**     |    — |         **32,154.1** |       **40,248.8** |        **36,608.9** |        **34,192.3** |            **22,863.0** |         **0.88x** |       **0.94x** |           **1.41x** |

## 3. Execution-Only Breakdown & Fixed 100-File Registration Tax

Scaling from 20 to 100 Parquet files increased DataFusion's per-query footer
registration (`register_parquet` + `CREATE VIEW hits`) from `12.5 ms` to
**`45.0–45.9 ms` median** (`1,934.6–1,976.0 ms` summed across 43 queries, plus
`425.7–515.9 ms` planning), compared to **`4.7 ms` median (`201.7–203.3 ms`
sum)** for DuckDB and **`17.0 ms` median (`732.0–736.0 ms` sum)** for
ClickHouse. Because registration does not parallelize further between 8 and 16
cores, separating execution-only time reveals true engine compute throughput:

| Metric                                                 | `morsel_pushdown` | `clickhouse_default` | `duckdb_default` | `stock_pushdown` | `stock_default` | Morsel Rank |
| ------------------------------------------------------ | ----------------: | -------------------: | ---------------: | ---------------: | --------------: | ----------: |
| **8c — 43/43 Exec-Only GeoMean**                       |      **286.8 ms** |             353.5 ms |         502.4 ms |         325.9 ms |        332.7 ms |    **#1/5** |
| **8c — 41/41 Non-Meta Exec-Only GeoMean (`q0`,`q6`)**  |          403.3 ms |         **385.4 ms** |         547.4 ms |         491.6 ms |        505.1 ms |        #2/5 |
| **8c — 43/43 Exec-Only Sum**                           |       47,536.4 ms |      **35,543.0 ms** |      57,433.4 ms |      55,877.5 ms |     63,248.7 ms |        #2/5 |
| **8c — 43/43 Register + Plan Sum**                     |        2,450.5 ms |             736.0 ms |     **201.7 ms** |       2,506.2 ms |      2,504.1 ms |           — |
| **16c — 43/43 Exec-Only GeoMean**                      |      **203.9 ms** |             253.7 ms |         331.1 ms |         227.5 ms |        224.6 ms |    **#1/5** |
| **16c — 41/41 Non-Meta Exec-Only GeoMean (`q0`,`q6`)** |          279.5 ms |         **274.3 ms** |         360.0 ms |         337.4 ms |        333.7 ms |        #2/5 |
| **16c — 43/43 Exec-Only Sum**                          |       29,748.8 ms |      **22,128.0 ms** |      33,989.6 ms |      34,135.8 ms |     37,804.8 ms |        #2/5 |
| **16c — 43/43 Register + Plan Sum**                    |        2,401.7 ms |             732.0 ms |     **203.3 ms** |       2,440.4 ms |      2,441.8 ms |           — |

- On **43/43 Exec-Only GeoMean**, **`morsel_pushdown` is #1 fastest of all 4
  engines at both 8c (`286.8 ms`) and 16c (`203.9 ms`)**.
- On **41/41 Non-Metadata Exec-Only GeoMean (`q0`, `q6` excluded)**,
  **`morsel_pushdown` sits within `1.05×` of ClickHouse at 8c (`403.3` vs.
  `385.4 ms`) and `1.02×` (`+5.2 ms`, essentially tied) at 16c (`279.5` vs.
  `274.3 ms`)**, while beating DuckDB by **`1.36×` (8c)** and **`1.29×` (16c)**
  and beating `stock_pushdown` by **`1.22×` (8c)** and **`1.21×` (16c)**.

## 4. Scaling Analysis: 5× Data Scale (20M → 100M, 8c) and 2× Core Scale (8c → 16c, 100M)

### 4.1 5× Data Scale Comparison (8c: `#239` 20M Rows → `#261` 100M Rows)

| Arm                  | 20M Total GM (ms) | 100M Total GM (ms) | 5× Data GM Factor | 20M Total Sum (ms) | 100M Total Sum (ms) | 5× Data Sum Factor |
| -------------------- | ----------------: | -----------------: | ----------------: | -----------------: | ------------------: | -----------------: |
| `morsel_pushdown`    |             136.4 |              485.0 |         **3.56×** |           10,736.5 |            49,989.9 |          **4.66×** |
| `stock_pushdown`     |             161.8 |              577.3 |             3.57× |           12,507.9 |            58,392.5 |              4.67× |
| `stock_default`      |             163.2 |              600.4 |             3.68× |           13,900.4 |            65,770.9 |              4.73× |
| `duckdb_default`     |             158.1 |              512.9 |             3.24× |           14,295.8 |            57,635.3 |              4.03× |
| `clickhouse_default` |             142.8 |              389.3 |             2.73× |            8,929.0 |            36,286.0 |              4.06× |

Key 5× data-scaling observations:

- **Sub-linear overall scaling (`3.56×` GM / `4.66×` Sum for `5.00×` rows):**
  `morsel_pushdown` scales cleanly below `5×` on both GeoMean and Total Sum,
  retaining its `0.84×` GeoMean / `0.86×` Sum lead over `stock_pushdown` and
  `0.81×` GM / `0.76×` Sum lead over `stock_default`.
- **Dynamic pruning & early termination shine even brighter at 100M rows:**
  - **`q23` (`SELECT * WHERE URL LIKE '%google%' ORDER BY EventTime LIMIT 10`):**
    scales only **`1.58×`** (`214.3 → 338.7 ms`), claiming just `50 / 325` row
    groups (`678.6 MiB` scanned vs. `946.1 MiB` on `stock_pushdown`) to beat
    ClickHouse by **`4.57×`** (`1,549.0 ms`), DuckDB by **`2.05×`** (`693.8 ms`),
    and `stock_default` by **`25.2×`** (`8,547.4 ms`).
  - **`q17` (`GROUP BY UserID, SearchPhrase LIMIT 10`):** scales **`3.36×`**
    (`56.8 → 191.0 ms`), beating ClickHouse by **`2.75×`**, DuckDB by
    **`8.37×`**, and Stock DataFusion by **`14.2×`**.
  - **`q24` (`2.22×`) and `q26` (`2.16×`):** dynamic TopN pushdown prunes
    `284–285 / 325` row groups (`40–41` claimed, `115–117 MiB` scanned).
  - **`q36`–`q42` (`CounterID = 62`):** Parquet min/max pruning eliminates
    `321 / 325` row groups (`98.8%`), so only `4` row groups survive across all
    100 files (`1.19×–1.96×` scaling).
- **Cache-footprint inflection on `q4` (`COUNT(DISTINCT UserID)`):** `q4` scales
  `8.43×` on Morsel (`144.7 → 1,219.7 ms`) and `6.93×` on `stock_pushdown`
  (`172.2 → 1,194.0 ms`) as ~17.6M distinct 64-bit `UserID`s spill out of L2/L3
  cache into DRAM random probes (`839 MiB` RSS), while ClickHouse's specialized
  `uniq` hash set scales only `3.26×` (`72 → 235 ms`).

### 4.2 8c → 16c Core-Scaling Efficiency (Full 100M Rows)

| Arm                  | 8c→16c Total GM (Eff) | 8c→16c Total Sum (Eff) | 8c→16c Exec GM43 | 8c→16c Non-Meta Exec GM41 | 8c→16c Exec Sum (Eff) |
| -------------------- | --------------------: | ---------------------: | ---------------: | ------------------------: | --------------------: |
| `morsel_pushdown`    |       1.34× (`66.9%`) |        1.55× (`77.7%`) |            1.41× |                     1.44× |       1.60× (`79.9%`) |
| `clickhouse_default` |       1.37× (`68.5%`) |        1.59× (`79.4%`) |            1.39× |                     1.41× |       1.61× (`80.3%`) |
| `stock_pushdown`     |       1.37× (`68.5%`) |        1.60× (`79.8%`) |            1.43× |                     1.46× |       1.64× (`81.8%`) |
| `stock_default`      |       1.41× (`70.3%`) |        1.63× (`81.7%`) |            1.48× |                     1.51× |       1.67× (`83.7%`) |
| `duckdb_default`     |   **1.51× (`75.3%`)** |    **1.69× (`84.3%`)** |        **1.52×** |                 **1.52×** |   **1.69× (`84.5%`)** |

- **Heavy queries scale strongly on Morsel (`1.55×–1.77×` exec speedup,
  `78%–89%` parallel efficiency):** `q28` (`1.77×` exec, `7,240.7 → 4,125.4 ms`
  total), `q16` (`1.69×` exec), `q32` (`1.68×` exec, `4,734.9 → 2,844.3 ms`),
  `q8` (`1.65×` exec), `q18` (`1.64×` exec, `3,882.7 → 2,393.8 ms`), `q4` /
  `q14` / `q20` / `q22` (`1.63×` exec), `q30` / `q31` (`1.60×` exec), `q27` /
  `q34` (`1.59×` exec), and `q33` (`1.57×` exec).
- **Why Total GeoMean scales less (`1.34×`) than Exec Sum (`1.60×`, matching
  ClickHouse's `1.61×`):** two fixed-concurrency effects dominate short queries:
  (1) DataFusion's `~45.9 ms` 100-file footer registration is identical at 8c
  and 16c (`q0`, `q6` stay at `54–56 ms`), and (2) `q36`–`q42` only have `4`
  surviving row groups after min/max pruning (`1.00×–1.04×` scaling from 8c→16c).

## 5. Memory Footprint, Spill Metrics, and Scan Efficiency

### 5.1 Peak RSS Across All 5 Arms (Top 12 Memory-Intensive Queries at 100M Rows)

OS-measured child process peak RSS (`wait4` `ru_maxrss`, median of 3 measured
repeats, in GiB). Note two measurement caveats: (1) the 8c and 16c JSONLs were
collected prior to switching `_run_subprocess_rusage` to its isolated
`python -S` `fork`+`execvp`+`wait4` launcher, so Linux `vfork`/`exec_mmap`
imposed a harness-inherited floor of `F = 129.6 MiB` (`135,933,952` bytes) at
8c and `130.1 MiB` (`136,421,376` bytes) at 16c on tiny metadata/scan queries;
every published value below (`>= 199 MiB` on `q17`, `>= 472 MiB` across all
43-query medians, and `>= 6.56 GiB` across all 43-query maxima) is strictly
above `F` (spot-checked `q17` Morsel 8c with the fixed fork launcher = `196.5
MiB`), and (2) `duckdb_default` peak RSS (and `process_cpu_seconds`) includes
its Python/PyArrow `_duckdb-exec` host process:

| Query           |    Morsel 8c | Stock-Def 8c | Stock-PD 8c | DuckDB 8c | ClickHouse 8c |  Morsel 16c | Stock-Def 16c | Stock-PD 16c |   DuckDB 16c | ClickHouse 16c |
| --------------- | -----------: | -----------: | ----------: | --------: | ------------: | ----------: | ------------: | -----------: | -----------: | -------------: |
| `q34`           |    **6.54G** |        8.64G |       8.77G |     6.63G |         6.99G |       7.29G |         8.79G |        8.72G |    **6.63G** |          8.05G |
| `q33`           |    **6.39G** |        8.71G |       8.69G |     6.62G |         6.93G |       7.21G |         8.60G |        8.74G |    **6.70G** |          8.08G |
| `q32`           |        5.43G |        6.94G |       6.93G |     7.00G |     **2.80G** |       6.62G |         7.57G |        7.74G |        7.46G |      **3.16G** |
| `q18`           |        3.94G |        6.33G |       6.36G |     5.54G |     **3.44G** |       4.53G |         6.51G |        6.50G |        5.91G |      **3.81G** |
| `q28`           |    **1.85G** |        2.66G |       2.73G |     2.95G |         4.19G |   **2.26G** |         3.06G |        3.17G |        2.95G |          5.34G |
| `q16`           |    **2.15G** |        3.45G |       3.48G |     2.62G |         2.32G |   **2.54G** |         3.79G |        3.77G |        2.79G |          2.69G |
| `q17`           |    **0.19G** |        3.46G |       3.48G |     2.66G |         0.69G |   **0.28G** |         3.89G |        3.75G |        2.81G |          1.00G |
| `q22`           |        1.24G |    **0.76G** |       1.49G |     1.89G |         2.28G |       1.87G |     **1.20G** |        2.40G |        2.64G |          3.83G |
| `q27`           |        0.77G |    **0.52G** |       1.00G |     1.34G |         1.99G |       1.12G |     **0.83G** |        1.67G |        1.74G |          3.14G |
| `q23`           |    **0.76G** |        1.79G |       0.91G |     1.67G |         1.76G |   **0.83G** |         3.02G |        1.79G |        1.91G |          2.76G |
| `q21`           |        0.88G |    **0.54G** |       1.24G |     1.41G |         1.76G |       1.94G |     **0.86G** |        1.90G |        2.00G |          2.86G |
| `q20`           |        0.75G |    **0.50G** |       0.51G |     1.29G |         1.71G |       1.10G |     **0.82G** |        0.84G |        1.74G |          2.54G |
| **43-Q Median** |  **472 MiB** |      535 MiB |     921 MiB |   816 MiB |       636 MiB | **580 MiB** |       853 MiB |      975 MiB |      915 MiB |        764 MiB |
| **43-Q Max**    | **6.56 GiB** |     8.95 GiB |    8.85 GiB |  7.00 GiB |      7.09 GiB |    7.60 GiB |      8.86 GiB |     8.86 GiB | **7.51 GiB** |       8.21 GiB |

### 5.2 Spill, Backpressure, and Scan Volume Summary

- **Spills (`spill_count`, `spilled_bytes`, `spilled_rows`):** **`0` spills, `0`
  bytes, `0` rows** across all `258` measured `morsel_pushdown` trials, all
  `258` `stock_default` trials, and all `258` `stock_pushdown` trials (at both
  8c and 16c).
- **Pipeline backpressure (`morsel_output_wait_ms`):** max `0.000024 ms` at 8c
  and `0.000048 ms` at 16c across all `258` Morsel trials (effectively zero).
- **Total bytes scanned (sum of 43 query medians):**
  - **8c:** **`morsel_pushdown` `30.19 GiB`** vs. `stock_pushdown` `30.38 GiB`
    vs. `stock_default` `43.45 GiB` (`−30.5%` less I/O than `stock_default`).
  - **16c:** **`morsel_pushdown` `30.26 GiB`** vs. `stock_pushdown` `30.72 GiB`
    vs. `stock_default` `43.19 GiB`.
- **Internal Morsel metrics on highlight queries (8c medians):**
  - **`q17`:** `135.43 ms` exec (`2,653.53 ms` Stock-PD), `235.9 MiB` scanned
    (`611.5 MiB` Stock-PD), `274 / 325` RGs (`274 rf / 0 bulk`), `199 MiB` RSS
    (`3,565 MiB` Stock-PD).
  - **`q23`:** `280.01 ms` exec (`324.27 ms` Stock-PD), `678.6 MiB` scanned
    (`946.1 MiB` Stock-PD), `50 / 325` RGs (`50 rf / 0 bulk`), `776 MiB` RSS
    (`937 MiB` Stock-PD).
  - **`q24` / `q26`:** `90.01 / 93.65 ms` exec, `41 / 40` RGs claimed (of `325`),
    `115.3 / 117.3 MiB` scanned (`136.7 / 140.9 MiB` Stock-PD).
  - **`q0` / `q6`:** `0.26 / 0.27 ms` exec, `0` RGs claimed, `0` bytes scanned
    (`Source::MetadataValues` exact Parquet metadata folding).

## 6. Remaining Gap Analysis vs. ClickHouse on 100M-Row Total Sum

Excluding `q28` (`REGEXP_REPLACE`) alone cuts the 8c sum gap to ClickHouse by
`30.7%` (and `24.0%` at 16c); the top 8 long-tail queries explain **`91.7%`**
(`12,566.6 / 13,703.9 ms`) of the total sum difference at 8c and **`83.5%`**
(`7,760.2 / 9,291.1 ms`) at 16c:

| Query | 8c Morsel (ms) | 8c ClickHouse (ms) | 8c Delta (% of Gap) | 16c Morsel (ms) | 16c ClickHouse (ms) | 16c Delta (% of Gap) | Primary Bottleneck                                                              |
| ----- | -------------: | -----------------: | ------------------: | --------------: | ------------------: | -------------------: | ------------------------------------------------------------------------------- |
| `q28` |        7,240.7 |            3,030.0 |  +4,210.7 (`30.7%`) |         4,125.4 |             1,895.0 |   +2,230.4 (`24.0%`) | `REGEXP_REPLACE` throughput (`regex` crate vs. ClickHouse RE2 fast path)        |
| `q34` |        4,773.2 |            2,754.0 |  +2,019.2 (`14.7%`) |         3,024.4 |             1,737.0 |   +1,287.4 (`13.9%`) | High-cardinality `GROUP BY 1, "URL"` string hash table (~20M distinct URLs)     |
| `q33` |        4,660.2 |            2,744.0 |  +1,916.2 (`14.0%`) |         2,978.8 |             1,692.0 |   +1,286.8 (`13.8%`) | High-cardinality single-string `GROUP BY "URL"` hash table                      |
| `q18` |        3,882.7 |            2,752.0 |   +1,130.7 (`8.3%`) |         2,393.8 |             1,617.0 |      +776.8 (`8.4%`) | Multi-key high-cardinality `GROUP BY ("UserID", minute, "SearchPhrase")`        |
| `q4`  |        1,219.7 |              235.0 |     +984.7 (`7.2%`) |           767.4 |               162.0 |      +605.4 (`6.5%`) | `COUNT(DISTINCT "UserID")` (~17.6M distinct 64-bit IDs vs. ClickHouse `uniq`)   |
| `q13` |        1,804.4 |              891.0 |     +913.4 (`6.7%`) |         1,190.5 |               573.0 |      +617.5 (`6.6%`) | `GROUP BY "SearchPhrase"` + `COUNT(DISTINCT "UserID")`                          |
| `q5`  |        1,191.4 |              466.0 |     +725.4 (`5.3%`) |           793.9 |               295.0 |      +498.9 (`5.4%`) | `COUNT(DISTINCT "SearchPhrase")` (high-cardinality string distinct)             |
| `q22` |        2,698.4 |            2,032.0 |     +666.4 (`4.9%`) |         1,676.0 |             1,219.0 |      +457.0 (`4.9%`) | Multi-`LIKE` filter + `GROUP BY "SearchPhrase"` with `COUNT(DISTINCT "UserID")` |

Meanwhile, Morsel's biggest individual wins over ClickHouse at full 100M rows
are **`q23`** (`−1,210.3 ms`, `0.22×` at 8c; `−694.7 ms`, `0.28×` at 16c),
**`q17`** (`−334.0 ms`, `0.36×` at 8c; `−207.3 ms`, `0.41×` at 16c), **`q32`**
(`−276.1 ms`, `0.94×` at 8c; `−96.7 ms`, `0.97×` at 16c), and **`q25`**
(`−258.7 ms`, `0.56×` at 8c; `−163.9 ms`, `0.58×` at 16c).

## Verification Checklist

- **Native admission:** `43 / 43` queries admitted under `morsel_mode=required`
  on the 100-file (100M-row) dataset (`0` rejections).
- **4-way Arrow IPC parity:** `43 / 43` queries verified lossless Arrow parity
  across all 5 arms (`duckdb_default`, `stock_default`, `stock_pushdown`,
  `morsel_pushdown`, `clickhouse_default`) on all `99,997,497` rows (`0`
  mismatches), and all `1,290 / 1,290` measured trials matched expected
  `output_rows`.
- **`mincore` warm-cache residency:** `3,598,114 / 3,598,114` (100.000%) 4 KiB
  pages resident before and after all `1,290 / 1,290` measured trials (`0`
  drops).
- **Unit & smoke test suite:** `15 / 15` tests in
  `benchmarks/morsel_clickbench/test_harness.py` passed.
