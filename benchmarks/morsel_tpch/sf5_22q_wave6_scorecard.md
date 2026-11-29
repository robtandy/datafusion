<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# TPC-H SF5 Wave-6 22/22 3-Way Scorecard: Post Materialized CTE & Stage CSE (`#228`) (#229)

This scorecard reports the **Wave-6 complete 22/22 standard TPC-H (`q1`–`q22`)
3-way comparison at Scale Factor 5 (`--sf 5`)** between **Morsel DataFusion
(`morsel_mode=required`)**, **Stock DataFusion (`morsel_mode=off`, both
`stock_default` and `stock_pushdown`)**, and **DuckDB 2.0.1** on quiet
`rob-tandy-dduck2` (8 pinned ARM Neoverse-N1 cores, verified 100% warm Linux
page cache via `mincore`) after **Materialized CTE & Common Subplan (Stage)
CSE (`#228` / PR `#233`)** merged onto `morsel-execution`:

1. **Shared Aggregate Stage CSE (`q15`):** Automatically deduplicates the
   inlined `revenue0` (`GROUP BY l_suppkey`) subplan into a single materialized
   `Stage cse_0 (shared, consumers=2)` feeding both `scalar_sq_0`
   (`MAX(total_revenue)`) and the root `supplier ⋈ revenue0` join, eliminating
   `q15`'s second `lineitem` Parquet scan completely (`481 → 241` RGs,
   `605.1 → 303.5 MB` scanned, `3 → 2` aggregate finalizations).
2. **Projection-Subsumed Join Stage CSE (`q11`):** Shares the filtered
   `partsupp ⋈ supplier ⋈ nation[GERMANY]` subplan once as
   `Stage cse_0 (shared, consumers=2)` while preserving internal dynamic join
   filter pushdown (`nation → supplier → partsupp`), feeding both `scalar_sq_0`
   (via zero-copy column projection) and the root `GROUP BY ps_partkey`
   aggregate (`68 → 34` RGs, `70.2 → 38.4 MB` scanned, `4 → 2` join build
   finalizations).
3. **Exact Key-Multiplicity Guard & Spill-Safe `MaterializedStage`:** Preserves
   single-consumer cross-`Aggregate` dynamic join filter pushdown (`#206`) on
   `q2`, `q17`, and `q20` and keeps all 20 non-CSE queries bit-for-bit
   unchanged in row groups claimed, `bytes_scanned`, and dynamic filters pushed
   with `0` spills across all 330 measured Morsel trials.

It re-runs the exact `#220` 6-arm warm-cache protocol on the identical SF5
Parquet dataset and host, comparing Wave-6 directly against Wave-5
([sf5_22q_wave5_scorecard.md](sf5_22q_wave5_scorecard.md), `#220`, without
overwriting it) as well as the earlier Wave-4
([sf5_22q_wave4_scorecard.md](sf5_22q_wave4_scorecard.md), `#209`), `#195`
([sf5_22q_final_scorecard.md](sf5_22q_final_scorecard.md)), and `#192`
([sf5_22q_scorecard.md](sf5_22q_scorecard.md)) milestones.

## Executive Summary

- **Single-config Morsel (`morsel_pushdown`, `morsel_mode=required`) reaches
  virtual 22/22 geometric-mean parity with DuckDB 2.0.1 (`1.004×`, within
  `+0.44%` / `+1.36 ms`) while holding a clean `22 / 22` sweep over BOTH
  `stock_default` AND `stock_pushdown`:**
  - **22/22 Geometric Mean:** drops **`318.0 → 306.6 ms`** (**`1.04×` faster**
    raw vs. Wave-5 `#220`, `−11.3 ms` / `−3.6%`; **`~1.05×` normalized** after
    accounting for `+0.8–1.2%` host drift on the unchanged reference arms;
    **`2.34×` faster** vs. `#192`'s `716.3 ms`), beating **`stock_default`
    (`461.8 ms`) at `0.66×` (`1.51×` faster)**, beating **`stock_pushdown`
    (`425.3 ms`) at `0.72×` (`1.39×` faster)**, and closing the gap to
    **DuckDB 2.0.1 (`305.3 ms`)** from **`1.05× → 1.00×` (`1.004×`,
    `+1.36 ms`)** — down from `2.36×` in `#192`, `1.48×` in `#195`, `1.26×` in
    Wave-4, and `1.05×` in Wave-5.
  - **22/22 Sum of Medians:** drops **`8,232.2 → 7,945.3 ms`** (**`1.04×`
    faster** raw, **`−286.8 ms`** unrounded / `−3.5%` vs. Wave-5 `#220`;
    `−15.30 s` / `2.93×` faster vs. `#192`'s `23,240.9 ms`), beating
    **`stock_default` (`13,122.1 ms`) at `0.61×` (`1.65×` faster, `−5.18 s`)**,
    beating **`stock_pushdown` (`11,724.8 ms`) at `0.68×` (`1.48×` faster,
    `−3.78 s`)**, and slashing the sum gap to **DuckDB 2.0.1 (`7,722.1 ms`)**
    from **`1.08× → 1.03×` (`1.029×`, `+223.2 ms` / `+2.89%` total across all
    22 queries — cutting `+580.6 ms` down by `−357.4 ms` / `61.6%`)**.
  - **Per-query `Best Morsel` oracle beats DuckDB 2.0.1 on 22/22 geomean
    (`305.1` vs. `305.3 ms`, `0.999×` / `1.00×`, `−0.18 ms`):** Single-config
    `morsel_pushdown` (`306.6 ms` geomean / `7,945.3 ms` sum) trails the
    per-query `Best Morsel` oracle (`305.1 ms` / `7,919.8 ms`) by just
    **`1.5 ms` (`0.50%`)**, down from `2.0 ms` (`0.64%`) in Wave-5, `3.0 ms` in
    Wave-4, and `17.8 ms` in `#195`. `morsel_pushdown` is the fastest Morsel
    arm on **`15 / 22`** queries and within `0.5–3.4%` on the remaining 7.
  - **Even non-pushdown Morsel now beats BOTH Stock arms on 22/22 geomean:**
    Stage CSE benefits all three Morsel arms equally (`q15` `1.84–1.96×`, `q11`
    `1.49–1.52×`), pushing both `morsel_no_pushdown` (`417.7 ms`) and
    `morsel_pruning` (`415.9 ms`) past **`stock_default` (`461.8 ms`, `0.90×`)**
    AND **`stock_pushdown` (`425.3 ms`, `0.98×`)** on 22/22 geomean.
- **Stage CSE (`#228`) headline before/after deltas (`morsel_pushdown`, Wave-5
  `#220` → Wave-6 `#229`):**
  - **`q15`:** wall time drops **`679.8 → 346.6 ms`** (**`1.96×` faster**,
    `−333.2 ms` / `−49.0%`), **`bytes_scanned` drops `605.1 → 303.5 MB`**
    (`605,140,002 → 303,522,165` bytes, **`1.99×` fewer**, `−49.8%`), **RGs
    claimed drop `481 → 241`** (**`2.00×`**), `aggregate_finalizations` drops
    `3 → 2`, `exec_cpu` drops `4,976.6 → 2,434.8 ms` (`−51.1%`), and
    `decode_work` drops `4,307.9 → 2,111.1 ms` (`2.04×`). Ratio vs.
    `stock_default` improves **`0.96× → 0.49×`** (`2.04×` faster), vs.
    `stock_pushdown` **`0.74× → 0.38×`** (`2.61×` faster), and vs. DuckDB
    2.0.1 **`2.56× → 1.32×`** (slashing the DuckDB gap from `+414.5 ms` down to
    `+84.2 ms`).
  - **`q11`:** wall time drops **`103.2 → 69.2 ms`** (**`1.49×` faster**,
    `−34.0 ms` / `−33.0%`), **`bytes_scanned` drops `70.2 → 38.4 MB`**
    (`70,213,866 → 38,380,103` bytes, **`1.83×` fewer**, `−45.3%`), **RGs
    claimed drop `68 → 34`** (**`2.00×`**), `join_build_finalizations` drops
    `4 → 2`, `exec_cpu` drops `610.7 → 333.5 ms` (`−45.4%`), and `decode_work`
    drops `479.1 → 260.6 ms` (`1.84×`). Ratio vs. `stock_default` improves
    **`0.91× → 0.63×`**, vs. `stock_pushdown` **`0.85× → 0.58×`**, and
    **`q11` flips from `1.14×` behind DuckDB 2.0.1 to `0.71×` ahead (`69.2` vs.
    `97.4 ms`, `1.41×` faster than DuckDB 2.0.1!)**.
  - **Combined CSE pair (`q15 + q11`):** drops **`783.0 → 415.8 ms`**
    (**`1.88×` faster**, **`−367.2 ms`**), cutting `−274` RGs (`−4.3%` of the
    entire 22-query suite) and `−333.5 MB` scanned (`−4.8%` of the entire
    22-query suite) with `0` spills.
- **Head-to-head query wins & zero regressions for single-config
  `morsel_pushdown`:**
  - Beats **`stock_default` on `22 / 22` queries** (`0.32×` on `q17` to `0.98×`
    on `q22`).
  - Beats **`stock_pushdown` on `22 / 22` queries** (`0.38×` on `q15` to `0.96×`
    on `q10`).
  - Beats **DuckDB 2.0.1 on `12 / 22` queries** (more than half the TPC-H
    suite, up from `11 / 22` in Wave-5 and `2 / 22` in Wave-4): **`q13`
    (`0.68×`)**, **`q11` (`0.71×`, new Wave-6 win!)**, **`q14` (`0.79×`)**,
    **`q22` (`0.81×`)**, **`q4` (`0.90×`)**, **`q7` (`0.90×`)**, **`q16`
    (`0.91×`)**, **`q12` (`0.92×`)**, **`q3` (`0.93×`)**, **`q17` (`0.95×`)**,
    **`q20` (`0.97×`)**, and **`q8` (`0.99×`)** — plus 5 more within `1–10%` of
    DuckDB 2.0.1 (`q21` `1.01×`, `q9` `1.08×`, `q19` `1.08×`, `q5` `1.09×`,
    `q10` `1.10×`).
  - **Zero regressions across all 20 non-CSE queries:** All 20 non-CSE queries
    recorded **exact byte-for-byte identical `bytes_scanned`, identical RGs
    claimed, and identical `dyn_filters`** vs. Wave-5 (including single-consumer
    cross-`Aggregate` pushdown queries `q2`, `q17`, and `q20`). Their combined
    20-query sum moved `+1.08%` (`7,449.2 → 7,529.6 ms`, 20Q geomean `+1.39%`),
    tracking the `+0.8–1.2%` session-to-session host drift observed on the
    unchanged reference arms (`duckdb_default` `+0.91%` 20Q sum / `+0.98%` 20Q
    GM; `stock_default` `+2.03%` 20Q sum / `+1.06%` 20Q GM; `stock_pushdown`
    `+1.22%` 20Q GM).
- **100% native admission, 100% DuckDB parity, 100% warm cache, zero spills,
  zero output backpressure:** All `22 / 22` standard TPC-H queries passed
  lossless Arrow IPC parity against **DuckDB 2.0.1** at both `--sf 0.01`
  (`21 / 21` `morsel_tpch` unittests passing) and `--sf 5` across all 6 arms,
  ran strictly under `MorselExec: workers=8` with `morsel_mode=required` (`0`
  fallbacks, `0` rejections), verified **100% `mincore` page residency on all
  `660 / 660` measured trials**, and recorded **`0` spills** and **`0.0 ms`
  `morsel_output_wait`** (max `0.000081 ms`) across all 330 measured Morsel
  trials.

| Arm                                                | `#192` GeoMean | `#195` GeoMean | Wave-4 GeoMean | Wave-5 GeoMean | Wave-6 GeoMean | `W5 → W6` Gain | Wave-6 Sum (22/22) | vs. `stock_default` (GM / Sum) | vs. `stock_pushdown` (GM / Sum) | vs. `duckdb_default` (GM / Sum) |
| -------------------------------------------------- | -------------: | -------------: | -------------: | -------------: | -------------: | -------------: | -----------------: | -----------------------------: | ------------------------------: | ------------------------------: |
| Stock DataFusion (`stock_default`, `off`)          |       462.6 ms |       474.2 ms |       471.3 ms |       458.3 ms |       461.8 ms |          0.99× |        13,122.1 ms |                  1.00× / 1.00× |                   1.09× / 1.12× |                   1.51× / 1.70× |
| Stock DataFusion (`stock_pushdown`, `off`)         |              — |       434.2 ms |       435.7 ms |       421.0 ms |       425.3 ms |          0.99× |        11,724.8 ms |                  0.92× / 0.89× |                   1.00× / 1.00× |                   1.39× / 1.52× |
| Morsel DataFusion (`morsel_no_pushdown`, `req`)    |       690.7 ms |       563.9 ms |       546.0 ms |       432.0 ms |       417.7 ms |      **1.03×** |        12,121.8 ms |              **0.90× / 0.92×** |               **0.98×** / 1.03× |                   1.37× / 1.57× |
| Morsel DataFusion (`morsel_pruning`, `req`)        |              — |       568.4 ms |       550.1 ms |       431.6 ms |       415.9 ms |      **1.04×** |        12,110.4 ms |              **0.90× / 0.92×** |               **0.98×** / 1.03× |                   1.36× / 1.57× |
| **Morsel DataFusion (`morsel_pushdown`, `req`)**   |       716.3 ms |       461.0 ms |       391.2 ms |       318.0 ms |   **306.6 ms** |      **1.04×** |     **7,945.3 ms** |              **0.66× / 0.61×** |               **0.72× / 0.68×** |               **1.00× / 1.03×** |
| **Best Morsel per query (`morsel_mode=required`)** |       679.7 ms |       443.2 ms |       388.1 ms |       315.9 ms |   **305.1 ms** |      **1.04×** |     **7,919.8 ms** |              **0.66× / 0.60×** |               **0.72× / 0.68×** |               **1.00× / 1.03×** |
| **DuckDB 2.0.1 (`duckdb_default`)**                |       304.0 ms |       311.6 ms |       309.5 ms |       301.8 ms |   **305.3 ms** |          0.99× |     **7,722.1 ms** |              **0.66× / 0.59×** |               **0.72× / 0.66×** |               **1.00× / 1.00×** |

_(Baseline stability check: all three unchanged reference arms ran `0.8–1.2%`
slower on 22/22 geomean in Wave-6 than in Wave-5 — `stock_default`
`458.3 → 461.8 ms` (`+0.76%`), `stock_pushdown` `421.0 → 425.3 ms` (`+1.01%`),
and `duckdb_default` `301.8 → 305.3 ms` (`+1.17%`). Pre- and post-run `vmstat`
idle was steady at `87–93%` throughout Wave-6 vs. `92–93%` pre / `99–100%` post
in Wave-5. Because all 6 arms ran counterbalanced in the same session, the
head-to-head ratios are immune to this `~0.8–1.2%` session-to-session host drift
and confirm a genuine `~1.05×` normalized 22/22 geomean improvement from Stage
CSE (`morsel_pushdown / stock_default`: `0.694× → 0.664×`, `1.045×`;
`morsel_pushdown / stock_pushdown`: `0.755× → 0.721×`, `1.047×`;
`morsel_pushdown / duckdb_default`: `1.054× → 1.004×`, `1.049×`).)_

## Environment, Controls, and Reproduction Commands

### Host and Build Metadata

- **Host:** `rob-tandy-dduck2`, Ubuntu 24.04.5 LTS, Linux `7.0.0-1012-aws`,
  16 ARM Neoverse-N1 cores (1 thread/core, 64 KiB L1d / 1 MiB L2 per core,
  32 MiB shared L3), 61 GiB RAM.
- **CPU pinning and threads:** `taskset -c 0-7` (8 dedicated CPUs),
  `--threads 8` (Tokio `worker_threads=8`, `max_blocking_threads=8`,
  `target_partitions=8`; DuckDB `SET threads = 8`), batch size `8,192`.
- **Host idle verification (`vmstat -y 1 3`):**
  - Immediately before 22/22 scorecard: **87–93% idle** (`us 6–12%, sy 1%`).
  - Immediately after 22/22 scorecard: **87–93% idle** (`us 7–12%, sy 0–1%`).
- **Build & versions:**
  - DataFusion revision: `7be141d946a07a336d5deded6dd32eea8e4103ae`
    (`morsel-execution` HEAD after `#228` / PR `#233`), built with
    `--locked --profile release-nonlto -p datafusion --no-default-features --features parquet,sql,datetime_expressions,unicode_expressions --example morsel_tpch_runner`.
  - Rust `1.99.1` (`58cf8f9c3 2026-10-13`, `aarch64-unknown-linux-gnu`), Cargo
    `1.99.1` (`5f94df478 2026-08-27`), Python `3.12.10`, DuckDB `2.0.1`,
    PyArrow `26.0.1`, NumPy `2.5.5`.
- **Dataset & page-cache verification:** Identical deterministic SF5 TPC-H
  Parquet dataset (`43,299,825` rows, `35` Zstd level-3 files, `353` row groups
  at `row_group_size=131,072`, `1,400,570,073` bytes / `1,335.7 MiB` on local
  NVMe Btrfs storage under `$HOME/.cache/issue189/tpch_sf5`). All
  **`660 / 660` measured trials** started and ended with **100% of 4 KiB Parquet
  file pages resident** via Linux `mincore`.
- **Protocol:** Exact `#220` protocol — fresh process per trial, `1` unmeasured
  warmup round + `5` measured counterbalanced rounds (alternating arm order
  between odd and even rounds), `MORSEL_METRICS=1` enabled on every Morsel
  trial, lossless Arrow IPC parity verified against DuckDB 2.0.1 across all 6
  arms before timing. All timings below are medians in milliseconds with
  observed `min–max` in parentheses.

### Exact Reproduction Commands

```bash
set -euo pipefail
b=benchmarks/morsel_tpch
work="$HOME/.cache/issue229"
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
runner="$work/target/release-nonlto/examples/morsel_tpch_runner"

# 2. Create pinned Python venv and run all 21/21 SF=0.01 parity/plan/spill/adaptive-metric unittests.
timeout 120s uv venv --python 3.12.10 "$work/venv"
timeout 180s uv pip install --python "$work/venv/bin/python" -r "$b/requirements.txt"
py="$work/venv/bin/python"
MORSEL_TPCH_RUNNER="$runner" MORSEL_BENCH_REVISION="$revision" \
  timeout 240s "$py" -B -m unittest discover -s "$b" -v

# 3. Reuse deterministic SF5 TPC-H Parquet tables outside Git (or generate fresh).
data_dir="$HOME/.cache/issue189/tpch_sf5"
# timeout 600s "$py" -B "$b/harness.py" generate "$data_dir" --sf 5 --row-group-size 131072

# 4. Run quiet-host warm-cache SF5 22/22 6-arm scorecard (660 timed trials).
vmstat -y 1 3
timeout --kill-after=10s 2400s taskset -c 0-7 "$py" -B "$b/harness.py" bench \
  "$data_dir" --runner "$runner" --revision "$revision" \
  --threads 8 --timeout 180 --cache warm --warmups 1 --repeats 5 \
  --queries all \
  --morsel-arms stock_default,stock_pushdown,morsel_no_pushdown,morsel_pruning,morsel_pushdown,duckdb_default \
  > "$work/sf5_22q_wave6_scorecard.jsonl"
vmstat -y 1 3

# 5. Print summary and 3-way geometric mean table.
"$py" -B "$b/harness.py" summarize "$work/sf5_22q_wave6_scorecard.jsonl"

# 6. Clean up the detached worktree when finished.
git worktree remove --force "$work/pinned"
```

## 1. Full 22/22 TPC-H SF5 3-Way Warm-Cache Scorecard (Wave-6)

Every query verified exact Arrow IPC parity against DuckDB 2.0.1 across all 6
arms before timing and ran with `morsel_mode=required` (`0` fallback, `0`
spills, `100%` `mincore` page residency on all `660 / 660` trials). In the
Morsel columns, **bold** marks the fastest Morsel arm per query
(`morsel_pushdown` wins `15 / 22`, `morsel_no_pushdown` wins `4 / 22`, and
`morsel_pruning` wins `3 / 22`). The ratio columns compare **single-config
`morsel_pushdown`** directly against `stock_default`, `stock_pushdown`, and
`duckdb_default` (`< 1.00×` means single-config Morsel is faster; bold
highlights wins — **22/22 vs. `stock_default`, 22/22 vs. `stock_pushdown`, and
12/22 vs. DuckDB 2.0.1**).

| Query               |   Rows | `stock_default` ms (min–max) | `stock_pushdown` ms (min–max) | `morsel_no_pushdown` ms (min–max) | `morsel_pruning` ms (min–max) | `morsel_pushdown` ms (min–max) | `duckdb_default` ms (min–max) | `morsel_pd` / Stock Def | `morsel_pd` / Stock PD | `morsel_pd` / DuckDB |
| ------------------- | -----: | ---------------------------: | ----------------------------: | --------------------------------: | ----------------------------: | -----------------------------: | ----------------------------: | ----------------------: | ---------------------: | -------------------: |
| `q1`                |      4 |          775.4 (769.9–787.7) |           756.6 (754.4–768.0) |               594.8 (581.1–606.5) |       **591.0** (588.9–604.9) |            593.8 (584.7–601.3) |           468.9 (464.3–472.4) |               **0.77×** |              **0.78×** |                1.27× |
| `q2`                |    100 |          181.4 (177.2–187.8) |           169.0 (166.6–174.0) |               180.9 (176.8–182.3) |           183.6 (178.3–184.9) |        **148.0** (143.6–187.1) |           119.8 (118.3–122.5) |               **0.82×** |              **0.88×** |                1.24× |
| `q3`                |     10 |          508.9 (501.3–511.0) |           383.4 (369.4–412.6) |               511.1 (506.7–522.7) |           516.4 (511.7–522.9) |        **320.4** (315.4–324.9) |           344.6 (335.6–345.5) |               **0.63×** |              **0.84×** |            **0.93×** |
| `q4`                |      5 |          198.0 (193.9–199.1) |           283.3 (281.8–293.3) |           **165.0** (164.2–170.4) |           167.2 (165.0–171.8) |            169.2 (163.5–175.6) |           187.3 (182.5–193.5) |               **0.85×** |              **0.60×** |            **0.90×** |
| `q5`                |      5 |          690.0 (679.6–724.3) |           492.6 (484.4–535.0) |               694.7 (692.2–701.1) |           701.1 (691.8–719.7) |        **405.9** (401.9–410.9) |           372.5 (367.8–373.8) |               **0.59×** |              **0.82×** |                1.09× |
| `q6`                |      1 |          357.5 (352.0–362.6) |           504.0 (502.3–512.1) |           **337.9** (331.8–344.8) |           338.8 (337.1–346.7) |            340.1 (335.9–433.9) |           201.4 (198.4–202.7) |               **0.95×** |              **0.67×** |                1.69× |
| `q7`                |      4 |          859.3 (833.6–909.3) |           491.9 (487.0–497.7) |               737.6 (726.8–742.0) |           744.5 (722.7–758.1) |        **366.1** (363.7–376.4) |           405.3 (401.9–410.0) |               **0.43×** |              **0.74×** |            **0.90×** |
| `q8`                |      2 |          655.5 (648.3–659.2) |           638.2 (631.8–650.4) |               671.5 (663.9–708.7) |           677.4 (674.0–684.2) |        **444.2** (440.4–496.6) |           447.4 (439.7–456.8) |               **0.68×** |              **0.70×** |            **0.99×** |
| `q9`                |    175 |        997.1 (980.5–1,034.3) |     1,520.3 (1,480.7–1,527.5) |               934.1 (925.2–944.8) |           931.4 (917.0–935.4) |        **830.1** (827.7–883.7) |           769.9 (758.5–780.5) |               **0.83×** |              **0.55×** |                1.08× |
| `q10`               |     20 |          640.2 (631.4–653.9) |           514.2 (510.1–529.4) |               615.0 (603.0–623.2) |           614.4 (611.1–623.5) |        **493.4** (474.9–525.6) |           447.4 (440.2–452.4) |               **0.77×** |              **0.96×** |                1.10× |
| `q11`               |  4,606 |          109.4 (107.0–115.8) |           120.2 (118.9–124.4) |                  73.3 (69.9–75.7) |              75.0 (70.7–76.7) |           **69.2** (67.5–70.5) |             97.4 (87.8–101.3) |               **0.63×** |              **0.58×** |            **0.71×** |
| `q12`               |      2 |          216.5 (213.1–220.6) |           291.2 (284.6–315.5) |           **192.1** (190.0–201.7) |           195.4 (193.2–199.2) |            198.6 (192.8–207.1) |           215.0 (214.2–223.5) |               **0.92×** |              **0.68×** |            **0.92×** |
| `q13`               |     42 |          478.3 (464.5–508.4) |           550.8 (538.9–622.4) |           **348.7** (342.1–373.0) |           349.7 (339.0–398.8) |            356.3 (346.0–378.3) |           521.4 (510.4–548.6) |               **0.75×** |              **0.65×** |            **0.68×** |
| `q14`               |      1 |          409.0 (397.6–422.5) |           302.1 (291.2–311.9) |               444.3 (426.5–459.6) |           399.4 (388.8–414.2) |        **273.5** (273.2–276.6) |           344.3 (337.4–373.8) |               **0.67×** |              **0.91×** |            **0.79×** |
| `q15`               |      1 |          705.7 (702.0–717.4) |           904.3 (895.6–913.1) |               353.1 (344.0–356.5) |           353.6 (344.3–360.9) |        **346.6** (341.4–377.3) |           262.4 (259.6–272.7) |               **0.49×** |              **0.38×** |                1.32× |
| `q16`               | 27,724 |          128.8 (126.6–132.8) |           140.4 (138.5–143.4) |               130.0 (126.5–130.7) |       **120.9** (119.7–123.1) |            122.3 (121.7–124.6) |           135.1 (133.6–136.4) |               **0.95×** |              **0.87×** |            **0.91×** |
| `q17`               |      1 |    1,253.7 (1,151.7–1,320.5) |           464.1 (462.3–475.4) |         1,064.6 (1,031.0–1,108.7) |     1,064.1 (1,007.8–1,145.2) |        **395.3** (388.0–405.1) |           414.7 (402.3–416.3) |               **0.32×** |              **0.85×** |            **0.95×** |
| `q18`               |    100 |    1,412.9 (1,350.9–1,488.9) |           798.4 (780.5–924.4) |         1,542.3 (1,520.5–1,641.0) |     1,556.9 (1,535.8–1,668.5) |        **572.4** (561.3–613.8) |           462.4 (448.7–469.0) |               **0.41×** |              **0.72×** |                1.24× |
| `q19`               |      1 |          550.9 (543.5–569.7) |           424.7 (413.9–443.5) |               515.6 (488.7–523.3) |           493.7 (488.5–548.3) |        **362.8** (348.7–390.8) |           335.4 (326.4–345.4) |               **0.66×** |              **0.85×** |                1.08× |
| `q20`               |    901 |          493.5 (464.1–510.5) |           332.5 (317.9–342.4) |               586.5 (547.9–609.1) |           585.9 (569.3–594.2) |        **296.1** (290.4–313.5) |           304.9 (304.5–331.3) |               **0.60×** |              **0.89×** |            **0.97×** |
| `q21`               |    100 |    1,382.4 (1,325.0–1,527.2) |     1,505.1 (1,455.9–1,539.7) |         1,313.1 (1,306.5–1,396.4) |     1,334.9 (1,289.2–1,379.2) |        **725.2** (711.1–751.7) |           720.3 (717.9–723.1) |               **0.52×** |              **0.48×** |                1.01× |
| `q22`               |      7 |          117.8 (117.1–118.0) |           137.5 (133.7–144.7) |               115.5 (113.1–119.7) |       **115.0** (110.5–118.6) |            116.0 (113.3–119.6) |           143.9 (139.1–146.1) |               **0.98×** |              **0.84×** |            **0.81×** |
| **GeoMean (22/22)** |      — |                 **461.8 ms** |                  **425.3 ms** |                      **417.7 ms** |                  **415.9 ms** |                   **306.6 ms** |                  **305.3 ms** |               **0.66×** |              **0.72×** |            **1.00×** |
| **Sum (22/22)**     |      — |              **13,122.1 ms** |               **11,724.8 ms** |                   **12,121.8 ms** |               **12,110.4 ms** |                 **7,945.3 ms** |                **7,722.1 ms** |               **0.61×** |              **0.68×** |            **1.03×** |

_(Per-query oracle `Best Morsel` achieves **`305.1 ms`** geomean /
**`7,919.8 ms`** sum — `0.66×` vs. `stock_default`, `0.72×` vs.
`stock_pushdown`, **`0.999×` (`1.00×`, `−0.18 ms`) vs. `duckdb_default`**,
just `1.5 ms` / `0.50%` ahead of single-config `morsel_pushdown`.)_

## 2. Direct Before vs. After Comparison (Wave-5 `#220` vs. Wave-6 `#229`)

### 2.1 Stage CSE Deep-Dive: `q15` and `q11` (`#228`)

Comparing Wave-5 (`00b594f0e`, pre-Stage CSE) against Wave-6 (`7be141d94`,
post-`#228` Materialized CTE & Stage CSE) across all three Morsel arms on the
exact same SF5 Parquet files (`bytes_scanned` in decimal MB, `10⁶` bytes; `0`
spills across all trials):

| Query     | Arm                   |    W5 → W6 wall ms (`min–max` W6) |   Speedup |   Delta ms | RGs Claimed (W5→W6) | `bytes_scanned` MB (W5→W6) |     Exec CPU ms (W5→W6) |       Decode ms (W5→W6) |  Process ms (W5→W6) | Ready Wait ms (W5→W6) | Agg / Join Build Fins (W5→W6) |
| --------- | --------------------- | --------------------------------: | --------: | ---------: | ------------------: | -------------------------: | ----------------------: | ----------------------: | ------------------: | --------------------: | ----------------------------: |
| **`q15`** | `morsel_no_pushdown`  |     `659.7 → 353.1` (344.0–356.5) | **1.87×** |     −306.6 |       **481 → 241** |          **605.1 → 303.5** |     `4,881.5 → 2,465.6` |     `4,228.7 → 2,151.8` |     `408.1 → 213.6` |         `43.8 → 31.2` |                 `3→2` / `1→1` |
| **`q15`** | `morsel_pruning`      |     `649.7 → 353.6` (344.3–360.9) | **1.84×** |     −296.0 |       **481 → 241** |          **605.1 → 303.5** |     `4,807.8 → 2,453.7` |     `4,137.4 → 2,130.7` |     `416.9 → 212.9` |         `38.9 → 19.1` |                 `3→2` / `1→1` |
| **`q15`** | **`morsel_pushdown`** | **`679.8 → 346.6`** (341.4–377.3) | **1.96×** | **−333.2** |       **481 → 241** |          **605.1 → 303.5** | **`4,976.6 → 2,434.8`** | **`4,307.9 → 2,111.1`** | **`419.8 → 206.6`** |     **`40.3 → 18.1`** |             **`3→2` / `1→1`** |
| **`q11`** | `morsel_no_pushdown`  |        `111.2 → 73.3` (69.9–75.7) | **1.52×** |      −37.9 |         **68 → 34** |            **70.2 → 38.4** |         `684.0 → 372.1` |         `478.6 → 262.7` |      `147.2 → 75.9` |         `43.4 → 23.3` |                 `2→2` / `4→2` |
| **`q11`** | `morsel_pruning`      |        `112.9 → 75.0` (70.7–76.7) | **1.50×** |      −37.9 |         **68 → 34** |            **70.2 → 38.4** |         `671.1 → 380.0` |         `471.7 → 263.5` |      `143.3 → 74.6` |         `36.2 → 26.0` |                 `2→2` / `4→2` |
| **`q11`** | **`morsel_pushdown`** |    **`103.2 → 69.2`** (67.5–70.5) | **1.49×** |  **−34.0** |         **68 → 34** |            **70.2 → 38.4** |     **`610.7 → 333.5`** |     **`479.1 → 260.6`** |   **`68.1 → 36.0`** |     **`34.4 → 20.9`** |             **`2→2` / `4→2`** |

What changed structurally in the `MorselExec` DAG:

- **`q15` (Shared Aggregate Stage CSE):**
  - **Before (Wave-5):** Six pipelines (`stage_0`, `stage_2`, `scalar_sq_0`,
    `build`, `probe`, `sort`) scanned `lineitem` twice (`2 × 240` RGs + `1`
    `supplier` RG = `481` RGs, `605,140,002` bytes) and ran `GROUP BY l_suppkey`
    twice (`3` aggregate finalizations).
  - **After (Wave-6):** Five pipelines (`cse_0`, `scalar_sq_0`, `build`,
    `probe`, `sort`). `Stage cse_0 (shared, consumers=2)` executes the filtered
    `lineitem` scan (`l_shipdate >= 1996-01-01 AND l_shipdate < 1996-04-01`) and
    `GROUP BY l_suppkey` once (`240` `lineitem` RGs + `1` `supplier` RG = `241`
    RGs, `303,522,165` bytes — `−301.6 MB` / `−49.8%` / `1.99×` fewer bytes, `2`
    aggregate finalizations), materializing the 50,000-row `revenue0` result
    in memory (`0` spills) and streaming it via `StageSource[cse_0]` into both
    `scalar_sq_0` (`0.15 ms` process work across 8 workers) and the root
    `supplier ⋈ revenue0` probe (`0.45 ms` process work). `dyn_filters` drops
    `2 → 0` because the redundant second `lineitem` scan (`stage_2`) that
    previously received `supplier` dynamic filters no longer exists.
  - **Head-to-head transformation:** `q15` improves from `0.96×` to
    **`0.49×` vs. `stock_default`** (`2.04×` faster), from `0.74×` to
    **`0.38×` vs. `stock_pushdown`** (`2.61×` faster), and cuts the DuckDB
    2.0.1 gap by **`−330.3 ms`** (`2.56× → 1.32×`, `+414.5 → +84.2 ms`).
- **`q11` (Projection-Subsumed Join Stage CSE):**
  - **Before (Wave-5):** Seven pipelines (`build_0`, `build_1`, `probe`,
    `scalar_sq_0_build_0`, `scalar_sq_0_build_1`, `scalar_sq_0_probe`, `sort`)
    built `supplier` and `nation[GERMANY]` twice and scanned `partsupp` twice
    (`2 × 34 = 68` RGs, `70,213,866` bytes, `4` join build finalizations, `8`
    dynamic filters pushed).
  - **After (Wave-6):** Six pipelines (`cse_0_build_0`, `cse_0_build_1`,
    `cse_0_probe`, `scalar_sq_0`, `main`, `sort`).
    `Stage cse_0 (shared, consumers=2)` builds `supplier` and `nation[GERMANY]`
    once (`2` join build finalizations) and probes `partsupp` once with all 4
    internal dynamic join filters preserved (`32` `partsupp` + `1` `supplier` +
    `1` `nation` = `34` RGs, `38,380,103` bytes — `−31.8 MB` / `−45.3%` /
    `1.83×` fewer bytes, `0` spills), then feeds `StageSource[cse_0]` directly
    into `scalar_sq_0` (via zero-copy projection `[ps_availqty, ps_supplycost]`,
    `1.7 ms` process work) and `main` (`GROUP BY ps_partkey`, `9.0 ms` process
    work).
  - **Head-to-head transformation:** `q11` improves from `0.91×` to
    **`0.63×` vs. `stock_default`** (`1.58×` faster), from `0.85×` to
    **`0.58×` vs. `stock_pushdown`** (`1.74×` faster), and **flips from `1.14×`
    behind DuckDB 2.0.1 to `0.71×` ahead (`69.2` vs. `97.4 ms`, `1.41×` faster
    than DuckDB 2.0.1)** — turning `q11` into Morsel's 12th DuckDB win.

### 2.2 All 22 Queries (`morsel_pushdown`, Wave-5 `#220` vs. Wave-6 `#229`)

Comparing Wave-5 (`00b594f0e`) directly against Wave-6 (`7be141d94`) on
identical SF5 Parquet tables and `rob-tandy-dduck2`. All 20 non-CSE queries
preserve exact byte-for-byte `bytes_scanned` and identical RGs claimed, with
per-query timings tracking the `+0.8–1.2%` host drift observed on the unchanged
reference arms (including `q2`, `q17`, and `q20` where `#206` single-consumer
cross-`Aggregate` pushdown remains untouched):

| Query                  | W5 `morsel_pushdown` | W6 `morsel_pushdown` | `W5 → W6` Speedup |      Delta ms | RGs Claimed (W5→W6) | `bytes_scanned` MB (W5→W6) | W6 `morsel_pd` / Stock Def | W6 `morsel_pd` / Stock PD | W6 `morsel_pd` / DuckDB |
| ---------------------- | -------------------: | -------------------: | ----------------: | ------------: | ------------------: | -------------------------: | -------------------------: | ------------------------: | ----------------------: |
| `q1`                   |                591.2 |                593.8 |             1.00× |          +2.6 |         `240 → 240` |            `259.7 → 259.7` |                  **0.77×** |                 **0.78×** |                   1.27× |
| `q2`                   |                144.2 |                148.0 |             0.97× |          +3.8 |           `78 → 78` |              `69.1 → 69.1` |                  **0.82×** |                 **0.88×** |                   1.24× |
| `q3`                   |                325.3 |                320.4 |             1.02× |          −4.9 |         `310 → 310` |            `334.4 → 334.4` |                  **0.63×** |                 **0.84×** |               **0.93×** |
| `q4`                   |                163.7 |                169.2 |             0.97× |          +5.5 |         `304 → 304` |            `175.1 → 175.1` |                  **0.85×** |                 **0.60×** |               **0.90×** |
| `q5`                   |                404.7 |                405.9 |             1.00× |          +1.2 |         `313 → 313` |            `374.0 → 374.0` |                  **0.59×** |                 **0.82×** |                   1.09× |
| `q6`                   |                331.1 |                340.1 |             0.97× |          +9.0 |         `240 → 240` |            `238.7 → 238.7` |                  **0.95×** |                 **0.67×** |                   1.69× |
| `q7`                   |                366.9 |                366.1 |             1.00× |          −0.8 |         `313 → 313` |            `408.9 → 408.9` |                  **0.43×** |                 **0.74×** |               **0.90×** |
| `q8`                   |                447.5 |                444.2 |             1.01× |          −3.3 |         `322 → 322` |            `531.6 → 531.6` |                  **0.68×** |                 **0.70×** |               **0.99×** |
| `q9`                   |                830.8 |                830.1 |             1.00× |          −0.7 |         `346 → 346` |            `554.7 → 554.7` |                  **0.83×** |                 **0.55×** |                   1.08× |
| `q10`                  |                479.3 |                493.4 |             0.97× |         +14.1 |         `311 → 311` |            `335.2 → 335.2` |                  **0.77×** |                 **0.96×** |                   1.10× |
| **`q11`** (`#228` CSE) |                103.2 |             **69.2** |         **1.49×** |         −34.0 |       **`68 → 34`** |          **`70.2 → 38.4`** |                  **0.63×** |                 **0.58×** |               **0.71×** |
| `q12`                  |                195.0 |                198.6 |             0.98× |          +3.6 |         `304 → 304` |            `221.3 → 221.3` |                  **0.92×** |                 **0.68×** |               **0.92×** |
| `q13`                  |                344.6 |                356.3 |             0.97× |         +11.8 |           `70 → 70` |            `163.2 → 163.2` |                  **0.75×** |                 **0.65×** |               **0.68×** |
| `q14`                  |                264.1 |                273.5 |             0.97× |          +9.4 |         `248 → 248` |            `373.5 → 373.5` |                  **0.67×** |                 **0.91×** |               **0.79×** |
| **`q15`** (`#228` CSE) |                679.8 |            **346.6** |         **1.96×** |        −333.2 |     **`481 → 241`** |        **`605.1 → 303.5`** |                  **0.49×** |                 **0.38×** |                   1.32× |
| `q16`                  |                123.4 |                122.3 |             1.01× |          −1.0 |           `41 → 41` |              `22.6 → 22.6` |                  **0.95×** |                 **0.87×** |               **0.91×** |
| `q17`                  |                382.9 |                395.3 |             0.97× |         +12.4 |         `488 → 488` |            `513.3 → 513.3` |                  **0.32×** |                 **0.85×** |               **0.95×** |
| `q18`                  |                571.3 |                572.4 |             1.00× |          +1.1 |         `547 → 547` |            `249.5 → 249.5` |                  **0.41×** |                 **0.72×** |                   1.24× |
| `q19`                  |                355.8 |                362.8 |             0.98× |          +7.1 |         `248 → 248` |            `368.3 → 368.3` |                  **0.66×** |                 **0.85×** |                   1.08× |
| `q20`                  |                283.9 |                296.1 |             0.96× |         +12.2 |         `282 → 282` |            `347.0 → 347.0` |                  **0.60×** |                 **0.89×** |               **0.97×** |
| `q21`                  |                729.0 |                725.2 |             1.01× |          −3.8 |         `786 → 786` |            `606.5 → 606.5` |                  **0.52×** |                 **0.48×** |                   1.01× |
| `q22`                  |                114.7 |                116.0 |             0.99× |          +1.3 |           `76 → 76` |              `59.1 → 59.1` |                  **0.98×** |                 **0.84×** |               **0.81×** |
| **GeoMean (22/22)**    |         **318.0 ms** |         **306.6 ms** |         **1.04×** |  **−11.3 ms** |                   — |                          — |                  **0.66×** |                 **0.72×** |               **1.00×** |
| **Sum (22/22)**        |       **8,232.2 ms** |       **7,945.3 ms** |         **1.04×** | **−286.8 ms** | **`6,416 → 6,142`** |    **`6,881.0 → 6,547.5`** |                  **0.61×** |                 **0.68×** |               **1.03×** |

## 3. Native `MorselExec` Execution & `#138` Wait/Work Summary (Single-Config `morsel_pushdown`)

Every row below reports **single-config `morsel_pushdown`** (`MORSEL_METRICS=1`,
`morsel_mode=required`, 8 workers). `Decode`, `Process`, and `Ready wait` are
summed across 8 workers; `Output wait` was **`0.0 ms`** (max `0.000081 ms`) and
`spill_count` was **`0`** on all 330 measured Morsel trials. Compared to Wave-5
(`#220`)'s `morsel_pushdown` totals across 22/22:

- Total `RGs claimed` fell **`−4.3%`** (`6,416 → 6,142`, `−274` RGs, all from
  `q15` `−240` and `q11` `−34`).
- Total `bytes_scanned` fell **`−4.8%`** (`6,881.0 → 6,547.5 MB`, `−333.5 MB`,
  all from `q15` `−301.6 MB` and `q11` `−31.8 MB`).
- Total `Exec` wall time fell **`1.04×`** (`7,918.2 → 7,616.7 ms`, `−301.5 ms`).
- Total `Exec CPU` fell **`−4.3%`** (`56,755.0 → 54,336.3 ms`, `−2.42 s`).
- Total `Decode` work fell **`−4.6%`** (`43,249.0 → 41,266.1 ms`, `−1.98 s`).
- Total `Process` work fell **`−3.7%`** (`7,731.7 → 7,441.9 ms`, `−289.8 ms`).
- Total `Join fin` wall time remained flat at **`170.3 ms`** (`172.1 → 170.3 ms`
  — down **`42.6×`** from `#192`'s `7,258.4 ms`).

| Query             | `mincore` pages (100%) | RGs claimed |  Scanned MB | Dyn filt | Adapt `RF/Bulk` | Stages / `jb` / `agg` / `gc` / `s` |     Exec ms |  Exec CPU ms |    Decode ms |  Process ms | Ready wait ms | Join fin ms | Sort/TopN fin ms | Agg fin / other ms |
| ----------------- | ---------------------: | ----------: | ----------: | -------: | --------------: | ---------------------------------- | ----------: | -----------: | -----------: | ----------: | ------------: | ----------: | ---------------: | -----------------: |
| `q1`              |                229,147 |         240 |       259.7 |        0 |        `209/31` | `0 / 0 / 1 / 0 / Sort`             |       580.5 |      4,461.0 |      3,320.8 |       983.4 |          27.5 |         0.0 |              0.1 |               42.5 |
| `q2`              |                 44,595 |          78 |        69.1 |       19 |         `66/12` | `1 / 8 / 1 / 0 / TopN`             |       136.1 |        711.4 |        522.7 |       109.3 |          44.3 |         1.6 |              0.0 |               55.5 |
| `q3`              |                297,360 |         310 |       334.4 |        6 |        `275/35` | `0 / 2 / 1 / 0 / TopN`             |       305.3 |      2,171.5 |      1,786.0 |       157.5 |          33.1 |         6.2 |              0.2 |               56.0 |
| `q4`              |                286,442 |         304 |       175.1 |        3 |        `36/268` | `0 / 1 / 1 / 0 / Sort`             |       155.1 |      1,077.1 |        668.4 |       306.7 |          29.6 |         2.5 |              0.0 |               30.7 |
| `q5`              |                298,107 |         313 |       374.0 |       18 |        `251/62` | `0 / 5 / 1 / 0 / Sort`             |       388.6 |      2,724.3 |      2,252.7 |       200.5 |          63.1 |        11.2 |              0.0 |               70.7 |
| `q6`              |                229,147 |         240 |       238.7 |        0 |         `4/236` | `0 / 0 / 1 / 0 / —`                |       327.7 |      2,537.3 |      2,279.4 |       170.7 |          16.7 |         0.0 |              0.0 |               21.4 |
| `q7`              |                298,106 |         313 |       408.9 |       15 |         `310/3` | `0 / 5 / 1 / 0 / Sort`             |       347.1 |      2,545.4 |      2,200.9 |        79.4 |          54.0 |         4.7 |              0.0 |               57.4 |
| `q8`              |                303,951 |         322 |       531.6 |       18 |        `281/40` | `0 / 7 / 1 / 0 / Sort`             |       423.4 |      3,098.0 |      2,715.5 |       112.2 |          46.1 |         5.3 |              0.0 |               64.6 |
| `q9`              |                331,036 |         346 |       554.7 |       17 |         `273/8` | `0 / 5 / 1 / 0 / Sort`             |       812.4 |      6,025.2 |      4,354.4 |     1,125.7 |          64.8 |        44.3 |              0.0 |               83.0 |
| `q10`             |                297,361 |         311 |       335.2 |        9 |        `249/61` | `0 / 3 / 1 / 0 / TopN`             |       476.4 |      3,172.8 |      2,182.1 |       640.9 |          86.9 |        20.9 |              0.2 |              102.4 |
| `q11`             |                 38,750 |          34 |        38.4 |        4 |          `2/32` | `1 / 2 / 2 / 0 / Sort`             |        54.6 |        333.5 |        260.6 |        36.0 |          20.9 |         0.1 |              0.5 |               17.0 |
| `q12`             |                286,442 |         304 |       221.3 |        3 |        `67/237` | `0 / 1 / 1 / 0 / Sort`             |       183.2 |      1,293.3 |        937.3 |       228.6 |          32.9 |         1.3 |              0.0 |               36.1 |
| `q13`             |                 68,213 |          70 |       163.2 |        2 |          `58/6` | `1 / 1 / 1 / 1 / Sort`             |       348.7 |      2,493.8 |      1,786.5 |       514.5 |          37.3 |        13.5 |              0.0 |               47.6 |
| `q14`             |                234,991 |         248 |       373.5 |        3 |         `245/3` | `0 / 1 / 1 / 0 / —`                |       258.8 |      1,887.5 |      1,592.7 |       103.9 |          27.3 |         3.3 |              0.0 |               43.4 |
| `q15`             |                229,892 |         241 |       303.5 |        0 |         `4/236` | `1 / 1 / 2 / 0 / Sort`             |       331.0 |      2,434.8 |      2,111.1 |       206.6 |          18.1 |         2.1 |              0.0 |               39.1 |
| `q16`             |                 44,593 |          41 |        22.6 |        3 |         `29/12` | `1 / 2 / 2 / 0 / Sort`             |       113.5 |        649.1 |        211.0 |       264.0 |          32.7 |         1.7 |              5.0 |               47.4 |
| `q17`             |                234,991 |         488 |       513.3 |        6 |         `488/0` | `1 / 2 / 2 / 0 / —`                |       379.6 |      2,816.4 |      2,575.1 |        12.7 |          65.7 |         0.5 |              0.0 |               55.6 |
| `q18`             |                297,360 |         547 |       249.5 |       11 |         `301/0` | `1 / 3 / 2 / 0 / TopN`             |       557.4 |      3,980.5 |      1,855.7 |       930.7 |          56.8 |         9.3 |              0.0 |              199.8 |
| `q19`             |                234,991 |         248 |       368.3 |        3 |         `248/0` | `0 / 1 / 1 / 0 / —`                |       345.8 |      2,508.9 |      2,262.6 |        15.7 |          57.2 |         1.6 |              0.0 |               59.4 |
| `q20`             |                273,741 |         282 |       347.0 |       15 |         `282/0` | `1 / 4 / 1 / 0 / Sort`             |       277.5 |      1,909.0 |      1,705.8 |         5.3 |          80.6 |         0.7 |              0.0 |               62.8 |
| `q21`             |                287,188 |         786 |       606.5 |       13 |       `542/244` | `0 / 5 / 1 / 0 / TopN`             |       707.6 |      4,892.4 |      3,279.8 |     1,082.2 |          61.0 |        38.0 |              0.0 |              124.3 |
| `q22`             |                 68,213 |          76 |        59.1 |        3 |         `12/64` | `0 / 1 / 2 / 0 / Sort`             |       106.4 |        613.0 |        405.0 |       155.3 |         125.7 |         1.3 |              0.0 |               35.0 |
| **Total (22/22)** |                      — |   **6,142** | **6,547.5** |        — |               — | —                                  | **7,616.7** | **54,336.3** | **41,266.1** | **7,441.9** |   **1,082.2** |   **170.3** |          **6.3** |        **1,351.6** |

### Remaining Headroom vs. DuckDB 2.0.1 (`1.004×` GeoMean / `1.029×` Sum)

With single-config `morsel_pushdown` now beating Stock DataFusion `22 / 22`
(both `stock_default` and `stock_pushdown`), beating DuckDB 2.0.1 on `12 / 22`
queries, and closing within **`+1.36 ms` (`+0.44%`)** of DuckDB 2.0.1 on 22/22
geometric mean (`306.6` vs. `305.3 ms`), the entire remaining **`+223.2 ms` net
sum gap** (`7,945.3` vs. `7,722.1 ms`) consists of `+457.7 ms` across four top
lagging queries (`q6`, `q1`, `q18`, `q15`) plus `+200.0 ms` across six smaller
lagging queries (`q9`, `q10`, `q5`, `q2`, `q19`, `q21`), offset by `−434.5 ms`
of net wins across the 12 queries where Morsel is faster than DuckDB:

1. **Parquet `Decimal128` decode throughput on `q6` (`340.1` vs. `201.4 ms`,
   `+138.6 ms`), `q1` (`593.8` vs. `468.9 ms`, `+124.9 ms`), and single-scan
   `q15` (`346.6` vs. `262.4 ms`, `+84.2 ms`):** Together these three
   `lineitem` scan-bound queries account for `+347.7 ms` (`76%` of the top-4
   gap). All three are overwhelmingly dominated by Arrow-rs Parquet
   Zstd/`FixedLenByteArray` `Decimal128` decoding (`89.8%` of exec CPU on `q6`,
   `74.4%` on `q1`, and `86.7%` on single-scan `q15`).
2. **High-cardinality `l_orderkey` aggregation on `q18` (`572.4` vs. `462.4 ms`,
   `+110.0 ms`):** Splits across Parquet decode (`1,855.7 ms`), 7.5M-group
   `stage_0` aggregation/join processing (`930.7 ms`), and parallel radix
   aggregate finalization (`199.8 ms` wall).
3. **Six smaller residual gaps (`+200.0 ms` combined):** Five join queries sit
   within `1–10%` of DuckDB 2.0.1 (`q21` `+4.9 ms` / `1.01×`, `q9` `+60.2 ms` /
   `1.08×`, `q19` `+27.4 ms` / `1.08×`, `q5` `+33.4 ms` / `1.09×`, `q10`
   `+46.0 ms` / `1.10×`), while 8-build `q2` (`+28.2 ms` / `1.24×`) accounts for
   the remainder.

## Summary

Wave-6 (`#228` Materialized CTE & Stage CSE) eliminates `q15`'s double
`lineitem` scan (`679.8 → 346.6 ms`, **`1.96×`**, `481 → 241` RGs,
`605.1 → 303.5 MB`) and `q11`'s duplicate `partsupp ⋈ supplier ⋈ nation` scan
(`103.2 → 69.2 ms`, **`1.49×`**, `68 → 34` RGs, `70.2 → 38.4 MB`), bringing
**single-config `morsel_pushdown` (`morsel_mode=required`) to `306.6 ms`
22/22 geometric mean vs. DuckDB 2.0.1's `305.3 ms` (`1.004×`, within `0.44%` /
`+1.36 ms`; `7,945.3` vs. `7,722.1 ms` sum, `1.03×` / `+223.2 ms`), while per-query
`Best Morsel` reaches `305.1 ms` (`0.999×` vs. DuckDB 2.0.1), beating
`stock_default` `22 / 22` (`0.66×` GM / `0.61×` sum), beating `stock_pushdown`
`22 / 22` (`0.72×` GM / `0.68×` sum), beating DuckDB 2.0.1 on `12 / 22` queries,
and preserving zero regressions, zero spills, 100% DuckDB parity, 100% native
admission, zero output backpressure, and 100% warm-cache `mincore`
verification**.
