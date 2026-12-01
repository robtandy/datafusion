<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Wave 7D Verification: Concurrent `Source::Union` Fan-In & Multi-Stage Backpressure Fix

Verification of general-purpose `Source::Union` parallel fan-in scheduling,
bounded multi-consumer backpressure elimination, and multi-stage channel polish
in `datafusion/core/src/morsel/` (`morsel.rs`, `parquet/ready.rs`, `dag.rs`,
`planner.rs`, `metrics.rs`, issue #259):

1. **Direct dynamic morsel-stealing `SharedUnionWorkPool` (DuckDB `PhysicalUnion` parallel fan-in):**
   - Replaces the previous `(N + 1) * W` task oversubscription + narrow 16-slot
     `mpsc::channel` + `Arc<tokio::sync::Mutex<mpsc::Receiver>>` convoy for open
     union branches (`Sink::Result` without Phase-3 build emission or spilled
     join partitions, including `NativeParquet`, `MemTable`, `MetadataValues`,
     `StageSource`, and branches with `Filter`/`Projection`/`HashJoinProbe`).
   - Adds non-blocking `ReadyReaders::try_claim()` + `OnceLock<Arc<Notify>>`
     wake-on-publish/close in `parquet/ready.rs` so the parent pipeline's `W`
     workers dynamically round-robin steal morsels across _all_ open union
     branches without head-of-line blocking on slow branches, apply each
     branch's operators/probes + zero-copy schema adaptation (`adapt_union_view`),
     and feed batches directly into the parent's downstream operators and shared
     sink (`Aggregate`, `HashJoin` build/probe, `TopN`, `Window`, `Sort`,
     `Count`, `GroupCount`, `LimitedDistinct`, `LimitedAggregate`, `Result`,
     `Limit`) with zero intermediate channel and zero `ResultBuffer` copy.
   - Caps per-branch Parquet read-ahead across `N` direct Parquet branches so
     total prefetched row groups stay bounded for wide N-way unions.
2. **Lock-free-on-await `UnionBatchQueue`, scaled channel capacity, and direct pass-through for blocking/channel branches:**
   - Replaces `Arc<tokio::sync::Mutex<mpsc::Receiver<RecordBatch>>>` with a
     bounded multi-consumer `UnionBatchQueue` (`parking_lot::Mutex<VecDeque>` +
     `tokio::sync::Semaphore` + shared `Arc<Notify>` wake) whose capacity scales
     with `workers * branches` (bounded to `128`), immediately drops queued
     batches and wakes all workers/producers on error, early-stop, or drop, and
     aborts its forwarder task on `Drop`.
   - When a `Source::Union` with blocking/channel branches terminates a stage or
     feeds the root `ResultSink` with empty operators and matching schemas,
     branches write directly to `output.tx` with scaled output channel capacity
     (`source_result_capacity`, capped at `64`).
3. **Concurrent stage-free `prepare_union_branches` & `ensure_stage` batching:**
   - Runs independent stage-free union branch preparations (`HashJoin` builds)
     concurrently (bounded to `4` in-flight branches, guarded by finite-pool
     small-build checks) with immediate abort and exact `DagRuntime` refcount
     release on error or cancellation.
   - Scales multi-worker `Source::Union` / `Sink::Result` stage channel capacity
     in `dag::ensure_stage`, drains bursts via `recv_many(..., 16)`, and skips
     redundant `preview_batch_delta` buffer walks when proactive spilling is
     disabled.

All changes are strictly opt-in behind `morsel_mode` (`prefer`/`required`) with
zero benchmark-specific rules, table names, or query patterns.

## Full 99/99 TPC-DS SF=1 Admission & Strict Parity

Host: `rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, 8 pinned cores
(`taskset -c 0-7`), deterministic SF=1 Parquet (`--row-group-size 131072`).

```bash
taskset -c 0-7 harness.py audit ~/.cache/morsel-tpcds/tpcds_sf1 \
  --runner /tmp/morsel_259/after_runner --threads 8 --timeout 120 --format json
```

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted,
  **0 / 99** rejected.
- **Strict Stock DataFusion parity:** **99 / 99** queries verified identical
  (`parity_verified == true` across every statement, lossless Arrow IPC).

## Paired Before / After Benchmarks

All paired runs execute counterbalanced interleaved `base` (`c2e9082cc`, Wave 7C
head) vs. `after` (Wave 7D) with `taskset -c 0-7`, 8 workers,
`morsel_mode=required`, `profile=pushdown`, warm OS page cache (medians in ms).

### 1. Synthetic Multi-Branch `UNION ALL` Workloads & Controls (SF=1 Parquet, 1 warmup + 5 repeats)

| Query                                                         | Category          | Base Tot (Exec) ms | After Tot (Exec) ms | Total Speedup | Exec Speedup |   `output_wait` ms |
| ------------------------------------------------------------- | ----------------- | -----------------: | ------------------: | ------------: | -----------: | -----------------: |
| `syn_union3_fact_agg` (3-way fact `UNION -> Agg`)             | well-predicted    |        96.5 (80.6) |         62.2 (46.1) |     **1.55x** |    **1.75x** |   **779.0 -> 0.0** |
| `syn_union3_fact_join_agg` (3-way `UNION -> Join -> Agg`)     | well-predicted    |       109.7 (92.3) |         78.4 (60.2) |     **1.40x** |    **1.53x** |   **710.2 -> 0.0** |
| `syn_union6_skewed_topn` (6-way skewed `UNION -> TopN`)       | well-predicted    |      144.1 (123.0) |         82.7 (61.1) |     **1.74x** |    **2.01x** | **1,626.7 -> 0.0** |
| `syn_union3_join_build` (3-way `UNION -> HashJoin build`)     | well-predicted    |        25.4 (16.0) |          16.7 (7.4) |     **1.52x** |    **2.15x** |    **50.9 -> 0.0** |
| `syn_union3_blocking_outer_agg` (3-way blocking `Agg -> Agg`) | blocking branches |        59.9 (42.9) |         60.7 (43.7) |         0.99x |        0.98x |         0.0 -> 0.0 |
| `poor_union_1row_branches` (4-way tiny 1-row `UNION`)         | poorly predicted  |          7.1 (0.8) |           6.9 (0.6) |     **1.04x** |    **1.32x** |         0.0 -> 0.0 |
| `ctrl_single_scan_agg` (non-union `store_sales` `Agg`)        | untouched control |        38.0 (29.6) |         36.9 (28.3) |         1.03x |        1.05x |         0.0 -> 0.0 |

### 2. Full 99/99 TPC-DS SF=1 Delta Check (Wave 7C -> Wave 7D, 1 warmup + 3 interleaved repeats)

| Subset                    | Queries | Base Total Sum (GM) |    After Total Sum (GM) | Base Exec Sum (GM) |    After Exec Sum (GM) | Total Speedup (GM ratio) | Exec Speedup (GM ratio) | `output_wait` ms |        `ready_wait` ms |
| ------------------------- | ------: | ------------------: | ----------------------: | -----------------: | ---------------------: | -----------------------: | ----------------------: | ---------------: | ---------------------: |
| **Full TPC-DS suite**     |  **99** |  9,791.3 ms (71.95) |  **9,644.6 ms (70.97)** | 7,296.0 ms (36.67) | **7,158.8 ms (35.77)** |    **1.015x** (`0.986x`) |   **1.019x** (`0.976x`) | **380.8 -> 0.0** | **6,680.6 -> 6,348.0** |
| **Non-degenerate subset** |  **81** |  8,302.2 ms (82.17) |  **8,162.4 ms (80.84)** | 6,276.6 ms (54.51) | **6,147.2 ms (53.32)** |    **1.017x** (`0.984x`) |   **1.021x** (`0.978x`) | **380.8 -> 0.0** | **5,735.8 -> 5,443.2** |
| **All `UNION` queries**   |  **19** | 3,326.7 ms (134.99) | **3,197.2 ms (127.31)** | 2,510.1 ms (91.12) | **2,385.7 ms (83.89)** |    **1.041x** (`0.943x`) |   **1.052x** (`0.921x`) | **380.8 -> 0.0** | **2,802.5 -> 2,463.7** |
| **Non-`UNION` queries**   |  **80** |  6,464.6 ms (61.97) |  **6,447.4 ms (61.77)** | 4,785.9 ms (29.54) | **4,773.1 ms (29.21)** |        1.003x (`0.997x`) |       1.003x (`0.989x`) |       0.0 -> 0.0 |     3,878.0 -> 3,884.3 |

#### All 19 TPC-DS `UNION` Queries Detail

| Query | Base Tot (Exec) ms | After Tot (Exec) ms | Total Speedup | Exec Speedup | `output_wait` ms |    `ready_wait` ms |
| ----- | -----------------: | ------------------: | ------------: | -----------: | ---------------: | -----------------: |
| `q02` |        93.8 (70.6) |         80.5 (56.3) |     **1.17x** |    **1.25x** | **195.7 -> 0.0** |       96.9 -> 40.5 |
| `q04` |      256.0 (202.3) |       258.3 (206.0) |         0.99x |        0.98x |       0.0 -> 0.0 |     128.1 -> 132.8 |
| `q05` |      154.2 (110.2) |        130.2 (93.3) |     **1.18x** |    **1.18x** |       0.0 -> 0.0 |  **235.3 -> 65.9** |
| `q11` |      194.7 (162.6) |       196.5 (164.3) |         0.99x |        0.99x |       0.0 -> 0.0 |       71.1 -> 68.1 |
| `q14` |      481.1 (360.9) |       476.3 (352.2) |         1.01x |        1.02x | **185.1 -> 0.0** | **506.0 -> 381.1** |
| `q23` |      698.9 (598.1) |       695.2 (594.1) |         1.01x |        1.01x |       0.0 -> 0.0 |     263.7 -> 271.7 |
| `q33` |       105.4 (70.0) |         97.4 (63.0) |     **1.08x** |    **1.11x** |       0.0 -> 0.0 |      93.3 -> 214.6 |
| `q46` |         24.9 (5.7) |          25.4 (5.6) |         0.98x |        1.03x |       0.0 -> 0.0 |         8.5 -> 8.2 |
| `q49` |      151.2 (108.7) |       148.3 (106.0) |         1.02x |        1.03x |       0.0 -> 0.0 |     175.0 -> 180.0 |
| `q54` |        63.9 (33.9) |         64.4 (33.9) |         0.99x |        1.00x |       0.0 -> 0.0 |      141.6 -> 93.6 |
| `q56` |        99.9 (66.4) |         85.0 (52.0) |     **1.18x** |    **1.28x** |       0.0 -> 0.0 |     204.9 -> 173.9 |
| `q60` |       105.3 (73.2) |         95.6 (64.1) |     **1.10x** |    **1.14x** |       0.0 -> 0.0 |     162.1 -> 206.3 |
| `q66` |       115.9 (63.6) |        114.0 (60.7) |         1.02x |    **1.05x** |       0.0 -> 0.0 |     109.1 -> 100.9 |
| `q71` |        83.9 (58.1) |         76.2 (51.0) |     **1.10x** |    **1.14x** |       0.0 -> 0.0 |  **133.3 -> 67.6** |
| `q74` |       127.7 (99.1) |        128.7 (99.8) |         0.99x |        0.99x |       0.0 -> 0.0 |       60.8 -> 65.7 |
| `q75` |      162.8 (121.3) |       143.3 (103.0) |     **1.14x** |    **1.18x** |       0.0 -> 0.0 |      129.2 -> 96.0 |
| `q76` |        92.3 (69.7) |         79.2 (57.4) |     **1.17x** |    **1.22x** |       0.0 -> 0.0 |       65.8 -> 40.7 |
| `q77` |      153.0 (117.1) |       151.7 (115.7) |         1.01x |        1.01x |       0.0 -> 0.0 |     116.7 -> 115.8 |
| `q80` |      161.7 (118.5) |       151.2 (107.4) |     **1.07x** |    **1.10x** |       0.0 -> 0.0 |     101.2 -> 140.4 |

### 3. Cumulative Wave 7 (7A + 7B + 7C + 7D) Impact Summary vs. `#249` Scorecard Baseline

Comparing the pre-Wave 7 `#249` SF=1 scorecard (`sf1_99q_4way_scorecard.md`,
`rob-tandy-dduck2`) against post-Wave 7D (`rob-tandy-dduck1`, same SF=1 Parquet
dataset & 8 pinned cores; note cross-host measurement caveat, pending the full
large-scale multi-arm benchmark rerun):

| Metric (SF=1, 8 threads)                  | `#249` Baseline (Pre-Wave 7) | Post-Wave 7D (7A+7B+7C+7D) |           Cumulative Improvement |
| ----------------------------------------- | ---------------------------: | -------------------------: | -------------------------------: |
| **Full 99/99 Total Sum**                  |                  11,836.2 ms |             **9,644.6 ms** | **1.23x faster** (`-2,191.6 ms`) |
| **Full 99/99 Total GeoMean**              |                      77.4 ms |               **70.97 ms** |                 **1.09x faster** |
| **Full 99/99 Exec Sum**                   |                   9,429.6 ms |             **7,158.8 ms** | **1.32x faster** (`-2,270.8 ms`) |
| **Non-degenerate 81/99 Total Sum**        |                  10,297.5 ms |             **8,162.4 ms** | **1.26x faster** (`-2,135.1 ms`) |
| **Non-degenerate 81/99 Total GeoMean**    |                      90.0 ms |               **80.84 ms** |                 **1.11x faster** |
| **Non-degenerate 81/99 Exec Sum**         |                   8,323.0 ms |             **6,147.2 ms** | **1.35x faster** (`-2,175.8 ms`) |
| **Total Parquet `bytes_scanned`**         |                   3,109.9 MB |             **2,527.4 MB** |           **-582.5 MB (-18.7%)** |
| **Total `morsel_output_wait_ms` (99/99)** |                     305.9 ms |                 **0.0 ms** |    **-100.0% (0.0 ms on 99/99)** |
