<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Wave 7C Verification: General Partitioned Window Top-N & Hierarchical `ROLLUP`

Verification of two general-purpose analytical execution optimizations in
`datafusion/core/src/morsel/` (`window.rs`, `aggregate.rs`, `radix_agg.rs`,
`planner.rs`, issue #258):

1. **Partitioned Window Top-N (`Filter(rank_fn <= K | < K | = K | BETWEEN | IN)` over `Window`):**
   - Recognizes conjunctive upper bounds on monotonic ranking window functions
     (`ROW_NUMBER()`, `RANK()`, `DENSE_RANK()`) across `Filter` and
     column-preserving `Projection` operators immediately above `LogicalPlan::Window`
     when all sibling window expressions are prefix-safe (never reading rows
     beyond the kept prefix, and requiring `ROWS` frames for `ROW_NUMBER` while
     allowing `RANGE`/`GROUPS` frames for `RANK`/`DENSE_RANK` whose peer tie
     groups are preserved in full).
   - Short-circuits `K = 0` immediately with zero buffering; runs adaptive
     per-worker local Top-K pre-pruning during ingest (preserving exact peer
     ties across workers for `RANK` and `DENSE_RANK`, with automatic bypass on
     low-pruning high-cardinality inputs); performs bounded per-partition Top-K
     selection (`O(M log K)` max-heap for `ROW_NUMBER`, `BTreeMap` tie-group
     maintenance for `RANK` and `DENSE_RANK`) during parallel finalize without
     concatenating or full-sorting the partition; and bounds streaming sorted
     spill fallback (`StreamingTopNFilter`) for both partitioned and
     unpartitioned windows under tight `MemoryPool` budgets.
2. **Hierarchical `ROLLUP` aggregation (`GroupingSet::Rollup(g_1, ..., g_d)`):**
   - Whenever all aggregate functions in a `ROLLUP` are decomposable/mergeable
     via constant-size partial states (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`,
     `STDDEV*`, `VAR*`, or zero aggregates; excluding `COUNT(DISTINCT)`,
     `CUBE`, and general `GROUPING SETS` which cleanly keep the general path):
     - Aggregates raw input rows **once** into the finest grouping level
       `(g_1, ..., g_d)` (without carrying `__grouping_id` in the ingest key).
     - During finalization, hierarchically rolls up each coarser level
       `(g_1, ..., g_k)` directly from level `(g_1, ..., g_{k+1})` states down
       to `()` (level `0` merged into a single row with zero hashing).
     - Preserves exact `__grouping_id` bitmasks, empty-input `()` 1-row
       semantics, actual `NULL` key vs. subtotal `NULL` separation, `MemoryPool`
       reservations, and multi-level out-of-core spilling through
       `RadixPartitionStore` and `SpillContext`.

All logic is strictly opt-in behind `morsel_mode` (`prefer`/`required`) with
zero benchmark-specific rules, table names, or query patterns.

## Full 99/99 TPC-DS SF=1 Admission & Strict Parity

Host: `rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, 8 threads,
deterministic SF=1 Parquet (`--row-group-size 131072`).

```bash
harness.py bench /home/bits/.cache/morsel-tpcds/tpcds_sf1 \
  --runner /tmp/morsel_258_runner_final --revision b2053081e \
  --threads 8 --timeout 120 --cache warm --warmups 0 --repeats 1 \
  --arms stock_default morsel_pushdown
```

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted,
  **0 / 99** rejected.
- **Strict Stock DataFusion parity:** **99 / 99** queries match `stock_default`
  identically (lossless Arrow IPC comparison on every statement, including
  multi-statement `q14`, `q23`, `q24`, `q39`).

## Paired Before / After Benchmarks

All paired runs execute interleaved `base` (`16f1a1f1e`, Wave 7B head) vs.
`after` (`079445160`, Wave 7C) with `taskset -c 0-7`, 8 workers,
`morsel_mode=required`, `profile=pushdown`, warm OS page cache, 1 warmup + 5
interleaved repeats (medians in ms).

### 1. General Analytical Queries on SF=1 Parquet (`store_sales` 2.88M rows, `inventory` 11.75M rows)

#### Well-Predicted Cases (High Pruning / Multi-Level Rollup)

| Query | Optimization | Base ms | After ms | Total Speedup | Exec Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `syn_win_topn_rn_part` (`ROW_NUMBER <= 5`, partitioned) | `top_n` | 733.9 | 67.1 | **10.94x** | **12.41x** |
| `syn_win_topn_rank_part` (`RANK <= 3`, partitioned, heavy ties) | `top_n` | 346.4 | 40.4 | **8.58x** | **10.45x** |
| `syn_win_topn_dense_rank_part` (`DENSE_RANK <= 2`, partitioned, heavy ties) | `top_n` | 355.4 | 44.7 | **7.96x** | **9.62x** |
| `syn_win_topn_unpart_rn` (`ROW_NUMBER <= 20`, unpartitioned) | `top_n` | 2031.3 | 54.0 | **37.61x** | **44.30x** |
| `syn_rollup_4col_store_sales` (4-col `ROLLUP`, 2.88M rows) | `rollup` | 385.4 | 208.1 | **1.85x** | **1.89x** |
| `syn_rollup_3col_inventory` (3-col `ROLLUP`, 11.75M rows) | `rollup` | 316.1 | 122.0 | **2.59x** | **2.70x** |

#### Poorly-Predicted Cases (Low/Zero Pruning Guard) & Untouched Controls

Paired interleaved `base` (`16f1a1f1e`) vs. `after` (with finalize-time cost
guard + vectorized `lexsort_to_indices(..., Some(K))` fallback) on `store_sales`
(2.88M rows, 8 workers, 1 warmup + 5 repeats):

| Query | Category | Base ms | After ms | Total Speedup | Exec Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `poor_part_1M_keys_rn_le_5` (~1.1M partitions × ~2.5 rows, `rn <= 5`) | poorly predicted | 323.7 | 327.4 | 0.99x | 0.99x |
| `poor_part_1M_keys_rank_le_5` (~1.1M partitions × ~2.5 rows, `RANK <= 5`) | poorly predicted | 418.7 | 422.8 | 0.99x | 0.99x |
| `poor_part_1M_keys_dedup_rn_eq_1` (~1.1M partitions × ~2.5 rows, `rn = 1`) | poorly predicted | 294.1 | 271.6 | **1.08x** | **1.09x** |
| `poor_part_18K_keys_rn_le_1000` (18K partitions × ~160 rows, `rn <= 1000`) | poorly predicted | 171.7 | 196.1 | 0.88x | 0.87x |
| `poor_unpart_rn_le_1M` (unpartitioned `rn <= 1,000,000` / 2.88M) | poorly predicted | 1984.0 | 800.1 | **2.48x** | **2.50x** |
| `poor_unpart_rn_le_2_5M` (unpartitioned `rn <= 2,500,000` / 2.88M) | poorly predicted | 1967.5 | 1917.4 | **1.03x** | **1.03x** |
| `poor_unpart_rank_all_ties_11_7M` (`RANK() OVER (ORDER BY inv_warehouse_sk * 0) <= 1`, 11.75M rows) | poorly predicted | 553.7 | 556.7 | 0.99x | 1.00x |
| `poor_unpart_dense_rank_all_ties_11_7M` (`DENSE_RANK() OVER (ORDER BY inv_warehouse_sk * 0) <= 1`, 11.75M rows) | poorly predicted | 540.6 | 545.9 | 0.99x | 0.99x |
| `rollup_item_ticket_256MB` (`ROLLUP(ss_item_sk, ss_ticket_number)`, 256 MiB `FairSpillPool`, 0 spills) | bounded fair pool | 133.6 | 121.0 | **1.10x** | **1.11x** |
| `rollup_item_ticket_512MB` (`ROLLUP(ss_item_sk, ss_ticket_number)`, 512 MiB `FairSpillPool`, 0 spills) | bounded fair pool | 124.0 | 117.4 | **1.06x** | **1.06x** |
| `q67_192MB` (TPC-DS `q67`, 192 MiB `GreedyMemoryPool`) | bounded pool | 733.3 | 509.6 | **1.44x** | **1.45x** |
| `q67_384MB` (TPC-DS `q67`, 384 MiB `GreedyMemoryPool`) | bounded pool | 738.6 | 623.4 | **1.18x** | **1.19x** |
| `ctrl_window_no_fusion` (window with `OR` filter, no Top-N fusion) | untouched control | 167.5 | 156.1 | 1.07x | 1.08x |
| `ctrl_plain_groupby` (plain `GROUP BY`, no `ROLLUP`) | untouched control | 34.7 | 33.5 | 1.04x | 1.06x |

#### Bounded-Pool `q67` Matrix (`FairSpillPool` & `GreedyMemoryPool`, 112 / 128 / 144 MiB)

Paired interleaved `base` (`16f1a1f1e`) vs. `after` (`b2053081e`) and equivalent
`GROUPING SETS` form on SF=1 `q67` (8 workers, 1 warmup + 5 repeats, medians in
ms):

| Pool / Limit | Base ms (Spills / MB) | After ms (Spills / MB) | `GROUPING SETS` ms | Speedup vs Base | Exec Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `Greedy` 112 MiB | 646.6 (10 / 82.1 MB) | 516.5 (151 / 161.8 MB) | 198.0 | **1.25x** | **1.26x** |
| `Greedy` 128 MiB | 658.2 (10 / 82.1 MB) | 467.3 (148 / 158.9 MB) | 194.6 | **1.41x** | **1.42x** |
| `Greedy` 144 MiB | 664.6 (10 / 82.1 MB) | 411.1 (148 / 106.8 MB) | 193.2 | **1.62x** | **1.64x** |
| `Fair` 112 MiB | 1079.5 (74 / 170.9 MB) | 281.4 (83 / 79.7 MB) | 331.4 | **3.84x** | **4.00x** |
| `Fair` 128 MiB | 1044.9 (74 / 168.9 MB) | 278.6 (82 / 79.7 MB) | 292.2 | **3.75x** | **3.91x** |
| `Fair` 144 MiB | 1049.6 (74 / 170.4 MB) | 279.1 (83 / 79.7 MB) | 283.4 | **3.76x** | **3.92x** |

### 2. All 12 Plan-Changed TPC-DS SF=1 Queries (`top_n=` and/or `rollup_levels=(hierarchical)`)

Total sum across all 12 affected queries: `1,716.2 ms -> 1,405.8 ms`
(**1.22x** faster, `-310.4 ms`).

| Query | Optimization(s) | Base ms | After ms | Total Speedup | Exec Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| `q05` | `rollup` | 125.0 | 125.4 | 1.00x | 0.99x |
| `q14` | `rollup` | 455.3 | 458.5 | 0.99x | 0.99x |
| `q18` | `rollup` | 95.3 | 91.0 | **1.05x** | **1.06x** |
| `q22` | `rollup` | 288.2 | 81.2 | **3.55x** | **3.91x** |
| `q27` | `rollup` | 16.8 | 16.4 | 1.03x | 1.07x |
| `q36` | `rollup` | 15.7 | 15.5 | 1.01x | 1.03x |
| `q44` | `top_n` | 14.6 | 14.7 | 0.99x | 0.94x |
| `q67` | `rollup`, `top_n` | 261.3 | 164.8 | **1.59x** | **1.64x** |
| `q70` | `rollup`, `top_n` | 111.0 | 107.2 | **1.04x** | **1.04x** |
| `q77` | `rollup` | 147.5 | 148.3 | 0.99x | 1.00x |
| `q80` | `rollup` | 155.9 | 153.9 | 1.01x | 1.01x |
| `q86` | `rollup` | 29.6 | 28.9 | 1.03x | 1.02x |
