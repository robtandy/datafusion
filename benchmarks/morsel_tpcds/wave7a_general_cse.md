<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Wave 7A Verification: General Filter-Factored Stage CSE & Shared Multi-Consumer Scans

Verification of the general-purpose Stage CSE and shared table scan extensions
in `datafusion/core/src/morsel/` (`cse.rs`, `planner.rs`, `dag.rs`, `parquet.rs`,
issue #256):

1. **Filter-factored Stage CSE:** Canonicalizes repeated expensive subplan
   skeletons (`Aggregate`, `Join`, `Union`, `Window`, `Distinct`, `Sort`) whose
   only differences are pure, volatile-free pushed-down predicates on pullable
   columns, materializes the shared skeleton once under the algebraically
   normalized disjunctive predicate (common conjunct factoring, deduplication,
   exact integer interval coalescing, and range envelope extraction), and
   applies each consumer's residual filter over `StageSource`.
2. **Universal multi-consumer dynamic join filter pushdown:** Allows dynamic
   join filters from downstream `Inner`/`ProbeSemi` joins to push into a shared
   stage when every single reference to that stage across the DAG joins on the
   exact same output column(s) with no dependency cycles, while continuing to
   isolate non-universal filters.
3. **Multi-consumer shared table scans:** Fuses compatible independent scans of
   the same `NativeParquet` / `MemTable` source into a single shared scan stage
   under the union projection and simplified disjunctive predicate, guarded by
   projection-bloat, Parquet row-group pruning I/O-savings (`>= 1.5x`),
   outer-join dynamic-filter, volatility, and memory/spill-budget checks.

All logic is strictly opt-in behind `morsel_mode` (`prefer`/`required`) with
zero query-ID, table-name, or benchmark-specific rules.

## Full 99/99 TPC-DS SF=1 Admission & Strict Parity

Host: `rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, 8 threads,
deterministic SF=1 Parquet (`--row-group-size 131072`).

```bash
harness.py audit <sf1_dir> --runner <runner_after> --threads 8 --timeout 120 --format markdown
harness.py bench <sf1_dir> --runner <runner_after> --revision wave7a_v2 \
  --threads 8 --timeout 120 --cache warm --warmups 0 --repeats 1 \
  --arms stock_default morsel_pushdown
```

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted,
  **0 / 99** rejected.
- **Strict Stock DataFusion parity:** **99 / 99** queries match `stock_default`
  identically (lossless Arrow IPC comparison on every statement).

## Paired Before / After Benchmarks

All paired runs execute interleaved `base` (`d7ba959d6`) vs. `after` (Wave 7A)
with `taskset -c 0-7`, 8 workers, `morsel_mode=required`, `profile=pushdown`,
warm OS page cache.

### 1. Generic Synthetic Multi-Reference SQL Queries (1 warmup + 5 repeats)

Queries run over SF=1 Parquet tables (generic YoY self-join CTE, unpruned
`UNION ALL` filtered CTE, 6-KPI repeated filtered table scan, and a single-scan
grouped aggregate control):

| Synthetic Query | Base ms | After ms | Speedup | Exec Speedup | Bytes Scanned (MB) | Morsels Claimed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `syn_yoy_cte` (YoY filtered CTE self-join) | 146.0 | 126.9 | 1.15x | 1.16x | 52.6 -> 26.3 | 71 -> 36 |
| `syn_union_cte` (unpruned `UNION ALL` CTE reuse) | 114.8 | 70.1 | 1.64x | 1.82x | 41.0 -> 20.6 | 102 -> 52 |
| `syn_multi_kpi_scan` (6-KPI shared table scan) | 177.0 | 73.4 | 2.41x | 3.02x | 90.7 -> 20.9 | 192 -> 32 |
| `syn_single_scan_ctrl` (single-scan control) | 37.8 | 35.9 | 1.05x | 1.08x | 15.5 -> 15.5 | 32 -> 32 |

### 2. TPC-DS SF=1 Multi-Branch & Single-Scan Non-Regression (1 warmup + 5 repeats)

| Query | Class | Base ms (Exec) | After ms (Exec) | Total Speedup | Exec Speedup | Bytes Scanned (MB) | Morsels Claimed |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `q04` | Filter-factored CTE | 750.7 (660.0) | 252.3 (193.2) | **2.98x** | **3.42x** | 224.0 -> 112.0 | 146 -> 73 |
| `q11` | Filter-factored CTE | 425.3 (362.9) | 183.2 (141.8) | **2.32x** | **2.56x** | 92.4 -> 46.2 | 108 -> 54 |
| `q31` | Filter-factored CTE | 220.0 (182.5) | 111.1 (75.1) | **1.98x** | **2.43x** | 94.0 -> 31.5 | 168 -> 56 |
| `q74` | Filter-factored CTE | 271.7 (210.8) | 129.8 (90.9) | **2.09x** | **2.32x** | 69.1 -> 34.5 | 108 -> 54 |
| `q09` | Shared table scan (15x -> 1x) | 264.4 (227.8) | 116.5 (74.6) | **2.27x** | **3.05x** | 133.1 -> 21.3 | 481 -> 33 |
| `q28` | Shared table scan (6x -> 1x) | 310.4 (276.2) | 134.8 (82.1) | **2.30x** | **3.37x** | 110.9 -> 18.5 | 192 -> 32 |
| **Sum (6 targets)** | — | **2,242.5** | **927.7** | **2.42x** | — | **723.5 -> 264.0** | **1,203 -> 302** |
| **GeoMean (6 targets)** | — | — | — | **2.30x** | **2.83x** | — | — |
| `q75` | Filter-factored `UNION` CTE | 237.7 (183.9) | 165.8 (120.0) | **1.43x** | **1.53x** | 108.1 -> 57.9 | 143 -> 80 |
| `q88` | Existing Exact CSE control | 90.6 (46.3) | 94.2 (48.9) | 0.96x | 0.95x | 15.9 -> 15.9 | 49 -> 49 |
| `q06` | Single-scan control | 75.6 (45.2) | 77.4 (46.1) | 0.98x | 0.98x | 15.3 -> 15.3 | 42 -> 42 |
| `q19` | Single-scan control | 70.1 (40.4) | 68.6 (38.8) | 1.02x | 1.04x | 28.0 -> 28.0 | 39 -> 39 |
| `q42` | Single-scan control | 45.9 (19.3) | 45.3 (18.8) | 1.01x | 1.03x | 15.8 -> 15.8 | 34 -> 34 |
| `q52` | Single-scan control | 46.3 (19.3) | 46.7 (19.2) | 0.99x | 1.00x | 15.8 -> 15.8 | 34 -> 34 |
| `q96` | Single-scan control | 53.5 (26.8) | 53.9 (27.0) | 0.99x | 0.99x | 14.9 -> 14.9 | 35 -> 35 |

### 3. TPC-H SF=5 Non-Regression Check (All 22 Queries, 1 warmup + 3 repeats)

Every query produced identical row counts and bit-for-bit identical
`bytes_scanned` between `base` and `after`:

- **Total sum (22 queries):** `7,868.2 ms` -> `7,813.1 ms` (`1.01x`, no regression)
- **Geometric mean (`after / base`):** **`0.994x`**
- **Range across all 22 queries:** `0.902x` (`q15`) to `1.027x` (`q06`, `q16`),
  with zero bytes-scanned or plan regressions on any query.
