<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Step 4 Verification: Native Parallel `Window` Operator (TPC-DS 84 -> 99/99 = 100%)

Verification of the native parallel radix-partitioned `Window` stage
(`WindowSink` -> parallel per-partition sort & evaluate -> `FinalizedWindow`
source) in `MorselQueryPlanner` and `datafusion/core/src/morsel/window.rs`
(issue #248) on the deterministic TPC-DS Parquet datasets
(`benchmarks/morsel_tpcds/README.md`).

## 99-Query SF=1 Admission and Parity Audit

Command (8 threads, `--timeout 120`, deterministic SF=1 Parquet with
`--row-group-size 131072`):

```bash
harness.py audit <sf1_dir> --runner <morsel_tpcds_runner> --threads 8 --timeout 120 --format markdown
```

Results:

- **Morsel admission (`morsel_mode=required`):** **99 / 99 (100.0%)** admitted
  (up from **84 / 99**), **0 / 99** rejected.
- **Strict parity:** **99 / 99** admitted queries match Stock DataFusion
  (`stock_default`) identically (lossless Arrow IPC comparison on every
  statement, including multi-statement `q14`, `q23`, `q24`, `q39`).
- **Newly unlocked Window queries (+15):** `q12`, `q20`, `q36`, `q44`, `q47`,
  `q49`, `q51`, `q53`, `q57`, `q63`, `q67`, `q70`, `q86`, `q89`, `q98`.
- **SF=0.01 audit:** **99 / 99** queries admit natively in `morsel_mode=required`
  with strict Stock parity on all 98 queries executable by Stock DataFusion at
  SF=0.01 (`q90` divides by zero in Stock DataFusion itself at SF=0.01 because
  `pm_count = 0`; `q90` admits natively and passes full strict parity at SF=1).
- **Harness table-extraction fix:** Updated `extract_referenced_tables` in
  `benchmarks/morsel_tpcds/harness.py` to parse SQL `FROM`/`JOIN` clauses so
  column/subquery/CTE aliases named `item` (`q49`) or `store` (`q49`, `q51`)
  are no longer misclassified as scanned TPC-DS tables during `validate_plan`.

## SF=1 Warm-Cache Comparison on the 15 Newly Unlocked Queries

Command (`taskset -c 0-7`, 8 threads, `--cache warm`, 1 warmup + 5 repeats,
`rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, DuckDB `2.0.1`, PyArrow
`26.0.1`):

```bash
taskset -c 0-7 harness.py bench <sf1_dir> \
  --runner <morsel_tpcds_runner> --revision <rev> \
  --threads 8 --timeout 120 --cache warm --warmups 1 --repeats 5 \
  --arms stock_default stock_pushdown morsel_pushdown duckdb_default \
  --queries q12 q20 q36 q44 q47 q49 q51 q53 q57 q63 q67 q70 q86 q89 q98
```

All **15 / 15** queries passed strict `morsel_pushdown == stock_default` and
`stock_default == duckdb_default` parity checks prior to timing. Medians in ms:

| Query                          |  Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | Morsel / Stock(def) | Morsel / DuckDB |
| ------------------------------ | ----: | -----------------: | ------------------: | -------------------: | ------------------: | ------------------: | --------------: |
| `q12`                          |   100 |               39.0 |                31.9 |                 32.1 |                32.1 |               0.82x |           1.00x |
| `q20`                          |   100 |               49.4 |                36.9 |                 39.0 |                36.5 |               0.79x |           1.07x |
| `q36`                          |     1 |               18.7 |                18.4 |                 14.3 |                31.9 |               0.76x |           0.45x |
| `q44`                          |     0 |               18.0 |                18.2 |                 13.6 |                32.9 |               0.75x |           0.41x |
| `q47`                          |   100 |              319.0 |               335.8 |                203.1 |               108.5 |               0.64x |           1.87x |
| `q49`                          |    31 |              168.5 |               128.9 |                134.4 |               123.6 |               0.80x |           1.09x |
| `q51`                          |   100 |              189.3 |               201.1 |                230.7 |               182.5 |               1.22x |           1.26x |
| `q53`                          |    14 |               53.4 |                43.4 |                 40.9 |                33.1 |               0.77x |           1.24x |
| `q57`                          |   100 |              166.5 |               163.5 |                114.6 |                62.9 |               0.69x |           1.82x |
| `q63`                          |    44 |               53.9 |                44.8 |                 41.5 |                35.0 |               0.77x |           1.19x |
| `q67`                          |   100 |              236.0 |               246.3 |                246.5 |               217.0 |               1.04x |           1.14x |
| `q70`                          |     3 |              199.4 |               221.9 |                196.2 |                81.2 |               0.98x |           2.42x |
| `q86`                          |   100 |               30.0 |                35.8 |                 29.0 |                29.0 |               0.97x |           1.00x |
| `q89`                          |   100 |               60.2 |                56.8 |                 46.4 |                42.0 |               0.77x |           1.10x |
| `q98`                          | 2,486 |               67.7 |                46.9 |                 44.3 |                45.2 |               0.65x |           0.98x |
| **GeoMean (15 newly unlocked)** |     — |           **76.6** |            **70.9** |             **62.5** |            **56.9** |           **0.82x** |       **1.10x** |
