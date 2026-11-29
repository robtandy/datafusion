<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Step 3 Verification: Native `ROLLUP`, `CUBE`, `GROUPING SETS`, and `GROUPING()` (TPC-DS 77 -> 84/99)

Verification of native `ROLLUP`, `CUBE`, `GROUPING SETS`, and `GROUPING(...)` /
`__grouping_id` semantics in `MorselQueryPlanner` and `AggregateSink` (issue
#247) on the deterministic SF=1 TPC-DS Parquet dataset
(`benchmarks/morsel_tpcds/README.md`).

## 99-Query SF=1 Admission and Parity Audit

Command (8 threads, `--timeout 120`, deterministic SF=1 Parquet with
`--row-group-size 131072`):

```bash
harness.py audit <sf1_dir> --runner <morsel_tpcds_runner> --threads 8 --timeout 120 --format markdown
```

Results at revision `b8d4e8bbe595f57ef6829def9b88a13c77f577c2`:

- **Morsel admission (`morsel_mode=required`):** **84 / 99 (84.8%)** admitted
  (up from **77 / 99**), **15 / 99** rejected.
- **Strict parity:** **84 / 84** admitted queries match Stock DataFusion
  (`stock_default`) identically (lossless Arrow IPC comparison on every
  statement, including both statements of `q14` and `q39`).
- **Newly unlocked `ROLLUP` / `GROUPING()` queries (+7):** `q05`, `q14`, `q18`,
  `q22`, `q27`, `q77`, `q80`.
- **Partially unblocked (rollup half ready, Window remaining):** `q36`, `q67`,
  `q70`, `q86`.

### Remaining `morsel_mode=required` Primary Rejections (15 / 99)

| Rejection Category | Queries Blocked | Query IDs                                                                                               |
| ------------------ | --------------: | ------------------------------------------------------------------------------------------------------- |
| Window             |              15 | `q12`, `q20`, `q36`, `q44`, `q47`, `q49`, `q51`, `q53`, `q57`, `q63`, `q67`, `q70`, `q86`, `q89`, `q98` |

## SF=1 Warm-Cache Comparison on the 7 Newly Unlocked Queries

Command (`taskset -c 0-7`, 8 threads, `--cache warm`, 1 warmup + 5 repeats,
`rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, DuckDB `2.0.1`, PyArrow
`26.0.1`):

```bash
taskset -c 0-7 harness.py bench <sf1_dir> \
  --runner <morsel_tpcds_runner> --revision <rev> \
  --threads 8 --timeout 120 --cache warm --warmups 1 --repeats 5 \
  --arms stock_default stock_pushdown morsel_pushdown duckdb_default \
  --queries q05 q14 q18 q22 q27 q77 q80
```

All **7 / 7** queries passed strict `morsel_pushdown == stock_default` and
`stock_default == duckdb_default` parity checks prior to timing. Medians in ms:

| Query                          | Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | Morsel / Stock(def) | Morsel / DuckDB |
| ------------------------------ | ---: | -----------------: | ------------------: | -------------------: | ------------------: | ------------------: | --------------: |
| `q05`                          |  100 |              139.6 |               117.5 |                125.0 |               115.9 |               0.90x |           1.08x |
| `q14`                          |  200 |              666.9 |               666.7 |                418.8 |               448.6 |               0.63x |           0.93x |
| `q18`                          |  100 |              143.5 |               103.9 |                135.1 |               106.2 |               0.94x |           1.27x |
| `q22`                          |  100 |              348.2 |               359.3 |                266.4 |                69.1 |               0.77x |           3.86x |
| `q27`                          |    1 |               20.8 |                21.0 |                 16.2 |                40.3 |               0.78x |           0.40x |
| `q77`                          |   44 |              135.9 |               151.4 |                147.8 |               109.0 |               1.09x |           1.36x |
| `q80`                          |  100 |              250.6 |               152.9 |                152.3 |               138.0 |               0.61x |           1.10x |
| **GeoMean (7 newly unlocked)** |    — |          **164.8** |           **146.2** |            **131.7** |           **112.7** |           **0.80x** |       **1.17x** |
