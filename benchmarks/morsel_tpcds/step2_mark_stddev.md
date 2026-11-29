<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Step 2 Verification: Native `LeftMark` / `RightMark` HashJoin and `STDDEV` / `VARIANCE` Aggregates (TPC-DS 72 -> 77/99)

Verification of native `JoinType::LeftMark` / `JoinType::RightMark`
(`ProbeMark { null_aware }` and `BuildMark`) in `HashJoinProbe` /
`MorselQueryPlanner` and DataFusion's built-in `stddev` / `stddev_samp` /
`stddev_pop` / `var` / `var_samp` / `var_pop` aggregates in `AggregateSink`
(issue #246) on the deterministic SF=1 TPC-DS Parquet dataset
(`benchmarks/morsel_tpcds/README.md`).

## 99-Query SF=1 Admission and Parity Audit

Command (8 threads, `--timeout 120`, deterministic SF=1 Parquet with
`--row-group-size 131072`):

```bash
harness.py audit <sf1_dir> --runner <morsel_tpcds_runner> --threads 8 --timeout 120 --format markdown
```

Results at revision `4599fe545e2a6e0080946e71d0d97256c7ec823a`:

- **Morsel admission (`morsel_mode=required`):** **77 / 99 (77.8%)** admitted
  (up from **72 / 99**), **22 / 99** rejected.
- **Strict parity:** **77 / 77** admitted queries match Stock DataFusion
  (`stock_default`) identically (lossless Arrow IPC comparison on every
  statement, including both statements of `q39`).
- **Newly unlocked `LeftMark` join queries (+3):** `q10`, `q35`, `q45`.
- **Newly unlocked `stddev`/`variance` aggregate queries (+2):** `q17`, `q39`.

### Remaining `morsel_mode=required` Primary Rejections (22 / 99)

| Rejection Category            | Queries Blocked | Query IDs                                                                                               |
| ----------------------------- | --------------: | ------------------------------------------------------------------------------------------------------- |
| Window                        |              15 | `q12`, `q20`, `q36`, `q44`, `q47`, `q49`, `q51`, `q53`, `q57`, `q63`, `q67`, `q70`, `q86`, `q89`, `q98` |
| ROLLUP / GROUPING SETS / CUBE |               7 | `q05`, `q14`, `q18`, `q22`, `q27`, `q77`, `q80`                                                         |

## SF=1 Warm-Cache Comparison on the 5 Newly Unlocked Queries

Command (`taskset -c 0-7`, 8 threads, `--cache warm`, 1 warmup + 5 repeats,
`rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, DuckDB `2.0.1`,
PyArrow `26.0.1`):

```bash
taskset -c 0-7 harness.py bench <sf1_dir> \
  --runner <morsel_tpcds_runner> --revision <rev> \
  --threads 8 --timeout 120 --cache warm --warmups 1 --repeats 5 \
  --arms stock_default stock_pushdown morsel_pushdown duckdb_default \
  --queries q10 q17 q35 q39 q45
```

All **5 / 5** queries passed strict `morsel_pushdown == stock_default` and
`stock_default == duckdb_default` parity checks prior to timing. Medians in ms:

| Query                            | Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | Morsel / Stock(def) | Morsel / DuckDB |
| -------------------------------- | ---: | -----------------: | ------------------: | -------------------: | ------------------: | ------------------: | --------------: |
| `q10`                            |    2 |               95.4 |               117.7 |                101.5 |               104.1 |               1.06x |           0.97x |
| `q17`                            |    1 |              166.6 |                93.4 |                103.1 |                69.8 |               0.62x |           1.48x |
| `q35`                            |  100 |              114.0 |               136.4 |                112.8 |               111.8 |               0.99x |           1.01x |
| `q39`                            |  153 |              193.9 |               199.5 |                139.8 |               115.8 |               0.72x |           1.21x |
| `q45`                            |   16 |               47.5 |                44.7 |                 45.6 |                51.8 |               0.96x |           0.88x |
| **GeoMean (5 newly unlocked)**   |    — |          **110.8** |           **106.0** |             **94.5** |            **86.6** |           **0.85x** |       **1.09x** |
