<!--
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements
-->

# Step 1 Verification: Native `UNION` / `UNION ALL` / Set Operations (TPC-DS 62 -> 72/99)

Verification of native `LogicalPlan::Union` (`Source::Union`), `UNION`
(`Distinct` over `Union`), `INTERSECT`, and `EXCEPT` in `MorselQueryPlanner` /
`MorselExec` (issue #245) on the deterministic SF=1 TPC-DS Parquet dataset
(`benchmarks/morsel_tpcds/README.md`).

## 99-Query SF=1 Admission and Parity Audit

Command (8 threads, `--timeout 120`, deterministic SF=1 Parquet with
`--row-group-size 131072`):

```bash
harness.py audit <sf1_dir> --runner <morsel_tpcds_runner> --threads 8 --timeout 120 --format markdown
```

Results at revision `02ab2ca79cc4e6d34f62b9382731c9034a238aaa`:

- **Morsel admission (`morsel_mode=required`):** **72 / 99 (72.7%)** admitted
  (up from **62 / 99**), **27 / 99** rejected.
- **Strict parity:** **72 / 72** admitted queries match Stock DataFusion
  (`stock_default`) identically (lossless Arrow IPC comparison on every
  statement, including both statements of `q23`).
- **Newly unlocked sole-blocker Union queries (+10):** `q02`, `q23`, `q33`,
  `q54`, `q56`, `q60`, `q66`, `q71`, `q75`, `q76`.
- **Partially unblocked queries (Union half cleared):** `q49` (now blocked only
  by `Window`), plus `q05`, `q14`, `q77`, `q80` (blocked only by
  `ROLLUP / GROUPING SETS / CUBE`).

### Remaining `morsel_mode=required` Primary Rejections (27 / 99)

| Rejection Category                 | Queries Blocked | Query IDs                                                                                               |
| ---------------------------------- | --------------: | ------------------------------------------------------------------------------------------------------- |
| Window                             |              15 | `q12`, `q20`, `q36`, `q44`, `q47`, `q49`, `q51`, `q53`, `q57`, `q63`, `q67`, `q70`, `q86`, `q89`, `q98` |
| ROLLUP / GROUPING SETS / CUBE      |               7 | `q05`, `q14`, `q18`, `q22`, `q27`, `q77`, `q80`                                                         |
| Unsupported Join Type (LeftMark)   |               3 | `q10`, `q35`, `q45`                                                                                     |
| Unsupported Aggregate (stddev/var) |               2 | `q17`, `q39`                                                                                            |

## SF=1 Warm-Cache Comparison on the 10 Newly Unlocked Queries

Command (`taskset -c 0-7`, 8 threads, `--cache warm`, 1 warmup + 5 repeats,
`rob-tandy-dduck1`, `aarch64`, Linux `7.0.0-1014-aws`, DuckDB `2.0.1`,
PyArrow `26.0.1`; note that host background load varied across trials on the
shared worker host):

```bash
taskset -c 0-7 harness.py bench <sf1_dir> \
  --runner <morsel_tpcds_runner> --revision <rev> \
  --threads 8 --timeout 120 --cache warm --warmups 1 --repeats 5 \
  --arms stock_default stock_pushdown morsel_pushdown duckdb_default \
  --queries q02 q23 q33 q54 q56 q60 q66 q71 q75 q76
```

All **10 / 10** queries passed strict `morsel_pushdown == stock_default` and
`stock_default == duckdb_default` parity checks prior to timing. Medians in ms:

| Query                               |  Rows | `stock_default` ms | `stock_pushdown` ms | `morsel_pushdown` ms | `duckdb_default` ms | Morsel / Stock(def) | Morsel / DuckDB |
| ----------------------------------- | ----: | -----------------: | ------------------: | -------------------: | ------------------: | ------------------: | --------------: |
| `q02`                               | 2,513 |              116.7 |               122.8 |                 82.3 |                60.4 |               0.70x |           1.36x |
| `q23` _(degenerate at SF=1)_        |     1 |             1101.7 |               824.2 |                665.1 |               778.6 |               0.60x |           0.85x |
| `q33`                               |   100 |               96.2 |                89.1 |                 93.4 |                94.7 |               0.97x |           0.99x |
| `q54` _(degenerate at SF=1)_        |     0 |              100.5 |                57.4 |                 61.1 |                65.9 |               0.61x |           0.93x |
| `q56`                               |    78 |              244.2 |               166.1 |                193.5 |               114.1 |               0.79x |           1.70x |
| `q60`                               |   100 |              189.9 |               298.1 |                400.5 |               194.2 |               2.11x |           2.06x |
| `q66`                               |     5 |              290.7 |               294.1 |                268.6 |               219.7 |               0.92x |           1.22x |
| `q71`                               | 1,102 |              299.1 |               194.8 |                252.6 |                83.8 |               0.84x |           3.02x |
| `q75`                               |   100 |              726.7 |               702.8 |                740.0 |               337.6 |               1.02x |           2.19x |
| `q76`                               |   100 |              277.8 |               271.1 |                341.8 |               204.1 |               1.23x |           1.67x |
| **GeoMean (10 newly unlocked)**     |     — |          **251.5** |           **221.1** |            **230.1** |           **155.5** |           **0.91x** |       **1.48x** |
| **GeoMean (8 non-degenerate)**      |     — |          **234.5** |           **222.1** |            **237.8** |           **141.5** |           **1.01x** |       **1.68x** |
