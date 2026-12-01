# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import io
from contextlib import redirect_stdout
from decimal import Decimal
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

from harness import (
    ARMS,
    MORSEL_ADMITTED_QUERIES,
    STANDARD_TPCH_QUERIES,
    TPCH_TABLES,
    WORKLOADS,
    ClickHouseRunner,
    DataFusionRunner,
    DuckDbRunner,
    _default_generate_chunks,
    _parse_clickhouse_stderr,
    clickhouse_cmd_prefix,
    compare_tables,
    dataset_summary,
    evict_files,
    find_clickhouse_bin,
    generate,
    infer_scale_factor,
    parse_memory_limit,
    render_clickhouse_sql,
    render_workload_sql,
    require_cold_cache,
    require_warm_cache,
    resolve_arms,
    resolve_queries,
    run_bench,
    summarize_jsonl,
    table_files,
    validate_plan,
    verify_suite,
    warm_files,
)


def _has_clickhouse() -> bool:
    try:
        find_clickhouse_bin()
        return True
    except FileNotFoundError:
        return False


def _linux_fstype(path: Path) -> str | None:
    mounts = Path("/proc/mounts")
    if not mounts.is_file():
        return None
    resolved = path.resolve()
    best_len = -1
    best_fstype = None
    for line in mounts.read_text().splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        mount_point = Path(parts[1].replace("\\040", " "))
        try:
            resolved.relative_to(mount_point)
        except ValueError:
            continue
        mp_len = len(mount_point.as_posix())
        if mp_len > best_len:
            best_len = mp_len
            best_fstype = parts[2]
    return best_fstype


def _find_disk_temp_parent() -> Path | None:
    candidates: list[Path] = []
    env_dir = os.getenv("MORSEL_TPCH_DISK_TMPDIR")
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend(
        [
            Path(tempfile.gettempdir()),
            Path.home() / ".cache",
            Path(__file__).resolve().parent,
        ]
    )
    for cand in candidates:
        if not cand.is_dir() or not os.access(cand, os.W_OK | os.X_OK):
            continue
        fstype = _linux_fstype(cand)
        if fstype is None or fstype in ("tmpfs", "ramfs"):
            continue
        return cand
    return None


EXPECTED_SF001_ROWS = {
    "lineitem": 60175,
    "orders": 15000,
    "partsupp": 8000,
    "part": 2000,
    "customer": 1500,
    "supplier": 100,
    "nation": 25,
    "region": 5,
}

EXPECTED_SF001_QUERY_ROWS = {
    "q1": 4,
    "q2": 4,
    "q3": 10,
    "q4": 5,
    "q5": 5,
    "q6": 1,
    "q7": 4,
    "q8": 2,
    "q9": 173,
    "q10": 20,
    "q11": 1,
    "q12": 2,
    "q13": 33,
    "q14": 1,
    "q15": 1,
    "q16": 296,
    "q17": 1,
    "q18": 2,
    "q19": 1,
    "q20": 1,
    "q21": 1,
    "q22": 7,
    "q1_unordered": 4,
    "q6_count": 1,
    "q6_scan": 1191,
}


class TpchHarnessTest(unittest.TestCase):
    def test_generate_sf001_is_repeatable_and_standard_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = Path(tmp) / "first sf001"
            second = Path(tmp) / "second sf001"
            generate(first, sf=0.01, row_group_size=131_072)
            generate(second, sf=0.01, row_group_size=131_072)

            summary = dataset_summary(first)
            self.assertEqual(set(summary["tables"].keys()), set(TPCH_TABLES.keys()))
            for table, expected_rows in EXPECTED_SF001_ROWS.items():
                self.assertEqual(summary["tables"][table]["rows"], expected_rows)
                files_a = table_files(first, table)
                files_b = table_files(second, table)
                self.assertEqual([f.name for f in files_a], [f.name for f in files_b])
                for fa, fb in zip(files_a, files_b):
                    self.assertEqual(fa.read_bytes(), fb.read_bytes())
                    pf = pq.ParquetFile(fa)
                    for rg_idx in range(pf.num_row_groups):
                        rg = pf.metadata.row_group(rg_idx)
                        for col_idx in range(rg.num_columns):
                            col = rg.column(col_idx)
                            self.assertEqual(col.compression, "ZSTD")
                            self.assertTrue(col.is_stats_set)

            lineitem_schema = pq.ParquetFile(
                table_files(first, "lineitem")[0]
            ).schema_arrow
            self.assertEqual(lineitem_schema.field("l_orderkey").type, pa.int64())
            self.assertEqual(
                lineitem_schema.field("l_quantity").type, pa.decimal128(15, 2)
            )
            self.assertEqual(lineitem_schema.field("l_shipdate").type, pa.date32())

    def test_generate_sf001_small_row_group_exercises_multi_batch_sharding(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "sf001_rg1000"
            generate(out_dir, sf=0.01, row_group_size=1000)
            summary = dataset_summary(out_dir)

            self.assertEqual(summary["total_rows"], sum(EXPECTED_SF001_ROWS.values()))
            for table, expected_rows in EXPECTED_SF001_ROWS.items():
                self.assertEqual(summary["tables"][table]["rows"], expected_rows)

            # 60,175 rows / 16 files = 3,760 or 3,761 rows/file -> 4 RGs/file = 64 RGs.
            self.assertEqual(summary["tables"]["lineitem"]["files"], 16)
            self.assertEqual(summary["tables"]["lineitem"]["row_groups"], 64)

            # Verify strict primary-key order is preserved across streamed shards.
            prev_key = None
            for part in table_files(out_dir, "lineitem"):
                tbl = pq.read_table(part, columns=["l_orderkey", "l_linenumber"])
                keys = list(
                    zip(
                        tbl.column("l_orderkey").to_pylist(),
                        tbl.column("l_linenumber").to_pylist(),
                    )
                )
                self.assertTrue(keys)
                if prev_key is not None:
                    self.assertLess(prev_key, keys[0])
                self.assertEqual(keys, sorted(keys))
                prev_key = keys[-1]

    def test_validate_plan_enforces_stock_and_morsel_invariants(self):
        stock_ev = {"plan": "DataSourceExec: file_type=parquet\n"}
        morsel_count_ev = {
            "plan": "MorselExec: workers=4, NativeParquet[lineitem] -> Filter[...] -> CountSink; FinalizedCountSource",
            "parquet_morsels_claimed": 16,
            "count_finalizations": 1,
            "aggregate_finalizations": 0,
        }
        morsel_scan_ev = {
            "plan": "MorselExec: workers=4, NativeParquet[lineitem] -> Filter[...] -> Projection[...] -> ResultSink[capacity=2]",
            "parquet_morsels_claimed": 16,
            "count_finalizations": 0,
            "aggregate_finalizations": 0,
        }
        morsel_agg_ev = {
            "plan": "MorselExec: workers=4, NativeParquet[lineitem] -> Filter[...] -> AggregateSink[aggr=[sum(...)]]; FinalizedAggregateSource",
            "parquet_morsels_claimed": 16,
            "count_finalizations": 0,
            "aggregate_finalizations": 1,
        }
        rgs = {"lineitem": 16}

        validate_plan(stock_ev, ARMS["stock_no_pushdown"], WORKLOADS["q6_count"], rgs)
        validate_plan(
            morsel_count_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q6_count"], rgs
        )
        validate_plan(
            morsel_scan_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q6_scan"], rgs
        )
        validate_plan(morsel_agg_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q6"], rgs)
        validate_plan(
            morsel_agg_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q1_unordered"], rgs
        )

        # Stock arm must reject MorselExec plan.
        with self.assertRaises(ValueError):
            validate_plan(
                morsel_count_ev, ARMS["stock_no_pushdown"], WORKLOADS["q6_count"], rgs
            )

        # Morsel arm must reject stock fallback, partial RG claims, or mismatched CountSink.
        for bad in (
            stock_ev,
            dict(morsel_count_ev, parquet_morsels_claimed=8),
            dict(morsel_count_ev, count_finalizations=0),
            dict(morsel_count_ev, plan=morsel_scan_ev["plan"]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_plan(
                    bad, ARMS["morsel_no_pushdown"], WORKLOADS["q6_count"], rgs
                )

        # Scan query must reject unexpected CountSink / count_finalizations.
        with self.assertRaises(ValueError):
            validate_plan(
                morsel_count_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q6_scan"], rgs
            )

    def test_validate_plan_handles_multi_table_join_plans(self):
        join_ev = {
            "plan": (
                "MorselExec: workers=4, [Build: NativeParquet[part] -> HashJoinBuildSink]; "
                "NativeParquet[lineitem] -> Filter[...] -> HashJoinProbe[...] -> "
                "AggregateSink[aggr=[sum(...)]]; FinalizedAggregateSource"
            ),
            "parquet_morsels_claimed": 18,
            "count_finalizations": 0,
            "aggregate_finalizations": 1,
            "join_build_finalizations": 1,
            "sort_finalizations": 0,
            "topn_finalizations": 0,
        }
        rgs = {"lineitem": 16, "part": 2}

        validate_plan(join_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q14"], rgs)
        validate_plan(join_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q19"], rgs)
        validate_plan(
            dict(join_ev, parquet_morsels_claimed=10),
            ARMS["morsel_pruning"],
            WORKLOADS["q14"],
            rgs,
        )
        validate_plan(
            dict(join_ev, parquet_morsels_claimed=18),
            ARMS["morsel_pushdown"],
            WORKLOADS["q19"],
            rgs,
        )

        # Missing build-side NativeParquet[part] must fail.
        missing_part = dict(
            join_ev,
            plan="MorselExec: workers=4, NativeParquet[lineitem] -> AggregateSink; FinalizedAggregateSource",
        )
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_plan(
                missing_part, ARMS["morsel_no_pushdown"], WORKLOADS["q14"], rgs
            )

        # Mismatched join_build_finalizations must fail.
        with self.assertRaisesRegex(ValueError, "join_build_finalizations"):
            validate_plan(
                dict(join_ev, join_build_finalizations=0),
                ARMS["morsel_no_pushdown"],
                WORKLOADS["q14"],
                rgs,
            )

        # Verify SortSink and TopNSink validation (Checkpoint B q1, q3, q12).
        q1_ev = {
            "plan": (
                "MorselExec: workers=4, NativeParquet[lineitem] -> AggregateSink; "
                "FinalizedAggregateSource -> SortSink; FinalizedSortSource"
            ),
            "parquet_morsels_claimed": 16,
            "count_finalizations": 0,
            "aggregate_finalizations": 1,
            "join_build_finalizations": 0,
            "sort_finalizations": 1,
            "topn_finalizations": 0,
        }
        validate_plan(q1_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q1"], rgs)
        with self.assertRaisesRegex(ValueError, "SortSink"):
            validate_plan(
                dict(q1_ev, sort_finalizations=0),
                ARMS["morsel_no_pushdown"],
                WORKLOADS["q1"],
                rgs,
            )

        q3_rgs = {"customer": 2, "orders": 8, "lineitem": 16}
        q3_ev = {
            "plan": (
                "MorselExec: workers=4, [Build: NativeParquet[customer] -> HashJoinBuildSink]; "
                "[Build: NativeParquet[orders] -> HashJoinProbe -> HashJoinBuildSink]; "
                "NativeParquet[lineitem] -> HashJoinProbe -> AggregateSink; "
                "FinalizedAggregateSource -> TopNSink[limit=10]; FinalizedTopNSource"
            ),
            "parquet_morsels_claimed": 26,
            "count_finalizations": 0,
            "aggregate_finalizations": 1,
            "join_build_finalizations": 2,
            "sort_finalizations": 0,
            "topn_finalizations": 1,
        }
        validate_plan(q3_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q3"], q3_rgs)
        with self.assertRaisesRegex(ValueError, "TopNSink"):
            validate_plan(
                dict(q3_ev, topn_finalizations=0),
                ARMS["morsel_no_pushdown"],
                WORKLOADS["q3"],
                q3_rgs,
            )

        # Under no_pushdown, claims must equal the sum across all scanned tables (16 + 2 = 18).
        for bad_claims in (16, 17, 19):
            with self.subTest(bad_claims=bad_claims), self.assertRaises(ValueError):
                validate_plan(
                    dict(join_ev, parquet_morsels_claimed=bad_claims),
                    ARMS["morsel_no_pushdown"],
                    WORKLOADS["q14"],
                    rgs,
                )

        # Under pruning/pushdown, claims must be in 1..=sum.
        for bad_claims in (0, 19):
            with self.subTest(pruning_bad=bad_claims), self.assertRaises(ValueError):
                validate_plan(
                    dict(join_ev, parquet_morsels_claimed=bad_claims),
                    ARMS["morsel_pruning"],
                    WORKLOADS["q14"],
                    rgs,
                )

    def test_validate_plan_handles_multistage_repeated_scans_and_short_circuit(self):
        # Q13: GroupCountSink + AggregateSink + SortSink + HashJoinBuildSink.
        q13_rgs = {"customer": 2, "orders": 8}
        q13_ev = {
            "plan": (
                "MorselExec: workers=4, [Stage stage_0: [Build: NativeParquet[customer] -> HashJoinBuildSink]; "
                "NativeParquet[orders] -> HashJoinProbe -> AggregateSink; FinalizedAggregateSource]; "
                "StageSource[stage_0] -> GroupCountSink[key=c_count@0]; FinalizedGroupCountSource -> "
                "SortSink; FinalizedSortSource"
            ),
            "parquet_morsels_claimed": 10,
            "count_finalizations": 0,
            "group_count_finalizations": 1,
            "aggregate_finalizations": 1,
            "join_build_finalizations": 1,
            "join_empty_build_short_circuits": 0,
            "join_null_aware_short_circuits": 0,
            "sort_finalizations": 1,
            "topn_finalizations": 0,
        }
        validate_plan(q13_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q13"], q13_rgs)
        with self.assertRaisesRegex(ValueError, "group_count_finalizations"):
            validate_plan(
                dict(q13_ev, group_count_finalizations=0),
                ARMS["morsel_no_pushdown"],
                WORKLOADS["q13"],
                q13_rgs,
            )

        # Q16: part vs partsupp disambiguation (must not double-count `part` inside `partsupp`).
        q16_rgs = {"partsupp": 4, "part": 2, "supplier": 1}
        q16_ev = {
            "plan": (
                "MorselExec: workers=4, [Stage stage_0: [Build: NativeParquet[part] -> HashJoinBuildSink]; "
                "[Build: NativeParquet[supplier] -> HashJoinBuildSink]; "
                "NativeParquet[partsupp] -> HashJoinProbe -> HashJoinProbe -> AggregateSink; FinalizedAggregateSource]; "
                "StageSource[stage_0] -> AggregateSink; FinalizedAggregateSource -> SortSink; FinalizedSortSource"
            ),
            "parquet_morsels_claimed": 7,
            "count_finalizations": 0,
            "group_count_finalizations": 0,
            "aggregate_finalizations": 2,
            "join_build_finalizations": 2,
            "join_empty_build_short_circuits": 0,
            "join_null_aware_short_circuits": 0,
            "sort_finalizations": 1,
            "topn_finalizations": 0,
        }
        validate_plan(q16_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q16"], q16_rgs)

        # Q17 with empty-build short-circuit (e.g. SF=0.01 where filtered `part` is empty).
        q17_rgs = {"lineitem": 16, "part": 2}
        q17_ev = {
            "plan": (
                "MorselExec: workers=4, [Stage stage_0: NativeParquet[lineitem] -> AggregateSink; "
                "FinalizedAggregateSource]; [Build: NativeParquet[part] -> Filter -> HashJoinBuildSink]; "
                "[Build: StageSource[stage_0] -> HashJoinBuildSink]; "
                "NativeParquet[lineitem] -> HashJoinProbe -> HashJoinProbe -> AggregateSink; FinalizedAggregateSource"
            ),
            "parquet_morsels_claimed": 18,
            "count_finalizations": 0,
            "group_count_finalizations": 0,
            "aggregate_finalizations": 2,
            "join_build_finalizations": 1,
            "join_empty_build_short_circuits": 1,
            "join_null_aware_short_circuits": 0,
            "sort_finalizations": 0,
            "topn_finalizations": 0,
        }
        validate_plan(q17_ev, ARMS["morsel_no_pushdown"], WORKLOADS["q17"], q17_rgs)
        # Without short-circuit flag, partial claims (18 != 34) must fail under no_pushdown.
        with self.assertRaisesRegex(ValueError, "expected to claim all 34"):
            validate_plan(
                dict(q17_ev, join_empty_build_short_circuits=0),
                ARMS["morsel_no_pushdown"],
                WORKLOADS["q17"],
                q17_rgs,
            )

    def test_compare_tables_handles_decimal_and_order_semantics(self):
        oracle = pa.table(
            {
                "k": pa.array([2, 1, 2], type=pa.int64()),
                "v": pa.array(
                    [Decimal("100.00"), Decimal("20.00"), Decimal("100.00")],
                    type=pa.decimal128(15, 2),
                ),
            }
        )
        permuted = pa.table(
            {
                "k": pa.array([1, 2, 2], type=pa.int64()),
                "v": pa.array(
                    [Decimal("20.0000"), Decimal("100.0000"), Decimal("100.0000")],
                    type=pa.decimal128(18, 4),
                ),
            }
        )
        compare_tables(
            oracle, permuted, ordered=False, case_name="q6_scan", arm_name="t"
        )
        with self.assertRaises(ValueError):
            compare_tables(
                oracle, permuted, ordered=True, case_name="q6_scan", arm_name="t"
            )

        wrong_val = pa.table(
            {
                "k": pa.array([1, 2, 2], type=pa.int64()),
                "v": pa.array(
                    [Decimal("20.0000"), Decimal("100.0001"), Decimal("100.0000")],
                    type=pa.decimal128(18, 4),
                ),
            }
        )
        with self.assertRaises(ValueError):
            compare_tables(
                oracle, wrong_val, ordered=False, case_name="q6_scan", arm_name="t"
            )

        # DuckDB float64 AVG vs DataFusion Decimal128(19, 6) AVG
        duck_avg = pa.table(
            {"avg_qty": pa.array([25.575154611454693], type=pa.float64())}
        )
        df_avg = pa.table(
            {"avg_qty": pa.array([Decimal("25.575155")], type=pa.decimal128(19, 6))}
        )
        compare_tables(duck_avg, df_avg, ordered=True, case_name="q1", arm_name="t")

        # DuckDB decimal(38,0) vs DataFusion int64
        duck_sum = pa.table(
            {"cnt": pa.array([Decimal("64")], type=pa.decimal128(38, 0))}
        )
        df_sum = pa.table({"cnt": pa.array([64], type=pa.int64())})
        compare_tables(duck_sum, df_sum, ordered=True, case_name="q12", arm_name="t")

    def test_all_22_tpch_queries_loaded_and_q15_rewritten_as_cte(self):
        self.assertEqual(len(STANDARD_TPCH_QUERIES), 22)
        for qname in STANDARD_TPCH_QUERIES:
            self.assertIn(qname, WORKLOADS)
            workload = WORKLOADS[qname]
            self.assertTrue(workload.sql)
            self.assertFalse(workload.sql.endswith(";"))
            for table in workload.tables:
                self.assertIn(table, TPCH_TABLES)
                self.assertRegex(
                    workload.sql.lower(),
                    rf"\b{re.escape(table)}\b",
                    msg=f"{qname} declares unused table {table}",
                )

        # Q15 must be rewritten to a single-statement CTE with no DDL view state.
        q15_sql = WORKLOADS["q15"].sql
        self.assertNotIn("create view", q15_sql.lower())
        self.assertNotIn("drop view", q15_sql.lower())
        self.assertTrue(q15_sql.startswith("WITH revenue0"))

        # Q11 must substitute TPC-H FRACTION = 0.0001 / SF cleanly.
        q11_sf5 = render_workload_sql(WORKLOADS["q11"], 5.0)
        self.assertIn("(0.0001 / 5)", q11_sf5)
        self.assertNotIn("__TPCH_Q11_FRACTION__", q11_sf5)
        self.assertEqual(
            infer_scale_factor({"tables": {"part": {"rows": 1_000_000}}}), 5.0
        )

    def test_resolve_queries_and_arms_support_all_morsel_and_comma_lists(self):
        self.assertEqual(
            resolve_queries(["all"], ("q6",)),
            list(STANDARD_TPCH_QUERIES),
        )
        self.assertEqual(
            resolve_queries(["morsel"], ("q1",)),
            list(MORSEL_ADMITTED_QUERIES),
        )
        self.assertEqual(
            resolve_queries(["q1,q3,q6,q12", "q6_count,q6_scan", "q1_unordered"], ()),
            ["q1", "q3", "q6", "q12", "q6_count", "q6_scan", "q1_unordered"],
        )
        # Deduplication preserves first-seen order.
        self.assertEqual(
            resolve_queries(["q6,q1", "q6", "q1,q3"], ()),
            ["q6", "q1", "q3"],
        )
        with self.assertRaisesRegex(ValueError, "unknown query"):
            resolve_queries(["q99"], ())

        self.assertEqual(
            resolve_arms(["stock_default,duckdb_default"], ()),
            ("stock_default", "duckdb_default"),
        )
        with self.assertRaisesRegex(ValueError, "unknown arm"):
            resolve_arms(["not_an_arm"], ())

    def test_compare_tables_normalizes_unaliased_q18_aggregate_name(self):
        duck_q18 = pa.table(
            {
                "c_name": pa.array(["Customer#0001"]),
                "sum(l_quantity)": pa.array(
                    [Decimal("312.00")], type=pa.decimal128(38, 2)
                ),
            }
        )
        df_q18 = pa.table(
            {
                "c_name": pa.array(["Customer#0001"]),
                "sum(lineitem.l_quantity)": pa.array(
                    [Decimal("312.00")], type=pa.decimal128(25, 2)
                ),
            }
        )
        compare_tables(duck_q18, df_q18, ordered=True, case_name="q18", arm_name="t")

        wrong_col = pa.table(
            {
                "c_name": pa.array(["Customer#0001"]),
                "sum(other_col)": pa.array(
                    [Decimal("312.00")], type=pa.decimal128(25, 2)
                ),
            }
        )
        with self.assertRaisesRegex(ValueError, "column mismatch"):
            compare_tables(
                duck_q18, wrong_col, ordered=True, case_name="q18", arm_name="t"
            )

    def test_summarize_jsonl_reports_geomean_and_morsel_rejections(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "sample.jsonl"
            records = [
                {
                    "record_type": "header",
                    "host": "test-host",
                    "arch": "aarch64",
                    "kernel": "7.0",
                    "threads": 8,
                    "cache_regime": "warm",
                    "warmups": 1,
                    "repeats": 1,
                    "build_revision": "deadbeef",
                    "duckdb_version": "2.0.1",
                    "pyarrow_version": "26.0.1",
                    "morsel_rejections": {
                        "q1": "morsel_mode=required: unsupported logical operator: Sort"
                    },
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "stock_default",
                    "seconds": 0.2,
                    "exec_seconds": 0.18,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "duckdb_default",
                    "seconds": 0.1,
                    "exec_seconds": None,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "stock_default",
                    "seconds": 0.4,
                    "exec_seconds": 0.38,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "duckdb_default",
                    "seconds": 0.05,
                    "exec_seconds": None,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                # Non-standard slice with both arms must be excluded from standard-query
                # geomean and sum so q1/q6 slices are never double-counted.
                {
                    "record_type": "trial",
                    "case": "q6_count",
                    "arm": "stock_default",
                    "seconds": 9.9,
                    "exec_seconds": 9.8,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q6_count",
                    "arm": "duckdb_default",
                    "seconds": 0.01,
                    "exec_seconds": None,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                {
                    "record_type": "trial",
                    "case": "q3",
                    "arm": "morsel_no_pushdown",
                    "seconds": 0.15,
                    "exec_seconds": 0.13,
                    "output_rows": 10,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 66,
                    "morsel_decode_work_ms": 120.0,
                    "morsel_process_work_ms": 40.0,
                    "morsel_ready_wait_ms": 5.0,
                    "morsel_output_wait_ms": 0.0,
                    "morsel_pending_io_ms": 15.0,
                    "morsel_peak_ready_depth": 8,
                    "morsel_peak_output_depth": 1,
                    "morsel_pipelines": {
                        "build_0": {
                            "worker_claims": [1, 1],
                            "worker_completions": [1, 1],
                            "decode_work_ms": 10.0,
                            "process_work_ms": 5.0,
                            "ready_wait_ms": 1.0,
                            "output_wait_ms": 0.0,
                            "join_combine_work_ms": 0.5,
                            "join_finalize_work_ms": 1.5,
                            "sort_finalize_work_ms": 0.0,
                            "topn_finalize_work_ms": 0.0,
                        },
                        "topn": {
                            "worker_claims": [1, 0],
                            "worker_completions": [1, 0],
                            "decode_work_ms": 0.0,
                            "process_work_ms": 2.0,
                            "ready_wait_ms": 0.0,
                            "output_wait_ms": 0.0,
                            "join_combine_work_ms": 0.0,
                            "join_finalize_work_ms": 0.0,
                            "sort_finalize_work_ms": 0.0,
                            "topn_finalize_work_ms": 0.2,
                        },
                    },
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                summarize_jsonl(jsonl)
            out = buf.getvalue()
            # Only q1 (2.0x) and q6 (8.0x) count -> 2/22 standard queries, geomean=4.00x,
            # sum=600.0 ms vs 150.0 ms (q6_count's 9900 ms must be excluded).
            self.assertIn("2/22 standard queries", out)
            self.assertIn("geomean ratio=4.00x", out)
            self.assertIn("sum of medians: 600.0 ms vs 150.0 ms", out)
            self.assertIn("unsupported logical operator: Sort", out)
            self.assertIn("| `q3` | `morsel_no_pushdown` | `build_0` |", out)
            self.assertIn("0.5/1.5", out)
            self.assertIn("| `q3` | `morsel_no_pushdown` | `topn` |", out)

    def test_summarize_jsonl_reports_3way_scorecard_and_morsel_geomeans(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "three_way.jsonl"
            records = [
                {
                    "record_type": "header",
                    "host": "test-host",
                    "arch": "aarch64",
                    "kernel": "7.0",
                    "threads": 8,
                    "cache_regime": "warm",
                    "warmups": 1,
                    "repeats": 1,
                    "build_revision": "deadbeef",
                    "duckdb_version": "2.0.1",
                    "pyarrow_version": "26.0.1",
                    "morsel_rejections": {},
                },
                # q1: stock=200ms, morsel_no_pd=100ms, morsel_pd=80ms (best=80), duck=100ms
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "stock_default",
                    "seconds": 0.2,
                    "exec_seconds": 0.19,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "morsel_no_pushdown",
                    "seconds": 0.1,
                    "exec_seconds": 0.09,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "morsel_pushdown",
                    "seconds": 0.08,
                    "exec_seconds": 0.07,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "duckdb_default",
                    "seconds": 0.1,
                    "exec_seconds": None,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                # q6: stock=800ms, morsel_no_pd=400ms (best=400), morsel_pd=500ms, duck=200ms
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "stock_default",
                    "seconds": 0.8,
                    "exec_seconds": 0.78,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "morsel_no_pushdown",
                    "seconds": 0.4,
                    "exec_seconds": 0.39,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "morsel_pushdown",
                    "seconds": 0.5,
                    "exec_seconds": 0.49,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "duckdb_default",
                    "seconds": 0.2,
                    "exec_seconds": None,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                summarize_jsonl(jsonl)
            out = buf.getvalue()
            self.assertIn("Best Morsel ms (arm)", out)
            self.assertIn("80.0 (`morsel_pushdown`)", out)
            self.assertIn("400.0 (`morsel_no_pushdown`)", out)
            # GeoMean(2/22): stock=400.0, morsel_no_pd=200.0, morsel_pd=200.0, best=sqrt(80*400)=178.9, duck=141.4
            self.assertIn("**GeoMean (2/22)**", out)
            self.assertIn("**Sum (2/22)**", out)
            self.assertIn(
                "`morsel_no_pushdown`: 200.0 ms (0.50x vs `stock_default`", out
            )
            self.assertIn("`morsel_pushdown`: 200.0 ms (0.50x vs `stock_default`", out)

    def test_require_warm_cache_rejects_partial_residency(self):
        with patch("harness.cache_pages", return_value={"resident": 1, "total": 2}):
            with self.assertRaisesRegex(ValueError, "cannot verify warm"):
                require_warm_cache([])

    def test_require_cold_cache_rejects_resident_pages(self):
        with patch("harness.cache_pages", return_value={"resident": 1, "total": 2}):
            with self.assertRaisesRegex(ValueError, "cannot verify cold"):
                require_cold_cache([])
        with patch("harness.cache_pages", return_value={"resident": 0, "total": 2}):
            self.assertEqual(require_cold_cache([]), {"resident": 0, "total": 2})

    @unittest.skipUnless(
        sys.platform == "linux",
        "cold-cache eviction via posix_fadvise/mincore requires Linux",
    )
    def test_evict_files_and_require_cold_cache_on_disk(self):
        disk_parent = _find_disk_temp_parent()
        if disk_parent is None:
            self.skipTest("no non-tmpfs writable directory available")
        with tempfile.TemporaryDirectory(
            dir=disk_parent, prefix="morsel_tpch_cold_"
        ) as tmp:
            sample = Path(tmp) / "page_cache_probe.bin"
            sample.write_bytes(b"a" * (256 * 1024))
            warm_files([sample])
            warm_pages = require_warm_cache([sample])
            self.assertGreater(warm_pages["total"], 0)
            self.assertEqual(warm_pages["resident"], warm_pages["total"])

            evict_files([sample])
            cold_pages = require_cold_cache([sample])
            self.assertEqual(cold_pages, {"resident": 0, "total": warm_pages["total"]})

    @unittest.skipUnless(
        sys.platform == "linux",
        "cold-cache duckdb-profile verification requires Linux",
    )
    def test_sf001_duckdb_profile_cold_cache(self):
        disk_parent = _find_disk_temp_parent()
        if disk_parent is None:
            self.skipTest("no non-tmpfs writable directory available")
        with tempfile.TemporaryDirectory(
            dir=disk_parent, prefix="morsel_tpch_dprof_cold_"
        ) as tmp:
            data_dir = Path(tmp) / "tpch sf001 cold"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "duckdb-profile",
                    str(data_dir),
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    "cold",
                    "--warmups",
                    "0",
                    "--repeats",
                    "1",
                    "--queries",
                    "q6",
                ],
                text=True,
                timeout=120,
            )
            report = json.loads(out)
            self.assertEqual(report["cache_regime"], "cold")
            self.assertEqual(report["queries"]["q6"]["output_rows"], 1)
            self.assertIn(
                "TABLE_SCAN", report["queries"]["q6"]["operator_timing_ms_median"]
            )

    def test_sf001_duckdb_profile_reports_operator_timings(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 dprof"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            cache_mode = "warm" if sys.platform == "linux" else "none"
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "duckdb-profile",
                    str(data_dir),
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    cache_mode,
                    "--warmups",
                    "0",
                    "--repeats",
                    "2",
                    "--queries",
                    "q6",
                    "q1_unordered",
                ],
                text=True,
                timeout=120,
            )
            report = json.loads(out)
            self.assertEqual(
                report["methodology"]["isolation"], "fresh_process_and_connection"
            )
            self.assertEqual(report["methodology"]["aggregation"], "median")
            self.assertEqual(set(report["queries"].keys()), {"q6", "q1_unordered"})
            self.assertEqual(report["queries"]["q6"]["output_rows"], 1)
            self.assertEqual(report["queries"]["q1_unordered"]["output_rows"], 4)
            self.assertIn(
                "TABLE_SCAN", report["queries"]["q6"]["operator_timing_ms_median"]
            )
            self.assertIn(
                "HASH_GROUP_BY",
                report["queries"]["q1_unordered"]["operator_timing_ms_median"],
            )
            self.assertGreater(report["queries"]["q6"]["total_operator_ms_median"], 0.0)
            self.assertGreater(
                report["queries"]["q1_unordered"]["total_operator_ms_median"], 0.0
            )

            md = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "duckdb-profile",
                    str(data_dir),
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    cache_mode,
                    "--warmups",
                    "0",
                    "--repeats",
                    "1",
                    "--queries",
                    "q6",
                    "--format",
                    "markdown",
                ],
                text=True,
                timeout=120,
            )
            self.assertIn("`q6`", md)
            self.assertIn("`TABLE_SCAN`", md)

    @unittest.skipUnless(
        os.getenv("MORSEL_TPCH_RUNNER") and os.getenv("MORSEL_BENCH_REVISION"),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION for the end-to-end SF0.01 smoke test",
    )
    def test_sf001_verify_parity_and_morsel_plan_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "verify",
                    str(data_dir),
                    "--runner",
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                ],
                text=True,
                timeout=180,
            )
            report = json.loads(out)
            self.assertEqual(report["scale_factor"], 0.01)
            self.assertEqual(
                {k: v["rows"] for k, v in report["verified"].items()},
                EXPECTED_SF001_QUERY_ROWS,
            )
            expected_rejected = set(STANDARD_TPCH_QUERIES) - set(
                MORSEL_ADMITTED_QUERIES
            )
            self.assertEqual(len(expected_rejected), 0)
            self.assertEqual(report["morsel_rejections"], {})
            self.assertEqual(len(MORSEL_ADMITTED_QUERIES), 25)

            morsel_ev = {
                (e["case"], e["arm"]): e
                for e in report["evidence"]
                if e["mode"] == "required"
            }
            for qname in MORSEL_ADMITTED_QUERIES:
                for arm_name in (
                    "morsel_no_pushdown",
                    "morsel_pruning",
                    "morsel_pushdown",
                ):
                    self.assertIn((qname, arm_name), morsel_ev)
            self.assertEqual(
                morsel_ev[("q1", "morsel_no_pushdown")]["aggregate_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q1", "morsel_no_pushdown")]["sort_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q2", "morsel_no_pushdown")]["topn_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q3", "morsel_no_pushdown")]["parquet_morsels_claimed"], 26
            )
            self.assertEqual(
                morsel_ev[("q3", "morsel_no_pushdown")]["join_build_finalizations"], 2
            )
            self.assertEqual(
                morsel_ev[("q3", "morsel_no_pushdown")]["topn_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q6", "morsel_no_pushdown")]["aggregate_finalizations"],
                1,
            )
            self.assertEqual(
                morsel_ev[("q12", "morsel_no_pushdown")]["parquet_morsels_claimed"], 24
            )
            self.assertEqual(
                morsel_ev[("q12", "morsel_no_pushdown")]["join_build_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q12", "morsel_no_pushdown")]["sort_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q13", "morsel_no_pushdown")]["group_count_finalizations"], 1
            )
            self.assertEqual(
                morsel_ev[("q15", "morsel_no_pushdown")]["aggregate_finalizations"], 2
            )
            self.assertEqual(
                morsel_ev[("q21", "morsel_no_pushdown")]["parquet_morsels_claimed"], 58
            )
            self.assertEqual(
                morsel_ev[("q22", "morsel_no_pushdown")]["aggregate_finalizations"], 2
            )
            for join_q in ("q14", "q19"):
                self.assertEqual(
                    morsel_ev[(join_q, "morsel_no_pushdown")][
                        "parquet_morsels_claimed"
                    ],
                    18,
                )
                self.assertEqual(
                    morsel_ev[(join_q, "morsel_no_pushdown")][
                        "aggregate_finalizations"
                    ],
                    1,
                )
                self.assertEqual(
                    morsel_ev[(join_q, "morsel_no_pushdown")][
                        "join_build_finalizations"
                    ],
                    1,
                )
                self.assertIn(
                    "HashJoinProbe", morsel_ev[(join_q, "morsel_no_pushdown")]["plan"]
                )
            self.assertEqual(
                morsel_ev[("q1_unordered", "morsel_pushdown")][
                    "aggregate_finalizations"
                ],
                1,
            )
            self.assertEqual(
                morsel_ev[("q6_count", "morsel_no_pushdown")][
                    "parquet_morsels_claimed"
                ],
                16,
            )
            self.assertEqual(
                morsel_ev[("q6_count", "morsel_no_pushdown")]["count_finalizations"],
                1,
            )
            self.assertEqual(
                morsel_ev[("q6_scan", "morsel_no_pushdown")]["parquet_morsels_claimed"],
                16,
            )
            self.assertEqual(
                morsel_ev[("q6_scan", "morsel_no_pushdown")]["count_finalizations"],
                0,
            )

    @unittest.skipUnless(
        sys.platform == "linux"
        and os.getenv("MORSEL_TPCH_RUNNER")
        and os.getenv("MORSEL_BENCH_REVISION"),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION for the Linux bench smoke test",
    )
    def test_sf001_bench_smoke_with_warm_cache_and_summarize(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 bench"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "bench",
                    str(data_dir),
                    "--runner",
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "--revision",
                    os.environ["MORSEL_BENCH_REVISION"],
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    "warm",
                    "--warmups",
                    "0",
                    "--repeats",
                    "2",
                    "--queries",
                    "q2",
                    "q1",
                    "q3",
                    "q6",
                    "q12",
                    "q6_count",
                    "q6_scan",
                    "--roadmap-arms",
                    "stock_default",
                    "duckdb_default",
                    "--morsel-arms",
                    "stock_no_pushdown",
                    "stock_pushdown_no_repartition",
                    "morsel_no_pushdown",
                    "duckdb_default",
                ],
                text=True,
                timeout=180,
            )
            jsonl_path = Path(tmp) / "smoke.jsonl"
            jsonl_path.write_text(out)
            records = [json.loads(line) for line in out.splitlines()]
            header, trials = records[0], records[1:]
            self.assertEqual(header["record_type"], "header")
            self.assertEqual(header["cache_regime"], "warm")
            self.assertEqual(header["morsel_rejections"], {})
            # 4 arms * 2 reps for all 7 Morsel-admitted queries (q2, q1, q3, q6, q12, q6_count, q6_scan) = 56
            self.assertEqual(len(trials), 56)
            for trial in trials:
                self.assertGreater(trial["seconds"], 0)
                if sys.platform == "linux" and sys.maxsize > 2**32:
                    self.assertIsNotNone(trial["exec_cpu_seconds"])
                    self.assertGreater(trial["exec_cpu_seconds"], 0)
                if trial["engine"] == "datafusion":
                    self.assertIsInstance(trial["operator_compute_ms"], dict)
                    self.assertGreater(len(trial["operator_compute_ms"]), 0)
                else:
                    self.assertIsNone(trial["operator_compute_ms"])
                before = trial["cache_pages_before"]
                after = trial["cache_pages_after"]
                self.assertGreater(before["total"], 0)
                self.assertEqual(before["resident"], before["total"])
                self.assertEqual(after["resident"], after["total"])
                morsel_metric_fields = (
                    "morsel_decode_work_ms",
                    "morsel_process_work_ms",
                    "morsel_ready_wait_ms",
                    "morsel_output_wait_ms",
                    "morsel_pending_io_ms",
                    "morsel_join_combine_work_ms",
                    "morsel_join_finalize_work_ms",
                    "morsel_sort_finalize_work_ms",
                    "morsel_topn_finalize_work_ms",
                    "morsel_peak_ready_depth",
                    "morsel_peak_output_depth",
                )
                if trial["mode"] == "required":
                    for field in morsel_metric_fields:
                        self.assertIsNotNone(trial[field], msg=field)
                        self.assertGreaterEqual(trial[field], 0, msg=field)
                    self.assertEqual(len(trial["worker_claims"]), 2)
                    pipelines = trial["morsel_pipelines"]
                    self.assertIsInstance(pipelines, dict)
                    self.assertGreater(len(pipelines), 0)
                    all_pipe_claims = sum(
                        sum(p["worker_claims"]) for p in pipelines.values()
                    )
                    if trial["case"] in (
                        "q1",
                        "q3",
                        "q6",
                        "q12",
                        "q6_count",
                        "q6_scan",
                    ):
                        parquet_pipe_claims = sum(
                            sum(p["worker_claims"])
                            for name, p in pipelines.items()
                            if name not in ("sort", "topn")
                        )
                        self.assertEqual(
                            parquet_pipe_claims, trial["parquet_morsels_claimed"]
                        )
                    else:
                        # Multi-stage queries (e.g. q2) also include StageSource claims.
                        self.assertGreaterEqual(
                            all_pipe_claims, trial["parquet_morsels_claimed"]
                        )
                    self.assertEqual(all_pipe_claims, sum(trial["worker_claims"]))
                    self.assertEqual(
                        sum(trial["worker_completions"]),
                        sum(trial["worker_claims"]),
                    )
                    if trial["case"] == "q1":
                        self.assertEqual(set(pipelines.keys()), {"main", "sort"})
                    elif trial["case"] == "q3":
                        self.assertEqual(
                            set(pipelines.keys()),
                            {"build_build", "build", "probe", "topn"},
                        )
                    elif trial["case"] == "q12":
                        self.assertEqual(
                            set(pipelines.keys()), {"build", "probe", "sort"}
                        )
                else:
                    for field in morsel_metric_fields:
                        self.assertIsNone(trial[field], msg=field)
                    self.assertIsNone(trial["worker_claims"])
                    self.assertIsNone(trial["worker_completions"])
                    self.assertIsNone(trial["morsel_pipelines"])

            # Verify alternating arm order on q6_count between rep 1 and rep 2.
            rep1_arms = [
                t["arm"] for t in trials if t["case"] == "q6_count" and t["rep"] == 1
            ]
            rep2_arms = [
                t["arm"] for t in trials if t["case"] == "q6_count" and t["rep"] == 2
            ]
            self.assertEqual(
                rep1_arms,
                [
                    "stock_no_pushdown",
                    "stock_pushdown_no_repartition",
                    "morsel_no_pushdown",
                    "duckdb_default",
                ],
            )
            self.assertEqual(rep2_arms, list(reversed(rep1_arms)))

            summary = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "summarize",
                    str(jsonl_path),
                ],
                text=True,
                timeout=30,
            )
            for expected_token in (
                "`q1`",
                "`q3`",
                "`q6`",
                "`q12`",
                "`q6_count`",
                "`q6_scan`",
                "`stock_no_pushdown`",
                "`stock_pushdown_no_repartition`",
                "`morsel_no_pushdown`",
                "`duckdb_default`",
                "Decode work ms",
                "Process work ms",
                "Pipeline",
            ):
                self.assertIn(expected_token, summary)

    @unittest.skipUnless(
        os.getenv("MORSEL_TPCH_RUNNER") and os.getenv("MORSEL_BENCH_REVISION"),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION for the MORSEL_METRICS=0 test",
    )
    def test_sf001_morsel_metrics_disabled_emits_null_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 metrics off"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            env = dict(os.environ, MORSEL_METRICS="0")
            out = subprocess.check_output(
                [
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "measure",
                    "required",
                    "no_pushdown",
                    "2",
                    str(data_dir),
                    "lineitem",
                    WORKLOADS["q6"].sql,
                ],
                text=True,
                env=env,
                timeout=60,
            )
            sample = json.loads(out)
            self.assertEqual(sample["mode"], "required")
            self.assertEqual(sample["parquet_morsels_claimed"], 16)
            self.assertEqual(sample["aggregate_finalizations"], 1)
            self.assertIsInstance(sample["operator_compute_ms"], dict)
            self.assertGreater(len(sample["operator_compute_ms"]), 0)
            if sys.platform == "linux" and sys.maxsize > 2**32:
                self.assertIsNotNone(sample["exec_cpu_seconds"])
                self.assertGreater(sample["exec_cpu_seconds"], 0)
            for field in (
                "worker_claims",
                "worker_completions",
                "morsel_decode_work_ms",
                "morsel_process_work_ms",
                "morsel_ready_wait_ms",
                "morsel_output_wait_ms",
                "morsel_pending_io_ms",
                "morsel_join_combine_work_ms",
                "morsel_join_finalize_work_ms",
                "morsel_sort_finalize_work_ms",
                "morsel_topn_finalize_work_ms",
                "morsel_peak_ready_depth",
                "morsel_peak_output_depth",
                "morsel_pipelines",
            ):
                self.assertIsNone(sample[field], msg=field)

    @unittest.skipUnless(
        sys.platform == "linux"
        and os.getenv("MORSEL_TPCH_RUNNER")
        and os.getenv("MORSEL_BENCH_REVISION"),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION for the Linux cold-cache bench smoke test",
    )
    def test_sf001_bench_cold_cache_smoke(self):
        disk_parent = _find_disk_temp_parent()
        if disk_parent is None:
            self.skipTest("no non-tmpfs writable directory available")
        with tempfile.TemporaryDirectory(
            dir=disk_parent, prefix="morsel_tpch_bench_cold_"
        ) as tmp:
            data_dir = Path(tmp) / "tpch sf001 bench cold"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "bench",
                    str(data_dir),
                    "--runner",
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "--revision",
                    os.environ["MORSEL_BENCH_REVISION"],
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    "cold",
                    "--warmups",
                    "0",
                    "--repeats",
                    "1",
                    "--queries",
                    "q6",
                    "--morsel-arms",
                    "morsel_no_pushdown",
                    "duckdb_default",
                ],
                text=True,
                timeout=120,
            )
            records = [json.loads(line) for line in out.splitlines()]
            header, trials = records[0], records[1:]
            self.assertEqual(header["cache_regime"], "cold")
            self.assertEqual(len(trials), 2)
            for trial in trials:
                before = trial["cache_pages_before"]
                after = trial["cache_pages_after"]
                self.assertGreater(before["total"], 0)
                self.assertEqual(before["resident"], 0)
                self.assertGreater(after["resident"], 0)

    @unittest.skipUnless(
        os.getenv("MORSEL_TPCH_RUNNER") and os.getenv("MORSEL_BENCH_REVISION"),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION for the spill/pushdown runner test",
    )
    def test_sf001_runner_memory_limit_spill_and_dynamic_filter_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 spill"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            runner = os.environ["MORSEL_TPCH_RUNNER"]
            # Check dynamic join filter metrics on Q3 under pushdown.
            q3 = WORKLOADS["q3"]
            q3_out = subprocess.check_output(
                [
                    runner,
                    "measure",
                    "required",
                    "pushdown",
                    "2",
                    str(data_dir),
                    ",".join(q3.tables),
                    q3.sql,
                ],
                text=True,
                timeout=60,
            )
            q3_report = json.loads(q3_out)
            self.assertIsNone(q3_report["memory_limit_bytes"])
            self.assertEqual(q3_report["spill_count"], 0)
            self.assertEqual(q3_report["spilled_bytes"], 0)
            self.assertEqual(q3_report["spilled_rows"], 0)
            self.assertGreater(q3_report["join_dynamic_filters_pushed"], 0)
            self.assertGreaterEqual(q3_report["adaptive_row_filter_rgs"], 0)
            self.assertGreaterEqual(q3_report["adaptive_bulk_decode_rgs"], 0)
            self.assertGreaterEqual(q3_report["adaptive_fast_path_bulk_rgs"], 0)
            self.assertGreaterEqual(q3_report["adaptive_mode_switches"], 0)
            self.assertGreater(
                q3_report["adaptive_row_filter_rgs"]
                + q3_report["adaptive_bulk_decode_rgs"],
                0,
            )

            # Check bounded-memory spill execution and metrics via MORSEL_MEMORY_LIMIT_BYTES.
            q18 = WORKLOADS["q18"]
            env = dict(os.environ, MORSEL_MEMORY_LIMIT_BYTES=str(512 * 1024))
            q18_out = subprocess.check_output(
                [
                    runner,
                    "measure",
                    "required",
                    "pushdown",
                    "2",
                    str(data_dir),
                    ",".join(q18.tables),
                    q18.sql,
                ],
                text=True,
                env=env,
                timeout=60,
            )
            q18_report = json.loads(q18_out)
            self.assertEqual(q18_report["memory_limit_bytes"], 512 * 1024)
            self.assertEqual(
                q18_report["output_rows"], EXPECTED_SF001_QUERY_ROWS["q18"]
            )
            self.assertGreater(q18_report["spill_count"], 0)
            self.assertGreater(q18_report["spilled_bytes"], 0)
            self.assertGreater(q18_report["spilled_rows"], 0)

    def test_render_clickhouse_sql_preserves_q6_exact_decimal_semantics(self):
        self.assertIn("clickhouse_default", ARMS)
        self.assertEqual(ARMS["clickhouse_default"].engine, "clickhouse")
        self.assertEqual(
            resolve_arms(["stock_default,clickhouse_default"], ()),
            ("stock_default", "clickhouse_default"),
        )
        q6_sql = render_clickhouse_sql(WORKLOADS["q6"].sql)
        self.assertIn(
            "CAST('0.06' AS DECIMAL(15, 2)) - CAST('0.01' AS DECIMAL(15, 2))", q6_sql
        )
        self.assertIn(
            "CAST('0.06' AS DECIMAL(15, 2)) + CAST('0.01' AS DECIMAL(15, 2))", q6_sql
        )
        for qname in STANDARD_TPCH_QUERIES:
            if qname == "q6":
                continue
            rendered = render_workload_sql(WORKLOADS[qname], 5.0)
            self.assertEqual(render_clickhouse_sql(rendered), rendered, msg=qname)

    def test_clickhouse_cmd_prefix_and_stderr_parsing(self):
        self.assertEqual(
            clickhouse_cmd_prefix(Path("/usr/bin/clickhouse-local")),
            ["/usr/bin/clickhouse-local"],
        )
        self.assertEqual(
            clickhouse_cmd_prefix(Path("/opt/clickhouse/clickhouse")),
            ["/opt/clickhouse/clickhouse", "local"],
        )
        stderr_sample = "\n".join(
            [
                "0.008",
                "0.002",
                "2026.11.29 04:57:19 [ 0 ] UserTimeMicroseconds: 3360 (increment)",
                "2026.11.29 04:57:19 [ 0 ] SystemTimeMicroseconds: 1136 (increment)",
                "2026.11.29 04:57:19 [ 0 ] ParquetPrefetcherReadBytes: 8782 (increment)",
                "2026.11.29 04:57:19 [ 0 ] ParquetReadRowGroups: 2 (increment)",
                "0.154",
            ]
        )
        seconds, events = _parse_clickhouse_stderr(stderr_sample, expected_statements=3)
        self.assertAlmostEqual(seconds, 0.154)
        self.assertEqual(events["UserTimeMicroseconds"], 3360)
        self.assertEqual(events["SystemTimeMicroseconds"], 1136)
        self.assertEqual(events["ParquetPrefetcherReadBytes"], 8782)
        self.assertEqual(events["ParquetReadRowGroups"], 2)
        with self.assertRaisesRegex(RuntimeError, "expected at least 4"):
            _parse_clickhouse_stderr(stderr_sample, expected_statements=4)

    def test_clickhouse_runner_uses_fresh_isolated_path_per_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_bin = Path(tmp) / "clickhouse"
            fake_bin.write_text("#!/bin/sh\n")
            fake_bin.chmod(0o755)
            data_dir = Path(tmp) / "tpch"
            data_dir.mkdir()

            sample_table = pa.table({"revenue": pa.array([Decimal("42.00")])})
            sink = pa.BufferOutputStream()
            with pa_ipc.new_stream(sink, sample_table.schema) as writer:
                writer.write_table(sample_table)
            arrow_bytes = sink.getvalue().to_pybytes()

            seen_paths: list[Path] = []
            fail_next = False

            def fake_run(
                cmd, stdout=None, stderr=None, text=False, timeout=None, check=False
            ):
                if "--version-clean" in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout="26.11.1.2942\n", stderr=""
                    )
                self.assertIn("--path", cmd)
                path_idx = cmd.index("--path")
                ch_path = Path(cmd[path_idx + 1])
                self.assertTrue(ch_path.is_dir(), msg=f"--path dir missing: {ch_path}")
                self.assertEqual(
                    list(ch_path.iterdir()),
                    [],
                    msg=f"--path dir must be empty on start: {ch_path}",
                )
                # Simulate ClickHouse writing view metadata into --path.
                (ch_path / "metadata").mkdir()
                (ch_path / "metadata" / "lineitem.sql").write_text("CREATE VIEW ...")
                seen_paths.append(ch_path)

                if fail_next:
                    return subprocess.CompletedProcess(
                        cmd, 1, stdout=b"", stderr=b"simulated failure"
                    )
                if any(arg.startswith("EXPLAIN ") for arg in cmd):
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=b"ReadFromFile\n", stderr=b""
                    )
                if "--time" in cmd:
                    ch_stderr = (
                        b"0.008\n"
                        b"2026.11.29 05:00:00 [ 0 ] UserTimeMicroseconds: 1200 (increment)\n"
                        b"2026.11.29 05:00:00 [ 0 ] SystemTimeMicroseconds: 300 (increment)\n"
                        b"2026.11.29 05:00:00 [ 0 ] ParquetPrefetcherReadBytes: 4096 (increment)\n"
                        b"2026.11.29 05:00:00 [ 0 ] ParquetReadRowGroups: 1 (increment)\n"
                        b"0.025\n"
                    )
                    return subprocess.CompletedProcess(
                        cmd, 0, stdout=arrow_bytes, stderr=ch_stderr
                    )
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=arrow_bytes, stderr=b""
                )

            runner = ClickHouseRunner(fake_bin, data_dir, threads=8, timeout=30)
            workload = WORKLOADS["q6"]
            with patch("harness.subprocess.run", side_effect=fake_run):
                tbl = runner.query(workload)
                self.assertEqual(tbl.num_rows, 1)
                plan = runner.plan(workload)
                self.assertEqual(plan, "ReadFromFile")
                sample = runner.measure(workload)
                self.assertAlmostEqual(sample["seconds"], 0.025)
                self.assertEqual(sample["output_rows"], 1)
                self.assertEqual(sample["clickhouse_version"], "26.11.1.2942")
                # Repeat query() to confirm distinct --path on consecutive calls.
                runner.query(workload)
                # Confirm --path directory is still cleaned up on non-zero returncode.
                fail_next = True
                with self.assertRaisesRegex(RuntimeError, "simulated failure"):
                    runner.query(workload)

            self.assertEqual(len(seen_paths), 5)
            self.assertEqual(len(set(seen_paths)), 5)
            for ch_path in seen_paths:
                self.assertFalse(
                    ch_path.exists(),
                    msg=f"temporary --path dir was not cleaned up: {ch_path}",
                )

    def test_summarize_jsonl_reports_4way_scorecard_with_clickhouse(self):
        with tempfile.TemporaryDirectory() as tmp:
            jsonl = Path(tmp) / "four_way.jsonl"
            records = [
                {
                    "record_type": "header",
                    "host": "test-host",
                    "arch": "aarch64",
                    "kernel": "7.0",
                    "threads": 8,
                    "cache_regime": "warm",
                    "warmups": 1,
                    "repeats": 1,
                    "build_revision": "deadbeef",
                    "duckdb_version": "2.0.1",
                    "clickhouse_version": "26.11.1.833",
                    "pyarrow_version": "26.0.1",
                    "morsel_rejections": {},
                },
                # q1: stock=200ms, morsel=80ms, duck=100ms, clickhouse=160ms
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "stock_default",
                    "seconds": 0.2,
                    "exec_seconds": 0.19,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "morsel_pushdown",
                    "seconds": 0.08,
                    "exec_seconds": 0.07,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "duckdb_default",
                    "seconds": 0.1,
                    "exec_seconds": None,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                {
                    "record_type": "trial",
                    "case": "q1",
                    "arm": "clickhouse_default",
                    "seconds": 0.16,
                    "exec_seconds": None,
                    "output_rows": 4,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                # q6: stock=800ms, morsel=200ms, duck=200ms, clickhouse=400ms
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "stock_default",
                    "seconds": 0.8,
                    "exec_seconds": 0.78,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 0,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "morsel_pushdown",
                    "seconds": 0.2,
                    "exec_seconds": 0.19,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": 16,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "duckdb_default",
                    "seconds": 0.2,
                    "exec_seconds": None,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
                {
                    "record_type": "trial",
                    "case": "q6",
                    "arm": "clickhouse_default",
                    "seconds": 0.4,
                    "exec_seconds": None,
                    "output_rows": 1,
                    "output_batches": 1,
                    "parquet_morsels_claimed": None,
                },
            ]
            jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n")
            buf = io.StringIO()
            with redirect_stdout(buf):
                summarize_jsonl(jsonl)
            out = buf.getvalue()
            self.assertIn("ClickHouse: 26.11.1.833", out)
            self.assertIn("`clickhouse_default` ms", out)
            self.assertIn("Best Morsel / ClickHouse", out)
            self.assertIn("0.50x vs `clickhouse_default`", out)
            self.assertIn("`clickhouse_default`: 253.0 ms", out)

    @unittest.skipUnless(
        os.getenv("MORSEL_TPCH_RUNNER")
        and os.getenv("MORSEL_BENCH_REVISION")
        and _has_clickhouse(),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION with clickhouse available for 22/22 ClickHouse parity",
    )
    def test_sf001_clickhouse_parity_all_22_queries(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 clickhouse"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "verify",
                    str(data_dir),
                    "--runner",
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--queries",
                    "all",
                    "--morsel-arms",
                    "stock_default",
                    "morsel_pushdown",
                    "duckdb_default",
                    "clickhouse_default",
                ],
                text=True,
                timeout=240,
            )
            report = json.loads(out)
            self.assertEqual(report["scale_factor"], 0.01)
            self.assertTrue(report.get("clickhouse_version"))
            self.assertEqual(set(report["verified"].keys()), set(STANDARD_TPCH_QUERIES))
            for qname in STANDARD_TPCH_QUERIES:
                self.assertEqual(
                    report["verified"][qname]["rows"],
                    EXPECTED_SF001_QUERY_ROWS[qname],
                    msg=qname,
                )
                self.assertEqual(
                    report["verified"][qname]["arms"],
                    [
                        "stock_default",
                        "morsel_pushdown",
                        "duckdb_default",
                        "clickhouse_default",
                    ],
                    msg=qname,
                )
            ch_ev = {
                e["case"]: e
                for e in report["evidence"]
                if e["arm"] == "clickhouse_default"
            }
            self.assertEqual(set(ch_ev.keys()), set(STANDARD_TPCH_QUERIES))
            for qname, ev in ch_ev.items():
                self.assertEqual(ev["engine"], "clickhouse", msg=qname)
                self.assertTrue(ev["plan"], msg=qname)
                self.assertGreater(ev["bytes_scanned"], 0, msg=qname)

    @unittest.skipUnless(
        sys.platform == "linux"
        and os.getenv("MORSEL_TPCH_RUNNER")
        and os.getenv("MORSEL_BENCH_REVISION")
        and _has_clickhouse(),
        "set MORSEL_TPCH_RUNNER and MORSEL_BENCH_REVISION on Linux with clickhouse for 4-way warm-cache bench smoke",
    )
    def test_sf001_bench_clickhouse_warm_cache_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "tpch sf001 ch bench"
            generate(data_dir, sf=0.01, row_group_size=131_072)
            out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "bench",
                    str(data_dir),
                    "--runner",
                    os.environ["MORSEL_TPCH_RUNNER"],
                    "--revision",
                    os.environ["MORSEL_BENCH_REVISION"],
                    "--threads",
                    "2",
                    "--timeout",
                    "60",
                    "--cache",
                    "warm",
                    "--warmups",
                    "0",
                    "--repeats",
                    "2",
                    "--queries",
                    "q1",
                    "q6",
                    "q15",
                    "--morsel-arms",
                    "stock_default",
                    "morsel_pushdown",
                    "duckdb_default",
                    "clickhouse_default",
                ],
                text=True,
                timeout=180,
            )
            jsonl_path = Path(tmp) / "four_way_smoke.jsonl"
            jsonl_path.write_text(out)
            records = [json.loads(line) for line in out.splitlines()]
            header, trials = records[0], records[1:]
            self.assertTrue(header["clickhouse_version"])
            # 3 queries * 4 arms * 2 repeats = 24 trials
            self.assertEqual(len(trials), 24)
            ch_trials = [t for t in trials if t["arm"] == "clickhouse_default"]
            self.assertEqual(len(ch_trials), 6)
            for trial in ch_trials:
                self.assertEqual(trial["engine"], "clickhouse")
                self.assertGreater(trial["seconds"], 0)
                self.assertGreater(trial["exec_cpu_seconds"], 0)
                self.assertGreater(trial["bytes_scanned"], 0)
                self.assertGreater(trial["clickhouse_parquet_row_groups"], 0)
                self.assertIsNone(trial["operator_compute_ms"])
                self.assertIsNone(trial["morsel_pipelines"])
                self.assertEqual(
                    trial["cache_pages_before"]["resident"],
                    trial["cache_pages_before"]["total"],
                )
                self.assertEqual(
                    trial["cache_pages_after"]["resident"],
                    trial["cache_pages_after"]["total"],
                )
            summary = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).with_name("harness.py")),
                    "summarize",
                    str(jsonl_path),
                ],
                text=True,
                timeout=30,
            )
            self.assertIn("`clickhouse_default` ms", summary)
            self.assertIn("Best Morsel / ClickHouse", summary)
            self.assertIn(f"ClickHouse: {header['clickhouse_version']}", summary)

    def test_default_generate_chunks_and_chunked_sf001_exact_parity(self):
        self.assertEqual(_default_generate_chunks(0.01), 1)
        self.assertEqual(_default_generate_chunks(1.0), 1)
        self.assertEqual(_default_generate_chunks(5.0), 1)
        self.assertEqual(_default_generate_chunks(10.0), 2)
        self.assertEqual(_default_generate_chunks(20.0), 4)
        self.assertEqual(_default_generate_chunks(30.0), 8)

        with tempfile.TemporaryDirectory() as tmp:
            for bad_chunks in (0, 3, 5, 6):
                with self.assertRaises(ValueError, msg=f"chunks={bad_chunks}"):
                    generate(
                        Path(tmp) / f"bad_c{bad_chunks}",
                        sf=0.01,
                        row_group_size=1000,
                        chunks=bad_chunks,
                    )
            single = Path(tmp) / "sf001_c1"
            chunked_a = Path(tmp) / "sf001_c4_a"
            chunked_b = Path(tmp) / "sf001_c4_b"
            generate(single, sf=0.01, row_group_size=1000, chunks=1)
            generate(chunked_a, sf=0.01, row_group_size=1000, chunks=4)
            generate(chunked_b, sf=0.01, row_group_size=1000, chunks=4)

            sum_single = dataset_summary(single)
            sum_chunked = dataset_summary(chunked_a)
            self.assertEqual(sum_single["total_rows"], sum_chunked["total_rows"])
            self.assertEqual(sum_single["total_files"], sum_chunked["total_files"])

            for table, (pk_cols, expected_nfiles) in TPCH_TABLES.items():
                files_a = table_files(chunked_a, table)
                files_b = table_files(chunked_b, table)
                self.assertEqual(len(files_a), expected_nfiles, msg=table)
                self.assertEqual([f.name for f in files_a], [f.name for f in files_b])
                for fa, fb in zip(files_a, files_b):
                    self.assertEqual(fa.read_bytes(), fb.read_bytes(), msg=table)

                tbl_single = pa.concat_tables(
                    [pq.read_table(f) for f in table_files(single, table)]
                )
                tbl_chunked = pa.concat_tables([pq.read_table(f) for f in files_a])
                self.assertTrue(tbl_single.equals(tbl_chunked), msg=table)

                # Verify strict primary-key monotonicity across all chunked shards.
                pk_names = [c.strip() for c in pk_cols.split(",")]
                prev_key = None
                for part in files_a:
                    pk_tbl = pq.read_table(part, columns=pk_names)
                    keys = list(zip(*(pk_tbl.column(c).to_pylist() for c in pk_names)))
                    self.assertTrue(keys, msg=table)
                    if prev_key is not None:
                        self.assertLess(prev_key, keys[0], msg=table)
                    self.assertEqual(keys, sorted(keys), msg=table)
                    prev_key = keys[-1]

    def test_parse_memory_limit_and_runner_propagation(self):
        self.assertEqual(parse_memory_limit("4G"), 4 * 1024**3)
        self.assertEqual(parse_memory_limit("4GiB"), 4 * 1024**3)
        self.assertEqual(parse_memory_limit("512m"), 512 * 1024**2)
        self.assertEqual(parse_memory_limit("64K"), 64 * 1024)
        self.assertEqual(parse_memory_limit("1048576"), 1048576)
        for bad in ("0", "-1G", "4X", "", "abc"):
            with self.assertRaises(ValueError, msg=bad):
                parse_memory_limit(bad)

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "sf001_mem"
            spill_dir = Path(tmp) / "spill"
            generate(data_dir, sf=0.01, row_group_size=131_072)

            duck = DuckDbRunner(
                data_dir,
                threads=2,
                timeout=60,
                memory_limit_bytes=parse_memory_limit("512M"),
                spill_dir=spill_dir,
            )
            sample = duck.measure(WORKLOADS["q6"])
            self.assertEqual(sample["output_rows"], 1)
            self.assertEqual(sample["memory_limit_bytes"], 512 * 1024**2)
            self.assertTrue(spill_dir.is_dir())

            fake_bin = Path(tmp) / "fake_df"
            fake_bin.write_text("#!/bin/sh\n")
            fake_bin.chmod(0o755)
            df = DataFusionRunner(
                fake_bin,
                data_dir,
                threads=2,
                timeout=60,
                mode="required",
                profile="pushdown",
                memory_limit_bytes=parse_memory_limit("4G"),
                spill_dir=spill_dir,
            )
            captured: dict = {}

            def fake_run(cmd, **kwargs):
                captured["cmd"] = cmd
                captured["env"] = kwargs.get("env")
                return subprocess.CompletedProcess(
                    cmd, 0, stdout=b'{"ok": true}', stderr=b""
                )

            with patch("harness.subprocess.run", side_effect=fake_run):
                self.assertEqual(df.measure(WORKLOADS["q6"]), {"ok": True})
            self.assertEqual(
                captured["env"]["MORSEL_MEMORY_LIMIT_BYTES"], str(4 * 1024**3)
            )
            self.assertEqual(captured["env"]["TMPDIR"], str(spill_dir.resolve()))
            self.assertNotIn("MORSEL_MEMORY_LIMIT_MB", captured["env"])

    def test_compare_tables_allows_order_by_tie_permutations_only(self):
        oracle = pa.table(
            {
                "ps_partkey": [10, 1044049, 1418353, 20],
                "value": [
                    Decimal("900.00"),
                    Decimal("800.00"),
                    Decimal("800.00"),
                    Decimal("700.00"),
                ],
            }
        )
        swapped_tie = pa.table(
            {
                "ps_partkey": [10, 1418353, 1044049, 20],
                "value": [
                    Decimal("900.00"),
                    Decimal("800.00"),
                    Decimal("800.00"),
                    Decimal("700.00"),
                ],
            }
        )
        wrong_order = pa.table(
            {
                "ps_partkey": [20, 1044049, 1418353, 10],
                "value": [
                    Decimal("700.00"),
                    Decimal("800.00"),
                    Decimal("800.00"),
                    Decimal("900.00"),
                ],
            }
        )
        compare_tables(
            oracle,
            swapped_tie,
            True,
            "q11",
            "morsel_pushdown",
            order_by_cols=("value",),
        )
        with self.assertRaises(ValueError):
            compare_tables(oracle, swapped_tie, True, "q11", "morsel_pushdown")
        with self.assertRaises(ValueError):
            compare_tables(
                oracle,
                wrong_order,
                True,
                "q11",
                "morsel_pushdown",
                order_by_cols=("value",),
            )

    def test_verify_suite_oracle_is_unconstrained_and_continue_on_error_records_oom(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "sf001_oracle"
            spill_dir = Path(tmp) / "spill"
            generate(data_dir, sf=0.01, row_group_size=131_072)

            fake_bin = Path(tmp) / "fake_df"
            fake_bin.write_text("#!/bin/sh\n")
            fake_bin.chmod(0o755)

            mem_cap = parse_memory_limit("32M")
            oracle_table = pa.table({"revenue": [Decimal("123.45")]})
            duck_inits: list[tuple[int | None, Path | None]] = []
            df_inits: list[tuple[str, int | None, Path | None]] = []

            class FakeDuck:
                def __init__(
                    self,
                    d_dir,
                    threads,
                    timeout,
                    memory_limit_bytes=None,
                    spill_dir=None,
                ):
                    self.memory_limit_bytes = memory_limit_bytes
                    self.spill_dir = spill_dir
                    duck_inits.append((memory_limit_bytes, spill_dir))

                def query(self, workload):
                    # Fail if a tight memory limit is set on the DuckDB arm to prove
                    # the unconstrained oracle still succeeds and DataFusion arms run.
                    if self.memory_limit_bytes is not None:
                        raise RuntimeError("duckdb Out of Memory Error")
                    return oracle_table

                def measure(self, workload):
                    raise AssertionError("capped duckdb arm should fail during query")

            class FakeDF:
                def __init__(
                    self,
                    binary,
                    d_dir,
                    threads,
                    timeout,
                    mode,
                    profile,
                    memory_limit_bytes=None,
                    spill_dir=None,
                ):
                    self.mode = mode
                    self.profile = profile
                    self.memory_limit_bytes = memory_limit_bytes
                    self.spill_dir = spill_dir
                    df_inits.append(
                        (f"{mode}/{profile}", memory_limit_bytes, spill_dir)
                    )

                def plan(self, workload):
                    return {"build_revision": "rev-test"}

                def query(self, workload):
                    if self.mode == "off":
                        raise RuntimeError(
                            'tpch_runner query failed: ResourcesExhausted("OOM")'
                        )
                    return oracle_table

                def measure(self, workload):
                    if self.mode == "off":
                        raise RuntimeError(
                            'tpch_runner measure failed: ResourcesExhausted("OOM")'
                        )
                    return {
                        "build_revision": "rev-test",
                        "output_rows": 1,
                        "output_batches": 1,
                        "register_seconds": 0.001,
                        "plan_seconds": 0.001,
                        "exec_seconds": 0.01,
                        "exec_cpu_seconds": 0.02,
                        "first_output_seconds": 0.012,
                        "first_8192_seconds": None,
                        "seconds": 0.012,
                        "plan": "MorselExec: workers=2, NativeParquet[lineitem] -> AggregateSink; FinalizedAggregateSource",
                        "parquet_morsels_claimed": 16,
                        "count_finalizations": 0,
                        "group_count_finalizations": 0,
                        "aggregate_finalizations": 1,
                        "join_build_finalizations": 0,
                        "sort_finalizations": 0,
                        "topn_finalizations": 0,
                        "bytes_scanned": 1024,
                        "memory_limit_bytes": self.memory_limit_bytes,
                        "spill_count": 4,
                        "spilled_bytes": 4096,
                        "spilled_rows": 100,
                    }

            with patch("harness.DuckDbRunner", FakeDuck), patch(
                "harness.DataFusionRunner", FakeDF
            ):
                # Default continue_on_error=False still fails fast on arm failure.
                with self.assertRaises(RuntimeError):
                    verify_suite(
                        data_dir,
                        fake_bin,
                        threads=2,
                        timeout=60,
                        query_names=["q6"],
                        morsel_arms=(
                            "morsel_pushdown",
                            "stock_default",
                            "duckdb_default",
                        ),
                        memory_limit_bytes=mem_cap,
                        spill_dir=spill_dir,
                    )

                duck_inits.clear()
                df_inits.clear()

                # continue_on_error=True keeps oracle unconstrained, records OOM arms,
                # and completes remaining passing arms with exact parity.
                report = verify_suite(
                    data_dir,
                    fake_bin,
                    threads=2,
                    timeout=60,
                    query_names=["q6"],
                    morsel_arms=("morsel_pushdown", "stock_default", "duckdb_default"),
                    memory_limit_bytes=mem_cap,
                    spill_dir=spill_dir,
                    continue_on_error=True,
                )
                self.assertEqual(duck_inits[0], (None, None))
                self.assertEqual(duck_inits[1], (mem_cap, spill_dir))
                self.assertEqual(
                    df_inits,
                    [
                        ("required/pushdown", mem_cap, spill_dir),
                        ("off/default", mem_cap, spill_dir),
                    ],
                )
                self.assertEqual(report["verified"]["q6"]["arms"], ["morsel_pushdown"])
                self.assertEqual(
                    set(report["verified"]["q6"]["failed_arms"].keys()),
                    {"stock_default", "duckdb_default"},
                )
                self.assertEqual(len(report["failures"]), 2)
                self.assertIn("ResourcesExhausted", report["failures"][0]["error"])
                self.assertIn("Out of Memory", report["failures"][1]["error"])

                # run_bench with continue_on_error=True times passing arms and
                # summarize_jsonl renders both timings and recorded failures.
                bench_args = type(
                    "Args",
                    (),
                    {
                        "path": data_dir,
                        "runner": fake_bin,
                        "revision": "rev-test",
                        "clickhouse_bin": None,
                        "threads": 2,
                        "timeout": 60,
                        "memory_limit": mem_cap,
                        "spill_dir": spill_dir,
                        "continue_on_error": True,
                        "cache": "none",
                        "warmups": 0,
                        "repeats": 2,
                        "queries": ["q6"],
                        "morsel_arms": [
                            "morsel_pushdown",
                            "stock_default",
                            "duckdb_default",
                        ],
                        "roadmap_arms": None,
                    },
                )()
                buf = io.StringIO()
                with redirect_stdout(buf):
                    run_bench(bench_args)
                jsonl_path = Path(tmp) / "continue_on_error.jsonl"
                jsonl_path.write_text(buf.getvalue())
                recs = [json.loads(line) for line in buf.getvalue().splitlines()]
                self.assertEqual(len(recs[0]["failures"]), 2)
                trials = [r for r in recs[1:] if r["record_type"] == "trial"]
                self.assertEqual(len(trials), 2)
                self.assertTrue(all(t["arm"] == "morsel_pushdown" for t in trials))

                sum_buf = io.StringIO()
                with redirect_stdout(sum_buf):
                    summarize_jsonl(jsonl_path)
                summary_text = sum_buf.getvalue()
                self.assertIn("`morsel_pushdown`", summary_text)
                self.assertIn("| Query | Arm | Phase | Failure |", summary_text)
                self.assertIn("ResourcesExhausted", summary_text)
                self.assertIn("Out of Memory", summary_text)
