# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
# SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

import argparse
import ctypes
from dataclasses import dataclass, replace
from decimal import Decimal
import json
import math
import mmap
import os
from pathlib import Path
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

import duckdb
import pyarrow as pa
import pyarrow.ipc as pa_ipc
import pyarrow.parquet as pq

BATCH_SIZE = 8192
DEFAULT_ROW_GROUP_SIZE = 131_072
QUERIES_DIR = Path(__file__).resolve().parent.parent / "queries"
Q11_FRACTION_SENTINEL = "0.0001 /* __TPCH_Q11_FRACTION__ */"
STANDARD_TPCH_QUERIES: tuple[str, ...] = tuple(f"q{i}" for i in range(1, 23))

# Standard TPC-H tables with deterministic primary-key ordering and multi-file splits.
TPCH_TABLES: dict[str, tuple[str, int]] = {
    "lineitem": ("l_orderkey, l_linenumber", 16),
    "orders": ("o_orderkey", 8),
    "partsupp": ("ps_partkey, ps_suppkey", 4),
    "customer": ("c_custkey", 2),
    "part": ("p_partkey", 2),
    "supplier": ("s_suppkey", 1),
    "nation": ("n_nationkey", 1),
    "region": ("r_regionkey", 1),
}

_Q15_VIEW_RE = re.compile(
    r"^\s*create\s+view\s+(\w+)\s*\(([^)]+)\)\s*as\s*(.+?);\s*(select\b.+?);\s*drop\s+view\s+\1\s*;?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def load_tpch_query(query_num: int, queries_dir: Path = QUERIES_DIR) -> str:
    """Load a standard TPC-H query from benchmarks/queries/q<N>.sql.

    Rewrites Q15's CREATE VIEW / SELECT / DROP VIEW script into a single-statement
    CTE so every engine executes the exact same statement in a fresh session with
    no cross-trial view state leakage.
    """
    sql_path = queries_dir / f"q{query_num}.sql"
    raw = sql_path.read_text().strip()
    if query_num == 15:
        match = _Q15_VIEW_RE.match(raw)
        if match is None:
            raise ValueError(
                f"unexpected Q15 SQL structure in {sql_path}; expected CREATE VIEW / SELECT / DROP VIEW"
            )
        view_name, view_cols, view_sql, main_sql = match.groups()
        return f"WITH {view_name} ({view_cols}) AS (\n{view_sql.strip()}\n)\n{main_sql.strip()}"
    return raw.rstrip(";").strip()


def infer_scale_factor(summary: dict) -> float:
    """Infer TPC-H scale factor from the standard `part` table cardinality (200k * SF)."""
    part_rows = summary["tables"]["part"]["rows"]
    if part_rows <= 0:
        raise ValueError(f"invalid part row count for SF inference: {part_rows}")
    return part_rows / 200_000.0


def render_workload_sql(workload: "Workload", scale_factor: float | None = None) -> str:
    """Apply scale-factor parameter substitution (TPC-H Q11 FRACTION = 0.0001 / SF)."""
    if scale_factor is not None and Q11_FRACTION_SENTINEL in workload.sql:
        if not (math.isfinite(scale_factor) and scale_factor > 0):
            raise ValueError(f"invalid scale factor: {scale_factor}")
        return workload.sql.replace(
            Q11_FRACTION_SENTINEL, f"(0.0001 / {scale_factor:g})"
        )
    return workload.sql


_CH_Q6_DISCOUNT_RE = re.compile(
    r"\b0\.06\s*-\s*0\.01\s+and\s+0\.06\s*\+\s*0\.01\b",
    re.IGNORECASE,
)


def render_clickhouse_sql(sql: str) -> str:
    """Apply minimal ClickHouse SQL compatibility adjustments preserving exact semantics.

    ClickHouse parses numeric literals like ``0.06`` as ``Float64``, so TPC-H Q6's
    ``0.06 + 0.01`` evaluates to IEEE-754 ``0.06999999999999999 < Decimal('0.07')``
    and excludes ``l_discount = 0.07``. Casting those literals to ``DECIMAL(15, 2)``
    preserves exact SQL decimal semantics and constant-folds into the same Parquet
    prewhere range filter (``l_discount >= '0.05' AND l_discount <= '0.07'``).
    """
    return _CH_Q6_DISCOUNT_RE.sub(
        "CAST('0.06' AS DECIMAL(15, 2)) - CAST('0.01' AS DECIMAL(15, 2)) "
        "and CAST('0.06' AS DECIMAL(15, 2)) + CAST('0.01' AS DECIMAL(15, 2))",
        sql,
    )


@dataclass(frozen=True)
class Workload:
    name: str
    tables: tuple[str, ...]
    sql: str
    ordered: bool
    morsel_admitted: bool
    is_count: bool
    description: str
    is_aggregate: bool = False
    is_sort: bool = False
    is_topn: bool = False
    order_by_cols: tuple[str, ...] = ()


# Non-unique ORDER BY columns for standard TPC-H queries where SQL permits any
# tie-breaking order among rows with identical sort-key values (e.g. Q11 at SF20).
_STANDARD_TPCH_ORDER_BY_COLS: dict[int, tuple[str, ...]] = {
    3: ("revenue", "o_orderdate"),
    5: ("revenue",),
    10: ("revenue",),
    11: ("value",),
    18: ("o_totalprice", "o_orderdate"),
}


# (qnum, tables, ordered, morsel_admitted, is_aggregate, is_sort, is_topn, description)
_STANDARD_TPCH_SPECS: tuple[
    tuple[int, tuple[str, ...], bool, bool, bool, bool, bool, str], ...
] = (
    (
        1,
        ("lineitem",),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q1 (grouped multi-aggregate + ORDER BY over lineitem)",
    ),
    (
        2,
        ("part", "supplier", "partsupp", "nation", "region"),
        True,
        True,
        True,
        False,
        True,
        "Standard TPC-H Q2 (5-way join + correlated MIN subquery + TopN)",
    ),
    (
        3,
        ("customer", "orders", "lineitem"),
        True,
        True,
        True,
        False,
        True,
        "Standard TPC-H Q3 (3-way join + filter + GROUP BY + ORDER BY LIMIT 10)",
    ),
    (
        4,
        ("orders", "lineitem"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q4 (EXISTS semi-join + GROUP BY + ORDER BY)",
    ),
    (
        5,
        ("customer", "orders", "lineitem", "supplier", "nation", "region"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q5 (6-way join + GROUP BY + ORDER BY)",
    ),
    (
        6,
        ("lineitem",),
        True,
        True,
        True,
        False,
        False,
        "Standard TPC-H Q6 (filtered SUM over lineitem)",
    ),
    (
        7,
        ("supplier", "lineitem", "orders", "customer", "nation"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q7 (6-way join with self-joined nation + EXTRACT + GROUP BY + ORDER BY)",
    ),
    (
        8,
        ("part", "supplier", "lineitem", "orders", "customer", "nation", "region"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q8 (8-way join + CASE ratio aggregate + ORDER BY)",
    ),
    (
        9,
        ("part", "supplier", "lineitem", "partsupp", "orders", "nation"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q9 (6-way join + LIKE filter + GROUP BY + ORDER BY)",
    ),
    (
        10,
        ("customer", "orders", "lineitem", "nation"),
        True,
        True,
        True,
        False,
        True,
        "Standard TPC-H Q10 (4-way join + GROUP BY + TopN 20)",
    ),
    (
        11,
        ("partsupp", "supplier", "nation"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q11 (3-way join + HAVING scalar subquery + ORDER BY)",
    ),
    (
        12,
        ("lineitem", "orders"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q12 (join + filter + conditional SUM + GROUP BY + ORDER BY)",
    ),
    (
        13,
        ("customer", "orders"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q13 (LEFT OUTER JOIN + 2-stage GROUP BY + ORDER BY)",
    ),
    (
        14,
        ("lineitem", "part"),
        True,
        True,
        True,
        False,
        False,
        "Standard TPC-H Q14 (2-way join + conditional SUM ratio)",
    ),
    (
        15,
        ("lineitem", "supplier"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q15 (CTE revenue0 + MAX subquery + join + ORDER BY)",
    ),
    (
        16,
        ("partsupp", "part", "supplier"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q16 (NOT IN anti-join + COUNT DISTINCT + GROUP BY + ORDER BY)",
    ),
    (
        17,
        ("lineitem", "part"),
        True,
        True,
        True,
        False,
        False,
        "Standard TPC-H Q17 (2-way join + correlated AVG subquery + ungrouped SUM)",
    ),
    (
        18,
        ("customer", "orders", "lineitem"),
        True,
        True,
        True,
        False,
        True,
        "Standard TPC-H Q18 (3-way join + IN HAVING semi-join + GROUP BY + TopN 100)",
    ),
    (
        19,
        ("lineitem", "part"),
        True,
        True,
        True,
        False,
        False,
        "Standard TPC-H Q19 (2-way join with disjunctive OR predicates + SUM)",
    ),
    (
        20,
        ("supplier", "nation", "partsupp", "part", "lineitem"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q20 (nested IN semi-joins + correlated SUM subquery + ORDER BY)",
    ),
    (
        21,
        ("supplier", "lineitem", "orders", "nation"),
        True,
        True,
        True,
        False,
        True,
        "Standard TPC-H Q21 (4-way join + EXISTS semi-join + NOT EXISTS anti-join + TopN 100)",
    ),
    (
        22,
        ("customer", "orders"),
        True,
        True,
        True,
        True,
        False,
        "Standard TPC-H Q22 (SUBSTRING + scalar AVG subquery + NOT EXISTS anti-join + GROUP BY + ORDER BY)",
    ),
)


def _build_workloads() -> dict[str, Workload]:
    workloads: dict[str, Workload] = {}
    for (
        qnum,
        tables,
        ordered,
        admitted,
        is_agg,
        is_sort,
        is_topn,
        desc,
    ) in _STANDARD_TPCH_SPECS:
        name = f"q{qnum}"
        workloads[name] = Workload(
            name=name,
            tables=tables,
            sql=load_tpch_query(qnum),
            ordered=ordered,
            morsel_admitted=admitted,
            is_count=False,
            is_aggregate=is_agg,
            is_sort=is_sort,
            is_topn=is_topn,
            order_by_cols=_STANDARD_TPCH_ORDER_BY_COLS.get(qnum, ()),
            description=desc,
        )
    workloads["q1_unordered"] = Workload(
        name="q1_unordered",
        tables=("lineitem",),
        sql=(
            "SELECT\n"
            "    l_returnflag,\n"
            "    l_linestatus,\n"
            "    SUM(l_quantity) AS sum_qty,\n"
            "    SUM(l_extendedprice) AS sum_base_price,\n"
            "    SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,\n"
            "    SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,\n"
            "    AVG(l_quantity) AS avg_qty,\n"
            "    AVG(l_extendedprice) AS avg_price,\n"
            "    AVG(l_discount) AS avg_disc,\n"
            "    COUNT(*) AS count_order\n"
            "FROM\n"
            "    lineitem\n"
            "WHERE\n"
            "    l_shipdate <= DATE '1998-09-02'\n"
            "GROUP BY\n"
            "    l_returnflag,\n"
            "    l_linestatus"
        ),
        ordered=False,
        morsel_admitted=True,
        is_count=False,
        is_aggregate=True,
        description="Unordered TPC-H Q1 (grouped multi-aggregate without ORDER BY over lineitem)",
    )
    workloads["q6_count"] = Workload(
        name="q6_count",
        tables=("lineitem",),
        sql=(
            "SELECT\n"
            "    COUNT(*) AS n\n"
            "FROM\n"
            "    lineitem\n"
            "WHERE\n"
            "    l_shipdate >= DATE '1994-01-01'\n"
            "    AND l_shipdate < DATE '1995-01-01'\n"
            "    AND l_discount BETWEEN 0.05 AND 0.07\n"
            "    AND l_quantity < 24"
        ),
        ordered=True,
        morsel_admitted=True,
        is_count=True,
        description="Morsel-admitted filtered COUNT(*) on TPC-H lineitem (Q6 predicate)",
    )
    workloads["q6_scan"] = Workload(
        name="q6_scan",
        tables=("lineitem",),
        sql=(
            "SELECT\n"
            "    l_orderkey,\n"
            "    l_extendedprice * l_discount AS rev\n"
            "FROM\n"
            "    lineitem\n"
            "WHERE\n"
            "    l_shipdate >= DATE '1994-01-01'\n"
            "    AND l_shipdate < DATE '1995-01-01'\n"
            "    AND l_discount BETWEEN 0.05 AND 0.07\n"
            "    AND l_quantity < 24"
        ),
        ordered=False,
        morsel_admitted=True,
        is_count=False,
        description="Morsel-admitted unordered scan + filter + projection on TPC-H lineitem",
    )
    return workloads


WORKLOADS: dict[str, Workload] = _build_workloads()
MORSEL_ADMITTED_QUERIES: tuple[str, ...] = tuple(
    name for name, w in WORKLOADS.items() if w.morsel_admitted
)


def resolve_queries(
    raw_queries: list[str] | None, default: tuple[str, ...]
) -> list[str]:
    """Expand CLI --queries tokens supporting space/comma lists, 'all', and 'morsel'."""
    if not raw_queries:
        return list(default)
    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_queries:
        for token in item.split(","):
            name = token.strip()
            if not name:
                continue
            if name == "all":
                expanded = STANDARD_TPCH_QUERIES
            elif name == "morsel":
                expanded = MORSEL_ADMITTED_QUERIES
            elif name in WORKLOADS:
                expanded = (name,)
            else:
                valid = ", ".join(("all", "morsel", *WORKLOADS.keys()))
                raise ValueError(f"unknown query '{name}'; expected one of: {valid}")
            for q in expanded:
                if q not in seen:
                    seen.add(q)
                    resolved.append(q)
    if not resolved:
        raise ValueError("--queries must select at least one query")
    return resolved


def resolve_arms(
    raw_arms: list[str] | None, default: tuple[str, ...]
) -> tuple[str, ...]:
    """Expand CLI arm tokens supporting space- or comma-separated names."""
    if not raw_arms:
        return default
    resolved: list[str] = []
    seen: set[str] = set()
    for item in raw_arms:
        for token in item.split(","):
            name = token.strip()
            if not name:
                continue
            if name not in ARMS:
                valid = ", ".join(ARMS.keys())
                raise ValueError(f"unknown arm '{name}'; expected one of: {valid}")
            if name not in seen:
                seen.add(name)
                resolved.append(name)
    if not resolved:
        raise ValueError("arm list must select at least one arm")
    return tuple(resolved)


@dataclass(frozen=True)
class Arm:
    name: str
    engine: str  # "datafusion", "duckdb", or "clickhouse"
    mode: str | None  # "off", "required", or None for duckdb/clickhouse
    profile: str  # "no_pushdown", "default", "pruning", "pushdown"
    label: str


ARMS: dict[str, Arm] = {
    "stock_no_pushdown": Arm(
        name="stock_no_pushdown",
        engine="datafusion",
        mode="off",
        profile="no_pushdown",
        label="Stock DataFusion (pushdown_filters=false, pruning=false)",
    ),
    "morsel_no_pushdown": Arm(
        name="morsel_no_pushdown",
        engine="datafusion",
        mode="required",
        profile="no_pushdown",
        label="Morsel DataFusion (required, pushdown_filters=false, pruning=false)",
    ),
    "morsel_pruning": Arm(
        name="morsel_pruning",
        engine="datafusion",
        mode="required",
        profile="pruning",
        label="Morsel DataFusion (required, pushdown_filters=false, pruning=true)",
    ),
    "morsel_pushdown": Arm(
        name="morsel_pushdown",
        engine="datafusion",
        mode="required",
        profile="pushdown",
        label="Morsel DataFusion (required, pushdown_filters=true, reorder_filters=true)",
    ),
    "stock_default": Arm(
        name="stock_default",
        engine="datafusion",
        mode="off",
        profile="default",
        label="Stock DataFusion (default settings; pushdown_filters=false, pruning=true)",
    ),
    "stock_pushdown": Arm(
        name="stock_pushdown",
        engine="datafusion",
        mode="off",
        profile="pushdown",
        label="Stock DataFusion (pushdown_filters=true, reorder_filters=true)",
    ),
    "stock_pushdown_no_repartition": Arm(
        name="stock_pushdown_no_repartition",
        engine="datafusion",
        mode="off",
        profile="pushdown_no_repartition",
        label="Stock DataFusion (pushdown_filters=true, reorder_filters=true, repartition_file_scans=false)",
    ),
    "duckdb_default": Arm(
        name="duckdb_default",
        engine="duckdb",
        mode=None,
        profile="default",
        label="DuckDB (default settings)",
    ),
    "clickhouse_default": Arm(
        name="clickhouse_default",
        engine="clickhouse",
        mode=None,
        profile="default",
        label="ClickHouse local (default settings)",
    ),
}

DEFAULT_ROADMAP_ARMS = ("stock_default", "stock_pushdown", "duckdb_default")
DEFAULT_MORSEL_ARMS = (
    "stock_no_pushdown",
    "morsel_no_pushdown",
    "morsel_pruning",
    "stock_default",
    "stock_pushdown",
    "morsel_pushdown",
    "duckdb_default",
)


class _StreamingShardWriter:
    """Streams Arrow batches into a Parquet shard one exact row group at a time."""

    def __init__(self, out_file: Path, schema: pa.Schema, row_group_size: int):
        self.out_file = out_file
        self.schema = schema
        self.row_group_size = row_group_size
        self._writer: pq.ParquetWriter | None = None
        self._buf: list[pa.RecordBatch] = []
        self._buf_rows = 0
        self.total_rows = 0

    def _ensure_writer(self) -> pq.ParquetWriter:
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self.out_file,
                self.schema,
                compression="zstd",
                compression_level=3,
                use_dictionary=True,
                write_statistics=True,
                version="2.6",
                data_page_version="1.0",
            )
        return self._writer

    def _flush_buffer(self):
        if not self._buf:
            return
        tbl = pa.Table.from_batches(self._buf, schema=self.schema)
        self._ensure_writer().write_table(tbl, row_group_size=self.row_group_size)
        self._buf = []
        self._buf_rows = 0

    def write_batch(self, batch: pa.RecordBatch):
        if batch.num_rows == 0:
            return
        offset = 0
        while offset < batch.num_rows:
            need = self.row_group_size - self._buf_rows
            take = min(need, batch.num_rows - offset)
            self._buf.append(batch.slice(offset, take))
            self._buf_rows += take
            self.total_rows += take
            offset += take
            if self._buf_rows == self.row_group_size:
                self._flush_buffer()

    def close(self) -> dict[str, int] | None:
        self._flush_buffer()
        if self._writer is None:
            return None
        self._writer.close()
        self._writer = None
        meta = pq.read_metadata(self.out_file)
        return {
            "files": 1,
            "rows": self.total_rows,
            "row_groups": meta.num_row_groups,
            "parquet_bytes": self.out_file.stat().st_size,
        }


def _default_generate_chunks(sf: float) -> int:
    """Choose deterministic dbgen chunk count so large SF fits comfortably in RAM."""
    if sf <= 5.0:
        return 1
    raw = math.ceil(sf / 5.0)
    return 1 << (raw - 1).bit_length()


def _write_ordered_table_shards(
    con: duckdb.DuckDBPyConnection,
    table: str,
    pk_cols: str,
    nfiles: int,
    table_dir: Path,
    row_group_size: int,
    start_file_idx: int = 0,
) -> dict[str, int]:
    total_rows = con.execute(f"SELECT COUNT(*) FROM {table}").fetchall()[0][0]
    if total_rows == 0:
        return {"files": 0, "rows": 0, "row_groups": 0, "parquet_bytes": 0}
    actual_files = min(nfiles, max(1, total_rows))
    bounds = [
        ((idx * total_rows) // actual_files, ((idx + 1) * total_rows) // actual_files)
        for idx in range(actual_files)
    ]
    bounds = [(lo, hi) for lo, hi in bounds if lo < hi]

    reader = con.sql(f"SELECT * FROM {table} ORDER BY {pk_cols}").to_arrow_reader(
        batch_size=row_group_size
    )
    schema = reader.schema
    written_files = 0
    written_rgs = 0
    written_bytes = 0

    shard_idx = 0
    shard_rows = 0
    row_pos = 0
    active_writer: _StreamingShardWriter | None = None

    for batch in reader:
        if batch.num_rows == 0:
            continue
        offset = 0
        while offset < batch.num_rows:
            lo, hi = bounds[shard_idx]
            if active_writer is None:
                out_file = table_dir / f"part-{start_file_idx + shard_idx:06d}.parquet"
                active_writer = _StreamingShardWriter(out_file, schema, row_group_size)
            need = (hi - lo) - shard_rows
            take = min(need, batch.num_rows - offset)
            active_writer.write_batch(batch.slice(offset, take))
            shard_rows += take
            offset += take
            row_pos += take
            if shard_rows == hi - lo:
                stats = active_writer.close()
                active_writer = None
                if stats is not None:
                    written_files += stats["files"]
                    written_rgs += stats["row_groups"]
                    written_bytes += stats["parquet_bytes"]
                shard_rows = 0
                shard_idx += 1

    if active_writer is not None:
        active_writer.close()
        raise RuntimeError(f"table {table}: unclosed shard writer at EOF")
    if row_pos != total_rows or shard_idx != len(bounds):
        raise RuntimeError(
            f"table {table}: wrote {row_pos}/{total_rows} rows across {shard_idx}/{len(bounds)} shards"
        )
    return {
        "files": written_files,
        "rows": total_rows,
        "row_groups": written_rgs,
        "parquet_bytes": written_bytes,
    }


def generate(
    path: Path,
    sf: float,
    row_group_size: int = DEFAULT_ROW_GROUP_SIZE,
    chunks: int | None = None,
):
    """Deterministically generate standard TPC-H Parquet tables via DuckDB dbgen.

    For large scale factors (SF > 5 by default, or explicit ``chunks > 1``), uses
    DuckDB's deterministic ``CALL dbgen(sf=..., children=chunks, step=k)`` chunks
    and streams row-group-sized Arrow batches directly to Parquet so peak RAM stays
    bounded. ``chunks`` must be a positive power of two so every table in
    ``TPCH_TABLES`` divides evenly across chunks; chunked output preserves exact
    table rows, primary-key order, file counts, and row-group size, while per-file
    boundaries follow ``dbgen`` chunk boundaries (so ``lineitem`` file row counts
    vary slightly around ``total_rows / nfiles`` with TPC-H's 1-7 lineitems/order).
    """
    if path.exists():
        raise FileExistsError(f"output directory already exists: {path}")
    resolved_chunks = _default_generate_chunks(sf) if chunks is None else chunks
    if resolved_chunks < 1 or (resolved_chunks & (resolved_chunks - 1)) != 0:
        raise ValueError(
            f"chunks must be a positive power of two, got {resolved_chunks}"
        )

    path.mkdir(parents=True)
    if resolved_chunks == 1:
        con = duckdb.connect(":memory:")
        try:
            con.execute("SET threads = 1")
            con.execute(f"CALL dbgen(sf={sf})")

            summary = {}
            for table, (pk_cols, nfiles) in TPCH_TABLES.items():
                table_dir = path / table
                table_dir.mkdir()
                summary[table] = _write_ordered_table_shards(
                    con, table, pk_cols, nfiles, table_dir, row_group_size
                )
                # Drop exported tables promptly to bound peak memory at SF=5+.
                con.execute(f"DROP TABLE {table}")
        finally:
            con.close()
        return summary

    summary = {
        table: {"files": 0, "rows": 0, "row_groups": 0, "parquet_bytes": 0}
        for table in TPCH_TABLES
    }
    next_file_idx = {table: 0 for table in TPCH_TABLES}
    active_writers: dict[str, _StreamingShardWriter | None] = {
        table: None for table in TPCH_TABLES
    }
    for table in TPCH_TABLES:
        (path / table).mkdir()

    try:
        for step in range(resolved_chunks):
            con = duckdb.connect(":memory:")
            try:
                con.execute("SET threads = 1")
                con.execute(
                    f"CALL dbgen(sf={sf}, children={resolved_chunks}, step={step})"
                )
                for table, (pk_cols, nfiles) in TPCH_TABLES.items():
                    table_dir = path / table
                    if nfiles >= resolved_chunks:
                        shard_lo = (step * nfiles) // resolved_chunks
                        shard_hi = ((step + 1) * nfiles) // resolved_chunks
                        step_nfiles = max(1, shard_hi - shard_lo)
                        stats = _write_ordered_table_shards(
                            con,
                            table,
                            pk_cols,
                            step_nfiles,
                            table_dir,
                            row_group_size,
                            start_file_idx=next_file_idx[table],
                        )
                        next_file_idx[table] += stats["files"]
                        for k in ("files", "rows", "row_groups", "parquet_bytes"):
                            summary[table][k] += stats[k]
                    else:
                        target_shard = (step * nfiles) // resolved_chunks
                        is_last_for_shard = (step == resolved_chunks - 1) or (
                            ((step + 1) * nfiles) // resolved_chunks != target_shard
                        )
                        reader = con.sql(
                            f"SELECT * FROM {table} ORDER BY {pk_cols}"
                        ).to_arrow_reader(batch_size=row_group_size)
                        writer = active_writers[table]
                        for batch in reader:
                            if batch.num_rows == 0:
                                continue
                            if writer is None:
                                out_file = (
                                    table_dir
                                    / f"part-{next_file_idx[table]:06d}.parquet"
                                )
                                writer = _StreamingShardWriter(
                                    out_file, reader.schema, row_group_size
                                )
                                active_writers[table] = writer
                            writer.write_batch(batch)
                        if is_last_for_shard and writer is not None:
                            stats = writer.close()
                            active_writers[table] = None
                            if stats is not None:
                                next_file_idx[table] += stats["files"]
                                for k in (
                                    "files",
                                    "rows",
                                    "row_groups",
                                    "parquet_bytes",
                                ):
                                    summary[table][k] += stats[k]
                    con.execute(f"DROP TABLE {table}")
            finally:
                con.close()
    finally:
        for table, writer in active_writers.items():
            if writer is not None:
                writer.close()
                active_writers[table] = None

    return summary


def table_files(path: Path, table: str) -> list[Path]:
    table_dir = path / table
    if not table_dir.is_dir():
        raise ValueError(f"missing TPC-H table directory: {table_dir}")
    files = sorted(table_dir.iterdir())
    if not files or any(
        not p.is_file() or not p.match("part-*.parquet") for p in files
    ):
        raise ValueError(f"expected {table_dir} to contain only part-*.parquet files")
    return files


def dataset_summary(path: Path) -> dict:
    tables = {}
    all_files = []
    for table in TPCH_TABLES:
        files = table_files(path, table)
        all_files.extend(files)
        metas = [pq.read_metadata(f) for f in files]
        tables[table] = {
            "files": len(files),
            "rows": sum(m.num_rows for m in metas),
            "row_groups": sum(m.num_row_groups for m in metas),
            "parquet_bytes": sum(f.stat().st_size for f in files),
        }
    return {
        "tables": tables,
        "total_files": len(all_files),
        "total_rows": sum(t["rows"] for t in tables.values()),
        "total_row_groups": sum(t["row_groups"] for t in tables.values()),
        "total_parquet_bytes": sum(t["parquet_bytes"] for t in tables.values()),
    }


def cache_pages(files: list[Path]) -> dict[str, int] | None:
    """Sample Linux file page-cache residency without faulting in the data."""
    if platform.system() != "Linux":
        return None
    mincore = ctypes.CDLL(None, use_errno=True).mincore
    resident = total = 0
    for path in files:
        with path.open("rb") as file, mmap.mmap(
            file.fileno(), 0, access=mmap.ACCESS_COPY
        ) as mem:
            pages = (len(mem) + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            status = (ctypes.c_ubyte * pages)()
            address = ctypes.addressof(ctypes.c_char.from_buffer(mem))
            if (
                mincore(ctypes.c_void_p(address), ctypes.c_size_t(len(mem)), status)
                != 0
            ):
                raise OSError(ctypes.get_errno(), "mincore failed", str(path))
            resident += sum(p & 1 for p in status)
            total += pages
    return {"resident": resident, "total": total}


def warm_files(files: list[Path]):
    for path in files:
        with path.open("rb") as file:
            while file.read(1 << 20):
                pass


def require_warm_cache(files: list[Path]) -> dict[str, int]:
    pages = cache_pages(files)
    if pages is None:
        raise ValueError("warm cache verification requires Linux mincore")
    if pages["resident"] != pages["total"]:
        raise ValueError(f"cannot verify warm file page cache: {pages}")
    return pages


def evict_files(files: list[Path]):
    """Drop clean file pages from the Linux page cache without root privileges."""
    if platform.system() != "Linux" or not hasattr(os, "posix_fadvise"):
        raise ValueError("cold cache eviction requires Linux posix_fadvise")
    for path in files:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def require_cold_cache(files: list[Path]) -> dict[str, int]:
    pages = cache_pages(files)
    if pages is None:
        raise ValueError("cold cache verification requires Linux mincore")
    if pages["resident"] != 0:
        raise ValueError(f"cannot verify cold file page cache: {pages}")
    return pages


_MEM_LIMIT_RE = re.compile(r"^\s*(\d+)\s*([a-zA-Z]*)\s*$")
_MEM_LIMIT_UNITS: dict[str, int] = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1024,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1024**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1024**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1024**4,
    "tib": 1024**4,
}


def parse_memory_limit(raw: str) -> int:
    """Parse a positive memory limit such as '4G', '4GiB', '512M', or raw bytes."""
    match = _MEM_LIMIT_RE.match(raw)
    if match is None:
        raise ValueError(
            f"invalid memory limit '{raw}'; expected positive bytes or suffix like 512M, 4G, 4GiB"
        )
    value = int(match.group(1))
    unit = match.group(2).lower()
    if value <= 0 or unit not in _MEM_LIMIT_UNITS:
        raise ValueError(
            f"invalid memory limit '{raw}'; expected positive bytes or suffix like 512M, 4G, 4GiB"
        )
    return value * _MEM_LIMIT_UNITS[unit]


class DataFusionRunner:
    def __init__(
        self,
        binary: Path,
        data_dir: Path,
        threads: int,
        timeout: int,
        mode: str,
        profile: str,
        memory_limit_bytes: int | None = None,
        spill_dir: Path | None = None,
    ):
        self.binary = binary.resolve(strict=True)
        self.data_dir = data_dir.resolve(strict=True)
        self.threads = threads
        self.timeout = timeout
        self.mode = mode
        self.profile = profile
        self.memory_limit_bytes = memory_limit_bytes
        self.spill_dir = spill_dir

    def _run(self, operation: str, workload: Workload) -> bytes:
        tables_csv = ",".join(workload.tables)
        env = None
        if self.memory_limit_bytes is not None or self.spill_dir is not None:
            env = os.environ.copy()
            if self.memory_limit_bytes is not None:
                env["MORSEL_MEMORY_LIMIT_BYTES"] = str(self.memory_limit_bytes)
                env.pop("MORSEL_MEMORY_LIMIT_MB", None)
            if self.spill_dir is not None:
                self.spill_dir.mkdir(parents=True, exist_ok=True)
                env["TMPDIR"] = str(self.spill_dir.resolve())
        result = subprocess.run(
            [
                str(self.binary),
                operation,
                self.mode,
                self.profile,
                str(self.threads),
                str(self.data_dir),
                tables_csv,
                workload.sql,
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout,
            env=env,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"tpch_runner {operation} ({self.mode}/{self.profile}) failed on "
                f"{workload.name} (rc={result.returncode}): "
                f"{result.stderr.decode(errors='replace').strip()}"
            )
        return result.stdout

    def query(self, workload: Workload) -> pa.Table:
        raw = self._run("query", workload)
        return pa_ipc.open_stream(raw).read_all()

    def measure(self, workload: Workload) -> dict:
        return json.loads(self._run("measure", workload))

    def plan(self, workload: Workload) -> dict:
        return json.loads(self._run("plan", workload))


class DuckDbRunner:
    def __init__(
        self,
        data_dir: Path,
        threads: int,
        timeout: int,
        memory_limit_bytes: int | None = None,
        spill_dir: Path | None = None,
    ):
        self.data_dir = data_dir.resolve(strict=True)
        self.threads = threads
        self.timeout = timeout
        self.memory_limit_bytes = memory_limit_bytes
        self.spill_dir = spill_dir
        self.script = Path(__file__).resolve()

    def _run(self, operation: str, workload: Workload) -> bytes:
        tables_csv = ",".join(workload.tables)
        cmd = [
            sys.executable,
            "-B",
            str(self.script),
            "_duckdb-exec",
            operation,
            str(self.threads),
            str(self.data_dir),
            tables_csv,
            workload.sql,
        ]
        if self.memory_limit_bytes is not None:
            cmd.extend(["--memory-limit-bytes", str(self.memory_limit_bytes)])
        if self.spill_dir is not None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            cmd.extend(["--spill-dir", str(self.spill_dir.resolve())])
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=self.timeout,
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"duckdb {operation} failed on {workload.name} "
                f"(rc={result.returncode}): "
                f"{result.stderr.decode(errors='replace').strip()}"
            )
        return result.stdout

    def query(self, workload: Workload) -> pa.Table:
        raw = self._run("query", workload)
        return pa_ipc.open_stream(raw).read_all()

    def measure(self, workload: Workload) -> dict:
        return json.loads(self._run("measure", workload))

    def profile(self, workload: Workload) -> dict:
        return json.loads(self._run("profile", workload))


_CH_TIME_LINE_RE = re.compile(r"^\d+(?:\.\d+)?$")
_CH_PROFILE_EVENT_RE = re.compile(
    r"\]\s+([A-Za-z0-9_]+):\s+(\d+)\s+\((?:increment|gauge)\)$"
)


def find_clickhouse_bin(explicit: Path | None = None) -> Path:
    """Locate the clickhouse or clickhouse-local binary."""
    candidates: list[Path] = []
    if explicit is not None:
        return explicit.resolve(strict=True)
    env_bin = os.getenv("CLICKHOUSE_BIN")
    if env_bin:
        return Path(env_bin).resolve(strict=True)
    for name in ("clickhouse-local", "clickhouse"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    candidates.append(Path.home() / ".cache" / "clickhouse" / "clickhouse")
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand.resolve()
    raise FileNotFoundError(
        "clickhouse binary not found; pass --clickhouse-bin, set CLICKHOUSE_BIN, "
        "or install clickhouse / clickhouse-local on PATH"
    )


def clickhouse_cmd_prefix(binary: Path) -> list[str]:
    if binary.name.startswith("clickhouse-local"):
        return [str(binary)]
    return [str(binary), "local"]


def clickhouse_version(binary: Path) -> str:
    res = subprocess.run(
        [*clickhouse_cmd_prefix(binary), "--version-clean"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=True,
    )
    return res.stdout.strip()


def _parse_clickhouse_stderr(
    stderr_text: str, expected_statements: int
) -> tuple[float, dict[str, int]]:
    """Parse --time and --print-profile-events output for the final SELECT statement."""
    times: list[float] = []
    blocks: list[dict[str, int]] = []
    current_events: dict[str, int] = {}
    for line in stderr_text.splitlines():
        stripped = line.strip()
        if _CH_TIME_LINE_RE.match(stripped):
            times.append(float(stripped))
            blocks.append(current_events)
            current_events = {}
            continue
        match = _CH_PROFILE_EVENT_RE.search(stripped)
        if match:
            name, value = match.group(1), int(match.group(2))
            current_events[name] = current_events.get(name, 0) + value
    if len(times) < expected_statements:
        raise RuntimeError(
            f"clickhouse --time produced {len(times)} timings, expected at least "
            f"{expected_statements}; stderr:\n{stderr_text.strip()}"
        )
    return times[-1], blocks[-1]


def _escape_clickhouse_literal(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


class ClickHouseRunner:
    def __init__(
        self,
        binary: Path,
        data_dir: Path,
        threads: int,
        timeout: int,
        memory_limit_bytes: int | None = None,
        spill_dir: Path | None = None,
    ):
        self.binary = binary.resolve(strict=True)
        self.data_dir = data_dir.resolve(strict=True)
        self.threads = threads
        self.timeout = timeout
        self.memory_limit_bytes = memory_limit_bytes
        self.spill_dir = spill_dir
        self._version: str | None = None

    @property
    def version(self) -> str:
        if self._version is None:
            self._version = clickhouse_version(self.binary)
        return self._version

    def _view_args(self, workload: Workload) -> list[str]:
        args: list[str] = []
        for table in workload.tables:
            glob = _escape_clickhouse_literal(
                (self.data_dir / table / "part-*.parquet").as_posix()
            )
            args.extend(
                [
                    "--query",
                    f"CREATE VIEW {table} AS SELECT * FROM file('{glob}', Parquet)",
                ]
            )
        return args

    def _base_cmd(self, data_path: Path) -> list[str]:
        cmd = [
            *clickhouse_cmd_prefix(self.binary),
            "--path",
            str(data_path),
            "--max_threads",
            str(self.threads),
        ]
        if self.memory_limit_bytes is not None:
            cmd.extend(["--max_memory_usage", str(self.memory_limit_bytes)])
        return cmd

    def _run(
        self, operation: str, workload: Workload, extra_args: list[str]
    ) -> subprocess.CompletedProcess[bytes]:
        # Give each clickhouse local invocation its own empty --path data dir so
        # ClickHouse#116042+ builds do not persist views under ~/.local/share/clickhouse-local.
        parent = None
        if self.spill_dir is not None:
            self.spill_dir.mkdir(parents=True, exist_ok=True)
            parent = str(self.spill_dir.resolve())
        ch_path = Path(tempfile.mkdtemp(prefix="morsel_tpch_ch_", dir=parent))
        try:
            cmd = [*self._base_cmd(ch_path), *extra_args]
            result = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=self.timeout,
            )
        finally:
            shutil.rmtree(ch_path, ignore_errors=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"clickhouse {operation} failed on {workload.name} "
                f"(rc={result.returncode}): "
                f"{result.stderr.decode(errors='replace').strip()}"
            )
        return result

    def query(self, workload: Workload) -> pa.Table:
        sql = render_clickhouse_sql(workload.sql)
        result = self._run(
            "query",
            workload,
            [*self._view_args(workload), "--query", f"{sql} FORMAT ArrowStream"],
        )
        return pa_ipc.open_stream(result.stdout).read_all()

    def plan(self, workload: Workload) -> str:
        sql = render_clickhouse_sql(workload.sql)
        result = self._run(
            "plan",
            workload,
            [*self._view_args(workload), "--query", f"EXPLAIN {sql}"],
        )
        return result.stdout.decode(errors="replace").strip()

    def measure(self, workload: Workload) -> dict:
        sql = render_clickhouse_sql(workload.sql)
        result = self._run(
            "measure",
            workload,
            [
                "--time",
                "--print-profile-events",
                "--profile-events-delay-ms",
                "-1",
                *self._view_args(workload),
                "--query",
                f"{sql} FORMAT ArrowStream",
            ],
        )
        stderr_text = result.stderr.decode(errors="replace")
        seconds, events = _parse_clickhouse_stderr(
            stderr_text, expected_statements=len(workload.tables) + 1
        )
        output_rows = 0
        output_batches = 0
        for batch in pa_ipc.open_stream(result.stdout):
            if batch.num_rows:
                output_rows += batch.num_rows
                output_batches += 1

        user_us = events.get("UserTimeMicroseconds")
        sys_us = events.get("SystemTimeMicroseconds")
        if user_us is not None or sys_us is not None:
            exec_cpu_seconds = ((user_us or 0) + (sys_us or 0)) / 1_000_000.0
        elif "OSCPUVirtualTimeMicroseconds" in events:
            exec_cpu_seconds = events["OSCPUVirtualTimeMicroseconds"] / 1_000_000.0
        else:
            exec_cpu_seconds = None

        return {
            "clickhouse_version": self.version,
            "clickhouse_parquet_row_groups": events.get("ParquetReadRowGroups"),
            "output_rows": output_rows,
            "output_batches": output_batches,
            "register_seconds": None,
            "plan_seconds": None,
            "exec_seconds": None,
            "exec_cpu_seconds": exec_cpu_seconds,
            "first_output_seconds": None,
            "first_8192_seconds": None,
            "seconds": seconds,
            "plan": None,
            "parquet_morsels_claimed": None,
            "count_finalizations": None,
            "group_count_finalizations": None,
            "aggregate_finalizations": None,
            "join_build_finalizations": None,
            "join_empty_build_short_circuits": None,
            "join_null_aware_short_circuits": None,
            "join_dynamic_filters_pushed": None,
            "join_dynamic_filter_short_circuits": None,
            "adaptive_row_filter_rgs": None,
            "adaptive_bulk_decode_rgs": None,
            "adaptive_fast_path_bulk_rgs": None,
            "adaptive_mode_switches": None,
            "sort_finalizations": None,
            "topn_finalizations": None,
            "bytes_scanned": events.get("ParquetPrefetcherReadBytes"),
            "memory_limit_bytes": self.memory_limit_bytes,
            "spill_count": None,
            "spilled_bytes": None,
            "spilled_rows": None,
            "worker_claims": None,
            "worker_completions": None,
            "morsel_decode_work_ms": None,
            "morsel_process_work_ms": None,
            "morsel_ready_wait_ms": None,
            "morsel_output_wait_ms": None,
            "morsel_pending_io_ms": None,
            "morsel_join_combine_work_ms": None,
            "morsel_join_finalize_work_ms": None,
            "morsel_sort_finalize_work_ms": None,
            "morsel_topn_finalize_work_ms": None,
            "morsel_peak_ready_depth": None,
            "morsel_peak_output_depth": None,
            "morsel_pipelines": None,
            "operator_compute_ms": None,
        }


def _sum_duckdb_operator_timings(nodes: list[dict], out: dict[str, float]):
    for node in nodes:
        op = node.get("type") or node.get("name")
        if op and "timing" in node:
            out[op] = out.get(op, 0.0) + float(node["timing"]) * 1000.0
        _sum_duckdb_operator_timings(node.get("children", []), out)


def _duckdb_exec(
    operation: str,
    threads: int,
    data_dir: Path,
    tables: list[str],
    sql: str,
    memory_limit_bytes: int | None = None,
    spill_dir: Path | None = None,
):
    temp_dir_path: Path | None = None
    con = duckdb.connect(":memory:")
    try:
        con.execute(f"SET threads = {threads}")
        if memory_limit_bytes is not None:
            con.execute(f"SET memory_limit = '{memory_limit_bytes}B'")
        if spill_dir is not None:
            spill_dir.mkdir(parents=True, exist_ok=True)
            temp_dir_path = Path(
                tempfile.mkdtemp(prefix="morsel_tpch_duckdb_", dir=str(spill_dir))
            )
            escaped_tmp = temp_dir_path.as_posix().replace("'", "''")
            con.execute(f"SET temp_directory = '{escaped_tmp}'")
        # Load Parquet extension and initialize Arrow bridge before starting the clock so
        # one-time extension loading does not skew query timing vs statically linked DataFusion.
        con.execute("LOAD parquet")
        for _ in con.sql("SELECT 1").to_arrow_reader(batch_size=BATCH_SIZE):
            pass

        for table in tables:
            glob = (data_dir / table / "part-*.parquet").as_posix().replace("'", "''")
            con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{glob}')")

        if operation == "query":
            tbl = con.sql(sql).to_arrow_table()
            with pa_ipc.new_stream(sys.stdout.buffer, tbl.schema) as writer:
                writer.write_table(tbl)
            return

        if operation == "measure":
            start = time.perf_counter()
            cpu_start = time.process_time()
            reader = con.sql(sql).to_arrow_reader(batch_size=BATCH_SIZE)
            output_rows = 0
            output_batches = 0
            first_output_seconds = None
            first_8192_seconds = None
            for batch in reader:
                if batch.num_rows:
                    before = output_rows
                    output_rows += batch.num_rows
                    output_batches += 1
                    reached_8192 = before < BATCH_SIZE and output_rows >= BATCH_SIZE
                    if output_batches == 1 or reached_8192:
                        elapsed = time.perf_counter() - start
                        if output_batches == 1:
                            first_output_seconds = elapsed
                        if reached_8192:
                            first_8192_seconds = elapsed
            seconds = time.perf_counter() - start
            exec_cpu_seconds = time.process_time() - cpu_start
            plan_rows = con.execute(f"EXPLAIN {sql}").fetchall()
            plan = "\n".join(str(r[1]) for r in plan_rows)
            print(
                json.dumps(
                    {
                        "duckdb_version": duckdb.__version__,
                        "output_rows": output_rows,
                        "output_batches": output_batches,
                        "register_seconds": None,
                        "plan_seconds": None,
                        "exec_seconds": None,
                        "exec_cpu_seconds": exec_cpu_seconds,
                        "first_output_seconds": first_output_seconds,
                        "first_8192_seconds": first_8192_seconds,
                        "seconds": seconds,
                        "plan": plan,
                        "parquet_morsels_claimed": None,
                        "count_finalizations": None,
                        "group_count_finalizations": None,
                        "aggregate_finalizations": None,
                        "join_build_finalizations": None,
                        "join_empty_build_short_circuits": None,
                        "join_null_aware_short_circuits": None,
                        "join_dynamic_filters_pushed": None,
                        "join_dynamic_filter_short_circuits": None,
                        "adaptive_row_filter_rgs": None,
                        "adaptive_bulk_decode_rgs": None,
                        "adaptive_fast_path_bulk_rgs": None,
                        "adaptive_mode_switches": None,
                        "sort_finalizations": None,
                        "topn_finalizations": None,
                        "bytes_scanned": None,
                        "memory_limit_bytes": memory_limit_bytes,
                        "spill_count": None,
                        "spilled_bytes": None,
                        "spilled_rows": None,
                        "worker_claims": None,
                        "worker_completions": None,
                        "morsel_decode_work_ms": None,
                        "morsel_process_work_ms": None,
                        "morsel_ready_wait_ms": None,
                        "morsel_output_wait_ms": None,
                        "morsel_pending_io_ms": None,
                        "morsel_join_combine_work_ms": None,
                        "morsel_join_finalize_work_ms": None,
                        "morsel_sort_finalize_work_ms": None,
                        "morsel_topn_finalize_work_ms": None,
                        "morsel_peak_ready_depth": None,
                        "morsel_peak_output_depth": None,
                        "morsel_pipelines": None,
                        "operator_compute_ms": None,
                    }
                )
            )
            return

        if operation == "profile":
            with tempfile.TemporaryDirectory() as tmp:
                profile_path = Path(tmp) / "duckdb_profile.json"
                escaped = profile_path.as_posix().replace("'", "''")
                con.execute("PRAGMA enable_profiling = 'json'")
                con.execute(f"PRAGMA profiling_output = '{escaped}'")
                rows = con.execute(sql).fetchall()
                con.close()
                prof = json.loads(profile_path.read_text())
            operator_timing_ms: dict[str, float] = {}
            _sum_duckdb_operator_timings(prof.get("operator", []), operator_timing_ms)
            total_operator_ms = sum(operator_timing_ms.values())
            print(
                json.dumps(
                    {
                        "duckdb_version": duckdb.__version__,
                        "output_rows": len(rows),
                        "bytes_read": prof.get("io", {}).get("total_bytes_read"),
                        "total_operator_ms": total_operator_ms,
                        "operator_timing_ms": dict(sorted(operator_timing_ms.items())),
                    }
                )
            )
            return

        raise ValueError(f"unknown _duckdb-exec operation: {operation}")
    finally:
        try:
            con.close()
        except Exception:
            pass
        if temp_dir_path is not None:
            shutil.rmtree(temp_dir_path, ignore_errors=True)


def _values_equal(expected, actual) -> bool:
    if expected is None or actual is None:
        return expected is actual
    if isinstance(expected, Decimal) and isinstance(actual, Decimal):
        return expected == actual
    if isinstance(expected, Decimal) and isinstance(actual, int):
        return expected == Decimal(actual)
    if isinstance(expected, int) and isinstance(actual, Decimal):
        return Decimal(expected) == actual
    # DuckDB returns float64 for AVG(DECIMAL(15,2)) while DataFusion returns Decimal128(19,6).
    if isinstance(expected, float) and isinstance(actual, Decimal):
        scale = -actual.as_tuple().exponent
        tol = max(10.0 ** (-scale), 1e-9 * abs(expected))
        return math.isclose(expected, float(actual), rel_tol=1e-9, abs_tol=tol)
    if isinstance(expected, Decimal) and isinstance(actual, float):
        scale = -expected.as_tuple().exponent
        tol = max(10.0 ** (-scale), 1e-9 * abs(actual))
        return math.isclose(float(expected), actual, rel_tol=1e-9, abs_tol=tol)
    if isinstance(expected, float) and isinstance(actual, float):
        return math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-9)
    return expected == actual


def _sort_key(row: tuple):
    key = []
    for v in row:
        if v is None:
            key.append((0, 0))
        elif isinstance(v, bool):
            key.append((1, int(v)))
        elif isinstance(v, int):
            key.append((1, Decimal(v)))
        elif isinstance(v, float):
            key.append((1, Decimal(str(v)) if not math.isnan(v) else Decimal("NaN")))
        else:
            key.append((1, v))
    return tuple(key)


_QUALIFIED_AGG_RE = re.compile(r"\(\s*[a-z_][a-z0-9_]*\.([a-z_][a-z0-9_]*)\s*\)")


def _normalize_col_name(name: str) -> str:
    # DataFusion qualifies column names inside unaliased aggregates (e.g., Q18's
    # `sum(lineitem.l_quantity)` vs DuckDB's `sum(l_quantity)`).
    return _QUALIFIED_AGG_RE.sub(r"(\1)", name.lower())


def compare_tables(
    oracle: pa.Table,
    actual: pa.Table,
    ordered: bool,
    case_name: str,
    arm_name: str,
    order_by_cols: tuple[str, ...] = (),
):
    oracle_names = [_normalize_col_name(n) for n in oracle.schema.names]
    actual_names = [_normalize_col_name(n) for n in actual.schema.names]
    if oracle_names != actual_names:
        raise ValueError(
            f"{arm_name}/{case_name}: column mismatch: expected {oracle_names}, got {actual_names}"
        )
    if oracle.num_rows != actual.num_rows:
        raise ValueError(
            f"{arm_name}/{case_name}: row count mismatch: expected {oracle.num_rows}, got {actual.num_rows}"
        )
    if oracle.num_rows == 0:
        return

    oracle_cols = [col.to_pylist() for col in oracle.columns]
    actual_cols = [col.to_pylist() for col in actual.columns]
    oracle_rows = list(zip(*oracle_cols))
    actual_rows = list(zip(*actual_cols))

    if not ordered:
        # Sort both sides by exact comparable keys for multiset equality.
        oracle_rows.sort(key=_sort_key)
        actual_rows.sort(key=_sort_key)
    elif order_by_cols:
        key_indices = [
            oracle_names.index(_normalize_col_name(c)) for c in order_by_cols
        ]
        # Verify exact ORDER BY key sequence first, then canonicalize within tie runs.
        for row_idx, (exp_row, act_row) in enumerate(zip(oracle_rows, actual_rows)):
            for col_idx in key_indices:
                if not _values_equal(exp_row[col_idx], act_row[col_idx]):
                    col_name = oracle_names[col_idx]
                    raise ValueError(
                        f"{arm_name}/{case_name}: ORDER BY mismatch at row {row_idx}, "
                        f"col '{col_name}': expected {exp_row[col_idx]!r}, got {act_row[col_idx]!r}"
                    )
        start = 0
        n_rows = len(oracle_rows)
        while start < n_rows:
            end = start + 1
            while end < n_rows and all(
                _values_equal(oracle_rows[start][k], oracle_rows[end][k])
                for k in key_indices
            ):
                end += 1
            if end - start > 1:
                oracle_rows[start:end] = sorted(oracle_rows[start:end], key=_sort_key)
                actual_rows[start:end] = sorted(actual_rows[start:end], key=_sort_key)
            start = end

    for row_idx, (exp_row, act_row) in enumerate(zip(oracle_rows, actual_rows)):
        for col_idx, (exp_val, act_val) in enumerate(zip(exp_row, act_row)):
            if not _values_equal(exp_val, act_val):
                col_name = oracle_names[col_idx]
                raise ValueError(
                    f"{arm_name}/{case_name}: mismatch at row {row_idx}, col '{col_name}': "
                    f"expected {exp_val!r}, got {act_val!r}"
                )


_NATIVE_PARQUET_RE = re.compile(r"NativeParquet\[([^\], ]+)")


def validate_plan(
    evidence: dict, arm: Arm, workload: Workload, table_row_groups: dict[str, int]
):
    if arm.engine != "datafusion":
        return
    plan = evidence["plan"]
    if arm.mode == "off":
        if "MorselExec:" in plan or not re.search(
            r"DataSourceExec: .*file_type=parquet", plan
        ):
            raise ValueError(
                f"{arm.name}/{workload.name}: expected a stock Parquet plan, got:\n{plan}"
            )
        return

    # mode == "required"
    if not plan.startswith("MorselExec:"):
        raise ValueError(
            f"{arm.name}/{workload.name}: expected MorselExec plan, got:\n{plan}"
        )
    scans = _NATIVE_PARQUET_RE.findall(plan)
    missing_tables = [t for t in workload.tables if t not in scans]
    if missing_tables:
        raise ValueError(
            f"{arm.name}/{workload.name}: expected NativeParquet for {workload.tables} "
            f"(missing {missing_tables}), got:\n{plan}"
        )
    expected_rgs = sum(table_row_groups[t] for t in scans)
    claimed = evidence["parquet_morsels_claimed"]
    short_circuits = (evidence.get("join_empty_build_short_circuits") or 0) + (
        evidence.get("join_null_aware_short_circuits") or 0
    )
    if arm.profile == "no_pushdown" and short_circuits == 0:
        if claimed != expected_rgs:
            raise ValueError(
                f"{arm.name}/{workload.name}: expected to claim all {expected_rgs} "
                f"row groups under no_pushdown, got {claimed}"
            )
    else:
        if claimed <= 0 or claimed > expected_rgs:
            raise ValueError(
                f"{arm.name}/{workload.name}: expected 1..={expected_rgs} row groups "
                f"claimed under {arm.profile}, got {claimed}"
            )
    expected_counts = len(re.findall(r"\bCountSink\b", plan))
    if (expected_counts > 0) != workload.is_count or evidence[
        "count_finalizations"
    ] != expected_counts:
        raise ValueError(
            f"{arm.name}/{workload.name}: unexpected CountSink or count_finalizations "
            f"(is_count={workload.is_count}, count_finalizations={evidence['count_finalizations']})"
        )
    expected_group_counts = plan.count("GroupCountSink")
    group_count_finalizations = evidence.get("group_count_finalizations")
    if (
        group_count_finalizations is not None
        and short_circuits == 0
        and group_count_finalizations != expected_group_counts
    ):
        raise ValueError(
            f"{arm.name}/{workload.name}: expected {expected_group_counts} "
            f"group_count_finalizations, got {group_count_finalizations}"
        )
    expected_aggs = plan.count("AggregateSink")
    agg_finalizations = evidence.get("aggregate_finalizations", 0)
    agg_ok = (
        agg_finalizations == expected_aggs
        if short_circuits == 0
        else 0 <= agg_finalizations <= expected_aggs
    )
    if (expected_aggs > 0) != workload.is_aggregate or not agg_ok:
        raise ValueError(
            f"{arm.name}/{workload.name}: unexpected AggregateSink or aggregate_finalizations "
            f"(is_aggregate={workload.is_aggregate}, expected={expected_aggs}, "
            f"aggregate_finalizations={agg_finalizations})"
        )
    expected_sorts = plan.count("SortSink")
    sort_finalizations = evidence.get("sort_finalizations", 0)
    sort_ok = (
        sort_finalizations == expected_sorts
        if short_circuits == 0
        else 0 <= sort_finalizations <= expected_sorts
    )
    if (expected_sorts > 0) != workload.is_sort or not sort_ok:
        raise ValueError(
            f"{arm.name}/{workload.name}: unexpected SortSink or sort_finalizations "
            f"(is_sort={workload.is_sort}, expected={expected_sorts}, "
            f"sort_finalizations={sort_finalizations})"
        )
    expected_topns = plan.count("TopNSink")
    topn_finalizations = evidence.get("topn_finalizations", 0)
    topn_ok = (
        topn_finalizations == expected_topns
        if short_circuits == 0
        else 0 <= topn_finalizations <= expected_topns
    )
    if (expected_topns > 0) != workload.is_topn or not topn_ok:
        raise ValueError(
            f"{arm.name}/{workload.name}: unexpected TopNSink or topn_finalizations "
            f"(is_topn={workload.is_topn}, expected={expected_topns}, "
            f"topn_finalizations={topn_finalizations})"
        )
    expected_join_builds = plan.count("HashJoinBuildSink")
    join_builds = evidence.get("join_build_finalizations")
    if join_builds is not None:
        jb_ok = (
            join_builds == expected_join_builds
            if short_circuits == 0
            else (
                join_builds == 0
                if expected_join_builds == 0
                else 1 <= join_builds <= expected_join_builds
            )
        )
        if not jb_ok:
            raise ValueError(
                f"{arm.name}/{workload.name}: expected {expected_join_builds} "
                f"join_build_finalizations, got {join_builds}"
            )


def make_runner(
    arm: Arm,
    runner_bin: Path,
    data_dir: Path,
    threads: int,
    timeout: int,
    clickhouse_bin: Path | None = None,
    memory_limit_bytes: int | None = None,
    spill_dir: Path | None = None,
):
    if arm.engine == "duckdb":
        return DuckDbRunner(
            data_dir,
            threads,
            timeout,
            memory_limit_bytes=memory_limit_bytes,
            spill_dir=spill_dir,
        )
    if arm.engine == "clickhouse":
        return ClickHouseRunner(
            find_clickhouse_bin(clickhouse_bin),
            data_dir,
            threads,
            timeout,
            memory_limit_bytes=memory_limit_bytes,
            spill_dir=spill_dir,
        )
    return DataFusionRunner(
        runner_bin,
        data_dir,
        threads,
        timeout,
        arm.mode,
        arm.profile,
        memory_limit_bytes=memory_limit_bytes,
        spill_dir=spill_dir,
    )


def _resolve_workload(qname: str, scale_factor: float) -> Workload:
    workload = WORKLOADS[qname]
    rendered_sql = render_workload_sql(workload, scale_factor)
    if rendered_sql == workload.sql:
        return workload
    return replace(workload, sql=rendered_sql)


def verify_suite(
    data_dir: Path,
    runner_bin: Path,
    threads: int,
    timeout: int,
    query_names: list[str],
    morsel_arms: tuple[str, ...] = DEFAULT_MORSEL_ARMS,
    roadmap_arms: tuple[str, ...] = DEFAULT_ROADMAP_ARMS,
    clickhouse_bin: Path | None = None,
    memory_limit_bytes: int | None = None,
    spill_dir: Path | None = None,
    continue_on_error: bool = False,
) -> dict:
    summary = dataset_summary(data_dir)
    scale_factor = infer_scale_factor(summary)
    table_rgs = {name: info["row_groups"] for name, info in summary["tables"].items()}
    # Keep the parity oracle unconstrained so --memory-limit applies only to
    # measured arms and a tight cap never aborts the oracle before arms run.
    duckdb_oracle = DuckDbRunner(data_dir, threads, timeout)

    verified = {}
    morsel_rejections = {}
    evidence = []
    failures = []
    ch_version: str | None = None

    for qname in query_names:
        workload = _resolve_workload(qname, scale_factor)
        oracle_table = duckdb_oracle.query(workload)
        verified[qname] = {"rows": oracle_table.num_rows, "arms": []}

        arm_names = morsel_arms if workload.morsel_admitted else roadmap_arms
        for arm_name in arm_names:
            arm = ARMS[arm_name]
            runner = make_runner(
                arm,
                runner_bin,
                data_dir,
                threads,
                timeout,
                clickhouse_bin=clickhouse_bin,
                memory_limit_bytes=memory_limit_bytes,
                spill_dir=spill_dir,
            )
            try:
                if arm.engine != "duckdb" or memory_limit_bytes is not None:
                    actual_table = runner.query(workload)
                    compare_tables(
                        oracle_table,
                        actual_table,
                        workload.ordered,
                        qname,
                        arm_name,
                        order_by_cols=workload.order_by_cols,
                    )
                sample = runner.measure(workload)
                if arm.engine == "clickhouse":
                    sample["plan"] = runner.plan(workload)
                    if ch_version is None:
                        ch_version = sample.get("clickhouse_version")
                validate_plan(sample, arm, workload, table_rgs)
                if sample["output_rows"] != oracle_table.num_rows:
                    raise ValueError(
                        f"{arm_name}/{qname}: measure output_rows {sample['output_rows']} "
                        f"!= verified rows {oracle_table.num_rows}"
                    )
            except (RuntimeError, subprocess.TimeoutExpired) as err:
                if not continue_on_error:
                    raise
                verified[qname].setdefault("failed_arms", {})[arm_name] = str(err)
                failures.append(
                    {
                        "case": qname,
                        "arm": arm_name,
                        "engine": arm.engine,
                        "mode": arm.mode,
                        "profile": arm.profile,
                        "phase": "verify",
                        "error": str(err),
                    }
                )
                continue
            verified[qname]["arms"].append(arm_name)
            evidence.append(
                {
                    "case": qname,
                    "arm": arm_name,
                    "label": arm.label,
                    "engine": arm.engine,
                    "mode": arm.mode,
                    "profile": arm.profile,
                    "output_rows": sample["output_rows"],
                    "parquet_morsels_claimed": sample["parquet_morsels_claimed"],
                    "count_finalizations": sample["count_finalizations"],
                    "group_count_finalizations": sample.get(
                        "group_count_finalizations"
                    ),
                    "aggregate_finalizations": sample["aggregate_finalizations"],
                    "join_build_finalizations": sample.get("join_build_finalizations"),
                    "join_empty_build_short_circuits": sample.get(
                        "join_empty_build_short_circuits"
                    ),
                    "join_null_aware_short_circuits": sample.get(
                        "join_null_aware_short_circuits"
                    ),
                    "sort_finalizations": sample.get("sort_finalizations"),
                    "topn_finalizations": sample.get("topn_finalizations"),
                    "bytes_scanned": sample["bytes_scanned"],
                    "plan": sample["plan"],
                }
            )

        if not workload.morsel_admitted:
            morsel_checker = DataFusionRunner(
                runner_bin, data_dir, threads, timeout, "required", "no_pushdown"
            )
            plan_result = morsel_checker.plan(workload)
            if plan_result["admitted"]:
                raise ValueError(
                    f"{qname}: unexpectedly admitted under morsel_mode=required; "
                    "update WORKLOADS if support has landed"
                )
            morsel_rejections[qname] = plan_result["error"]

    report = {
        "scale_factor": scale_factor,
        "verified": verified,
        "morsel_rejections": morsel_rejections,
        "evidence": evidence,
    }
    if failures:
        report["failures"] = failures
    if ch_version is not None:
        report["clickhouse_version"] = ch_version
    return report


def run_bench(args):
    data_dir = args.path.resolve(strict=True)
    summary = dataset_summary(data_dir)
    scale_factor = infer_scale_factor(summary)
    table_rgs = {name: info["row_groups"] for name, info in summary["tables"].items()}
    query_names = resolve_queries(args.queries, tuple(WORKLOADS.keys()))
    morsel_arms = resolve_arms(args.morsel_arms, DEFAULT_MORSEL_ARMS)
    roadmap_arms = resolve_arms(args.roadmap_arms, DEFAULT_ROADMAP_ARMS)
    continue_on_error = bool(getattr(args, "continue_on_error", False))

    if args.cache in ("warm", "cold") and platform.system() != "Linux":
        raise ValueError(
            f"--cache {args.cache} requires Linux mincore page-cache verification"
        )

    verification = verify_suite(
        data_dir,
        args.runner,
        args.threads,
        args.timeout,
        query_names,
        morsel_arms=morsel_arms,
        roadmap_arms=roadmap_arms,
        clickhouse_bin=args.clickhouse_bin,
        memory_limit_bytes=args.memory_limit,
        spill_dir=args.spill_dir,
        continue_on_error=continue_on_error,
    )

    # Check runner build revision on every DataFusion evidence record.
    df_checker = DataFusionRunner(
        args.runner, data_dir, args.threads, args.timeout, "off", "default"
    )
    rev_check = df_checker.plan(_resolve_workload(query_names[0], scale_factor))
    if rev_check["build_revision"] != args.revision:
        raise ValueError(
            f"runner revision {rev_check['build_revision']} != --revision {args.revision}"
        )

    header = {
        "record_type": "header",
        "build_revision": args.revision,
        "scale_factor": scale_factor,
        "duckdb_version": duckdb.__version__,
        "clickhouse_version": verification.get("clickhouse_version"),
        "pyarrow_version": pa.__version__,
        "python_version": platform.python_version(),
        "host": platform.node(),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "cpu_affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "threads": args.threads,
        "memory_limit_bytes": args.memory_limit,
        "batch_size": BATCH_SIZE,
        "cache_regime": args.cache,
        "page_size": mmap.PAGESIZE,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "dataset": summary,
        "verified": verification["verified"],
        "morsel_rejections": verification["morsel_rejections"],
        "evidence": verification["evidence"],
    }
    if verification.get("failures"):
        header["failures"] = verification["failures"]
    print(json.dumps(header), flush=True)

    # Pre-warm all referenced table files once if warm regime is requested.
    referenced_tables = sorted({t for q in query_names for t in WORKLOADS[q].tables})
    all_referenced_files = [
        f for t in referenced_tables for f in table_files(data_dir, t)
    ]
    if args.cache == "warm":
        warm_files(all_referenced_files)
        require_warm_cache(all_referenced_files)

    for qname in query_names:
        workload = _resolve_workload(qname, scale_factor)
        expected_rows = verification["verified"][qname]["rows"]
        arm_names = tuple(verification["verified"][qname]["arms"])
        if not arm_names:
            continue
        runners = {
            arm_name: make_runner(
                ARMS[arm_name],
                args.runner,
                data_dir,
                args.threads,
                args.timeout,
                clickhouse_bin=args.clickhouse_bin,
                memory_limit_bytes=args.memory_limit,
                spill_dir=args.spill_dir,
            )
            for arm_name in arm_names
        }
        q_files = [f for t in workload.tables for f in table_files(data_dir, t)]
        failed_in_bench: set[str] = set()

        for rep in range(1 - args.warmups, args.repeats + 1):
            order = arm_names if rep % 2 else tuple(reversed(arm_names))
            for arm_name in order:
                if arm_name in failed_in_bench:
                    continue
                arm = ARMS[arm_name]
                before = None
                if args.cache == "cold":
                    evict_files(q_files)
                    before = require_cold_cache(q_files)
                elif rep > 0:
                    if args.cache == "warm":
                        before = require_warm_cache(q_files)
                    else:
                        before = cache_pages(q_files)
                try:
                    result = runners[arm_name].measure(workload)
                except (RuntimeError, subprocess.TimeoutExpired) as err:
                    if not continue_on_error:
                        raise
                    failed_in_bench.add(arm_name)
                    print(
                        json.dumps(
                            {
                                "record_type": "failure",
                                "case": qname,
                                "arm": arm_name,
                                "engine": arm.engine,
                                "mode": arm.mode,
                                "profile": arm.profile,
                                "rep": rep,
                                "error": str(err),
                            }
                        ),
                        flush=True,
                    )
                    continue
                validate_plan(result, arm, workload, table_rgs)
                if (
                    arm.engine == "datafusion"
                    and result["build_revision"] != args.revision
                ):
                    raise ValueError(
                        f"runner revision mismatch: {result['build_revision']}"
                    )
                if result["output_rows"] != expected_rows:
                    raise ValueError(
                        f"{arm_name}/{qname}: unexpected output_rows {result['output_rows']}"
                    )
                if rep > 0:
                    after = (
                        require_warm_cache(q_files)
                        if args.cache == "warm"
                        else cache_pages(q_files)
                    )
                    result.pop("plan", None)
                    result.pop("build_revision", None)
                    print(
                        json.dumps(
                            {
                                "record_type": "trial",
                                "case": qname,
                                "arm": arm_name,
                                "engine": arm.engine,
                                "mode": arm.mode,
                                "profile": arm.profile,
                                "rep": rep,
                                **result,
                                "cache_pages_before": before,
                                "cache_pages_after": after,
                            }
                        ),
                        flush=True,
                    )


def summarize_jsonl(path: Path):
    lines = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    header = lines[0]
    trials = [r for r in lines[1:] if r.get("record_type") == "trial"]

    grouped: dict[tuple[str, str], list[dict]] = {}
    for t in trials:
        grouped.setdefault((t["case"], t["arm"]), []).append(t)

    print(
        f"Host: {header['host']} ({header['arch']}, kernel {header['kernel']}), "
        f"threads={header['threads']}, cache={header['cache_regime']}, "
        f"warmups={header['warmups']}, repeats={header['repeats']}"
    )
    ch_ver = header.get("clickhouse_version")
    ch_ver_str = f", ClickHouse: {ch_ver}" if ch_ver else ""
    print(
        f"Revision: {header['build_revision']}, DuckDB: {header['duckdb_version']}"
        f"{ch_ver_str}, PyArrow: {header['pyarrow_version']}"
    )
    print()
    print(
        "| Query | Arm | Median total ms (min-max) | Median exec ms (min-max) | "
        "Output rows | Batches | Morsels claimed |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for (case, arm), rows in grouped.items():
        totals = [r["seconds"] * 1000.0 for r in rows]
        med_tot = statistics.median(totals)
        execs = [
            r["exec_seconds"] * 1000.0 for r in rows if r["exec_seconds"] is not None
        ]
        if execs:
            exec_str = (
                f"{statistics.median(execs):.1f} ({min(execs):.1f}-{max(execs):.1f})"
            )
        else:
            exec_str = "—"
        morsels = rows[0].get("parquet_morsels_claimed")
        morsels_str = str(morsels) if morsels is not None else "—"
        print(
            f"| `{case}` | `{arm}` | "
            f"{med_tot:.1f} ({min(totals):.1f}-{max(totals):.1f}) | "
            f"{exec_str} | {rows[0]['output_rows']:,} | "
            f"{rows[0]['output_batches']:,} | {morsels_str} |"
        )

    morsel_groups = [
        ((case, arm), rows)
        for (case, arm), rows in grouped.items()
        if any(r.get("morsel_decode_work_ms") is not None for r in rows)
    ]
    if morsel_groups:
        print()
        print(
            "| Query | Arm | Decode work ms | Process work ms | Ready wait ms | "
            "Output wait ms | Pending IO ms | Peak ready/out |"
        )
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (case, arm), rows in morsel_groups:
            decode = statistics.median(
                r["morsel_decode_work_ms"]
                for r in rows
                if r.get("morsel_decode_work_ms") is not None
            )
            process = statistics.median(
                r["morsel_process_work_ms"]
                for r in rows
                if r.get("morsel_process_work_ms") is not None
            )
            ready = statistics.median(
                r["morsel_ready_wait_ms"]
                for r in rows
                if r.get("morsel_ready_wait_ms") is not None
            )
            output = statistics.median(
                r["morsel_output_wait_ms"]
                for r in rows
                if r.get("morsel_output_wait_ms") is not None
            )
            pending_io = statistics.median(
                r["morsel_pending_io_ms"]
                for r in rows
                if r.get("morsel_pending_io_ms") is not None
            )
            peak_ready = max(
                r["morsel_peak_ready_depth"]
                for r in rows
                if r.get("morsel_peak_ready_depth") is not None
            )
            peak_out = max(
                r["morsel_peak_output_depth"]
                for r in rows
                if r.get("morsel_peak_output_depth") is not None
            )
            print(
                f"| `{case}` | `{arm}` | {decode:.1f} | {process:.1f} | "
                f"{ready:.1f} | {output:.1f} | {pending_io:.1f} | "
                f"{peak_ready}/{peak_out} |"
            )

    pipeline_groups = [
        ((case, arm), rows)
        for (case, arm), rows in grouped.items()
        if any(r.get("morsel_pipelines") for r in rows)
    ]
    if pipeline_groups:
        print()
        print(
            "| Query | Arm | Pipeline | Decode ms | Process ms | Ready wait ms | "
            "Output wait ms | Join comb/fin ms | Sort/TopN fin ms | Claims (min..max) |"
        )
        print("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (case, arm), rows in pipeline_groups:
            pipe_names = sorted(
                {
                    p
                    for r in rows
                    if r.get("morsel_pipelines")
                    for p in r["morsel_pipelines"]
                }
            )
            for pname in pipe_names:
                p_samples = [
                    r["morsel_pipelines"][pname]
                    for r in rows
                    if r.get("morsel_pipelines") and pname in r["morsel_pipelines"]
                ]
                decode = statistics.median(s["decode_work_ms"] for s in p_samples)
                process = statistics.median(s["process_work_ms"] for s in p_samples)
                ready = statistics.median(s["ready_wait_ms"] for s in p_samples)
                output = statistics.median(s["output_wait_ms"] for s in p_samples)
                jcomb = statistics.median(s["join_combine_work_ms"] for s in p_samples)
                jfin = statistics.median(s["join_finalize_work_ms"] for s in p_samples)
                stfin = statistics.median(
                    s["sort_finalize_work_ms"] + s["topn_finalize_work_ms"]
                    for s in p_samples
                )
                med_claims = p_samples[len(p_samples) // 2]["worker_claims"]
                claims_str = f"{min(med_claims)}..{max(med_claims)}"
                print(
                    f"| `{case}` | `{arm}` | `{pname}` | {decode:.1f} | {process:.1f} | "
                    f"{ready:.1f} | {output:.1f} | {jcomb:.1f}/{jfin:.1f} | "
                    f"{stfin:.1f} | {claims_str} |"
                )

    # Pairwise geometric mean for Stock DataFusion vs DuckDB on standard TPC-H queries
    # only (excludes non-standard slices such as q1_unordered, q6_count, q6_scan so
    # queries are never double-counted).
    medians = {
        key: statistics.median(r["seconds"] * 1000.0 for r in rows)
        for key, rows in grouped.items()
    }
    shared_sd = [
        c
        for c in STANDARD_TPCH_QUERIES
        if (c, "stock_default") in medians and (c, "duckdb_default") in medians
    ]
    if shared_sd:
        stock_gmean = statistics.geometric_mean(
            medians[(c, "stock_default")] for c in shared_sd
        )
        duck_gmean = statistics.geometric_mean(
            medians[(c, "duckdb_default")] for c in shared_sd
        )
        ratio_gmean = statistics.geometric_mean(
            medians[(c, "stock_default")] / medians[(c, "duckdb_default")]
            for c in shared_sd
        )
        stock_sum = sum(medians[(c, "stock_default")] for c in shared_sd)
        duck_sum = sum(medians[(c, "duckdb_default")] for c in shared_sd)
        print()
        print(
            f"Geometric mean across {len(shared_sd)}/{len(STANDARD_TPCH_QUERIES)} "
            f"standard queries (`stock_default` vs `duckdb_default`): "
            f"`stock_default`={stock_gmean:.1f} ms, `duckdb_default`={duck_gmean:.1f} ms, "
            f"geomean ratio={ratio_gmean:.2f}x "
            f"(sum of medians: {stock_sum:.1f} ms vs {duck_sum:.1f} ms, {stock_sum / duck_sum:.2f}x)"
        )

    # 3-way/4-way Standard TPC-H Scorecard (Morsel vs Stock vs DuckDB [vs ClickHouse])
    # across all standard queries present with stock_default, duckdb_default, and >= 1 Morsel arm.
    morsel_arm_order = [
        arm_name
        for arm_name in ("morsel_no_pushdown", "morsel_pruning", "morsel_pushdown")
        if any((c, arm_name) in medians for c in STANDARD_TPCH_QUERIES)
    ]
    shared_3way = [
        c
        for c in STANDARD_TPCH_QUERIES
        if (c, "stock_default") in medians
        and (c, "duckdb_default") in medians
        and any((c, m) in medians for m in morsel_arm_order)
    ]
    has_clickhouse = bool(shared_3way) and all(
        (c, "clickhouse_default") in medians for c in shared_3way
    )
    if shared_3way and morsel_arm_order:
        print()
        morsel_cols = " | ".join(f"`{m}` ms" for m in morsel_arm_order)
        morsel_align = " | ".join("---:" for _ in morsel_arm_order)
        if has_clickhouse:
            print(
                f"| Query | `stock_default` ms | {morsel_cols} | Best Morsel ms (arm) | "
                f"`duckdb_default` ms | `clickhouse_default` ms | "
                f"Best Morsel / Stock | Best Morsel / DuckDB | Best Morsel / ClickHouse |"
            )
            print(
                f"| --- | ---: | {morsel_align} | ---: | ---: | ---: | ---: | ---: | ---: |"
            )
        else:
            print(
                f"| Query | `stock_default` ms | {morsel_cols} | Best Morsel ms (arm) | "
                f"`duckdb_default` ms | Best Morsel / Stock | Best Morsel / DuckDB |"
            )
            print(f"| --- | ---: | {morsel_align} | ---: | ---: | ---: | ---: |")
        best_morsel_vals: list[float] = []
        stock_vals: list[float] = []
        duck_vals: list[float] = []
        ch_vals: list[float] = []
        for c in shared_3way:
            s_ms = medians[(c, "stock_default")]
            d_ms = medians[(c, "duckdb_default")]
            avail = [
                (medians[(c, m)], m) for m in morsel_arm_order if (c, m) in medians
            ]
            best_ms, best_arm = min(avail, key=lambda item: item[0])
            stock_vals.append(s_ms)
            duck_vals.append(d_ms)
            best_morsel_vals.append(best_ms)
            m_cells = " | ".join(
                f"{medians[(c, m)]:.1f}" if (c, m) in medians else "—"
                for m in morsel_arm_order
            )
            if has_clickhouse:
                ch_ms = medians[(c, "clickhouse_default")]
                ch_vals.append(ch_ms)
                print(
                    f"| `{c}` | {s_ms:.1f} | {m_cells} | "
                    f"{best_ms:.1f} (`{best_arm}`) | {d_ms:.1f} | {ch_ms:.1f} | "
                    f"{best_ms / s_ms:.2f}x | {best_ms / d_ms:.2f}x | {best_ms / ch_ms:.2f}x |"
                )
            else:
                print(
                    f"| `{c}` | {s_ms:.1f} | {m_cells} | "
                    f"{best_ms:.1f} (`{best_arm}`) | {d_ms:.1f} | "
                    f"{best_ms / s_ms:.2f}x | {best_ms / d_ms:.2f}x |"
                )

        n_q = len(shared_3way)
        s_gm = statistics.geometric_mean(stock_vals)
        d_gm = statistics.geometric_mean(duck_vals)
        b_gm = statistics.geometric_mean(best_morsel_vals)
        m_gm_cells = []
        m_sum_cells = []
        for m in morsel_arm_order:
            if all((c, m) in medians for c in shared_3way):
                vals = [medians[(c, m)] for c in shared_3way]
                m_gm_cells.append(f"**{statistics.geometric_mean(vals):.1f}**")
                m_sum_cells.append(f"**{sum(vals):.1f}**")
            else:
                m_gm_cells.append("—")
                m_sum_cells.append("—")
        s_sum = sum(stock_vals)
        d_sum = sum(duck_vals)
        b_sum = sum(best_morsel_vals)
        if has_clickhouse:
            ch_gm = statistics.geometric_mean(ch_vals)
            ch_sum = sum(ch_vals)
            print(
                f"| **GeoMean ({n_q}/{len(STANDARD_TPCH_QUERIES)})** | **{s_gm:.1f}** | "
                f"{' | '.join(m_gm_cells)} | **{b_gm:.1f}** | **{d_gm:.1f}** | **{ch_gm:.1f}** | "
                f"**{b_gm / s_gm:.2f}x** | **{b_gm / d_gm:.2f}x** | **{b_gm / ch_gm:.2f}x** |"
            )
            print(
                f"| **Sum ({n_q}/{len(STANDARD_TPCH_QUERIES)})** | **{s_sum:.1f}** | "
                f"{' | '.join(m_sum_cells)} | **{b_sum:.1f}** | **{d_sum:.1f}** | **{ch_sum:.1f}** | "
                f"**{b_sum / s_sum:.2f}x** | **{b_sum / d_sum:.2f}x** | **{b_sum / ch_sum:.2f}x** |"
            )
        else:
            print(
                f"| **GeoMean ({n_q}/{len(STANDARD_TPCH_QUERIES)})** | **{s_gm:.1f}** | "
                f"{' | '.join(m_gm_cells)} | **{b_gm:.1f}** | **{d_gm:.1f}** | "
                f"**{b_gm / s_gm:.2f}x** | **{b_gm / d_gm:.2f}x** |"
            )
            print(
                f"| **Sum ({n_q}/{len(STANDARD_TPCH_QUERIES)})** | **{s_sum:.1f}** | "
                f"{' | '.join(m_sum_cells)} | **{b_sum:.1f}** | **{d_sum:.1f}** | "
                f"**{b_sum / s_sum:.2f}x** | **{b_sum / d_sum:.2f}x** |"
            )
        print()
        for m in morsel_arm_order:
            if all((c, m) in medians for c in shared_3way):
                m_vals = [medians[(c, m)] for c in shared_3way]
                m_gm = statistics.geometric_mean(m_vals)
                ch_ratio_str = (
                    f", {m_gm / ch_gm:.2f}x vs `clickhouse_default`"
                    if has_clickhouse
                    else ""
                )
                print(
                    f"Geometric mean ({n_q}/{len(STANDARD_TPCH_QUERIES)} standard queries) "
                    f"`{m}`: {m_gm:.1f} ms "
                    f"({m_gm / s_gm:.2f}x vs `stock_default`, {m_gm / d_gm:.2f}x vs `duckdb_default`"
                    f"{ch_ratio_str}; sum={sum(m_vals):.1f} ms)"
                )
        if has_clickhouse:
            print(
                f"Geometric mean ({n_q}/{len(STANDARD_TPCH_QUERIES)} standard queries) "
                f"`clickhouse_default`: {ch_gm:.1f} ms "
                f"({ch_gm / s_gm:.2f}x vs `stock_default`, {ch_gm / d_gm:.2f}x vs `duckdb_default`; "
                f"sum={ch_sum:.1f} ms)"
            )

    rejections = header.get("morsel_rejections") or {}
    if rejections:
        print()
        print("| Query | Morsel (`morsel_mode=required`) status |")
        print("| --- | --- |")
        for qname, err in rejections.items():
            print(f"| `{qname}` | `{err}` |")

    recorded_failures = list(header.get("failures") or []) + [
        r for r in lines[1:] if r.get("record_type") == "failure"
    ]
    if recorded_failures:
        print()
        print("| Query | Arm | Phase | Failure |")
        print("| --- | --- | --- | --- |")
        for fail in recorded_failures:
            phase = fail.get("phase") or f"rep {fail.get('rep')}"
            err_line = str(fail.get("error", "")).splitlines()[0]
            print(f"| `{fail['case']}` | `{fail['arm']}` | {phase} | `{err_line}` |")


def run_duckdb_profile(args):
    data_dir = args.path.resolve(strict=True)
    scale_factor = infer_scale_factor(dataset_summary(data_dir))
    query_names = resolve_queries(args.queries, MORSEL_ADMITTED_QUERIES)
    if args.cache in ("warm", "cold") and platform.system() != "Linux":
        raise ValueError(
            f"--cache {args.cache} requires Linux mincore page-cache verification"
        )

    referenced_tables = sorted({t for q in query_names for t in WORKLOADS[q].tables})
    all_referenced_files = [
        f for t in referenced_tables for f in table_files(data_dir, t)
    ]
    if args.cache == "warm":
        warm_files(all_referenced_files)
        require_warm_cache(all_referenced_files)

    runner = DuckDbRunner(data_dir, args.threads, args.timeout)
    results = {}
    for qname in query_names:
        workload = _resolve_workload(qname, scale_factor)
        q_files = [f for t in workload.tables for f in table_files(data_dir, t)]
        samples = []
        for rep in range(1 - args.warmups, args.repeats + 1):
            if args.cache == "cold":
                evict_files(q_files)
                require_cold_cache(q_files)
            elif rep > 0 and args.cache == "warm":
                require_warm_cache(q_files)
            sample = runner.profile(workload)
            if rep > 0:
                if args.cache == "warm":
                    require_warm_cache(q_files)
                samples.append(sample)

        op_names = sorted({op for s in samples for op in s["operator_timing_ms"]})
        op_medians = {
            op: statistics.median(s["operator_timing_ms"].get(op, 0.0) for s in samples)
            for op in op_names
        }
        totals = [s["total_operator_ms"] for s in samples]
        bytes_reads = [s["bytes_read"] for s in samples if s["bytes_read"] is not None]
        results[qname] = {
            "output_rows": samples[0]["output_rows"],
            "bytes_read_median": (
                int(statistics.median(bytes_reads)) if bytes_reads else None
            ),
            "total_operator_ms_median": statistics.median(totals),
            "total_operator_ms_min": min(totals),
            "total_operator_ms_max": max(totals),
            "operator_timing_ms_median": op_medians,
        }

    report = {
        "duckdb_version": duckdb.__version__,
        "host": platform.node(),
        "arch": platform.machine(),
        "kernel": platform.release(),
        "cpu_affinity": (
            sorted(os.sched_getaffinity(0))
            if hasattr(os, "sched_getaffinity")
            else None
        ),
        "threads": args.threads,
        "cache_regime": args.cache,
        "warmups": args.warmups,
        "repeats": args.repeats,
        "methodology": {
            "isolation": "fresh_process_and_connection",
            "execution": "con.execute(sql).fetchall()",
            "json_field": "operator[].timing summed in ms grouped by type",
            "aggregation": "median",
        },
        "queries": results,
    }
    if args.format == "markdown":
        print(
            f"DuckDB {report['duckdb_version']} operator profile on {report['host']} "
            f"(threads={args.threads}, cache={args.cache}, fresh process/connection, "
            f"warmups={args.warmups}, repeats={args.repeats}, median of operator[].timing by type)"
        )
        print()
        print(
            "| Query | Output rows | Bytes read | Total op ms (min-max) | Operator breakdown (median ms) |"
        )
        print("| --- | ---: | ---: | ---: | --- |")
        for qname, info in results.items():
            ops_str = ", ".join(
                f"`{op}`={ms:.1f}"
                for op, ms in info["operator_timing_ms_median"].items()
            )
            bytes_str = (
                f"{info['bytes_read_median']:,}"
                if info["bytes_read_median"] is not None
                else "—"
            )
            print(
                f"| `{qname}` | {info['output_rows']:,} | {bytes_str} | "
                f"{info['total_operator_ms_median']:.1f} "
                f"({info['total_operator_ms_min']:.1f}-{info['total_operator_ms_max']:.1f}) | "
                f"{ops_str} |"
            )
        return
    print(json.dumps(report, indent=2))


def positive_int(value: str) -> int:
    num = int(value)
    if num < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return num


def positive_float(value: str) -> float:
    num = float(value)
    if num <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return num


def positive_power_of_two(value: str) -> int:
    num = positive_int(value)
    if (num & (num - 1)) != 0:
        raise argparse.ArgumentTypeError("must be a power of two")
    return num


def memory_limit_arg(value: str) -> int:
    try:
        return parse_memory_limit(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from err


def main():
    parser = argparse.ArgumentParser(
        description="TPC-H Parquet benchmark suite (Stock DataFusion vs Morsel vs DuckDB vs ClickHouse)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="Generate deterministic TPC-H Parquet tables")
    gen.add_argument("path", type=Path)
    gen.add_argument(
        "--sf", type=positive_float, default=1.0, help="TPC-H scale factor"
    )
    gen.add_argument(
        "--row-group-size",
        type=positive_int,
        default=DEFAULT_ROW_GROUP_SIZE,
        help="Parquet row group size",
    )
    gen.add_argument(
        "--chunks",
        type=positive_power_of_two,
        default=None,
        help="DuckDB dbgen power-of-two chunk count (auto-scales for SF > 5 to bound peak RAM)",
    )

    info = sub.add_parser("info", help="Summarize an existing TPC-H Parquet dataset")
    info.add_argument("path", type=Path)

    ver = sub.add_parser("verify", help="Verify exact parity and morsel plans")
    ver.add_argument("path", type=Path)
    ver.add_argument("--runner", type=Path, required=True)
    ver.add_argument(
        "--clickhouse-bin",
        type=Path,
        default=None,
        help="Path to clickhouse or clickhouse-local binary (auto-discovered if omitted)",
    )
    ver.add_argument("--threads", type=positive_int, default=4)
    ver.add_argument("--timeout", type=positive_int, default=120)
    ver.add_argument(
        "--memory-limit",
        type=memory_limit_arg,
        default=None,
        help="Per-process engine memory limit (e.g. 4G, 4GiB, 512M, or raw bytes)",
    )
    ver.add_argument(
        "--spill-dir",
        type=Path,
        default=None,
        help="Directory for out-of-core spill/temp files",
    )
    ver.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record per-arm execution failures (e.g. ResourcesExhausted OOM) and continue",
    )
    ver.add_argument(
        "--queries",
        nargs="+",
        help="Queries (space/comma separated), 'all' (q1-q22), or 'morsel'",
    )
    ver.add_argument("--morsel-arms", nargs="+")
    ver.add_argument("--roadmap-arms", nargs="+")

    bench = sub.add_parser("bench", help="Run controlled 3-way/4-way TPC-H benchmark")
    bench.add_argument("path", type=Path)
    bench.add_argument("--runner", type=Path, required=True)
    bench.add_argument("--revision", required=True)
    bench.add_argument(
        "--clickhouse-bin",
        type=Path,
        default=None,
        help="Path to clickhouse or clickhouse-local binary (auto-discovered if omitted)",
    )
    bench.add_argument("--threads", type=positive_int, default=8)
    bench.add_argument("--timeout", type=positive_int, default=120)
    bench.add_argument(
        "--memory-limit",
        type=memory_limit_arg,
        default=None,
        help="Per-process engine memory limit (e.g. 4G, 4GiB, 512M, or raw bytes)",
    )
    bench.add_argument(
        "--spill-dir",
        type=Path,
        default=None,
        help="Directory for out-of-core spill/temp files",
    )
    bench.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Record per-arm execution failures (e.g. ResourcesExhausted OOM) and continue",
    )
    bench.add_argument(
        "--cache",
        choices=("warm", "cold", "none"),
        default="warm" if platform.system() == "Linux" else "none",
    )
    bench.add_argument("--warmups", type=int, default=1)
    bench.add_argument("--repeats", type=positive_int, default=5)
    bench.add_argument(
        "--queries",
        nargs="+",
        help="Queries (space/comma separated), 'all' (q1-q22), or 'morsel'",
    )
    bench.add_argument("--morsel-arms", nargs="+")
    bench.add_argument("--roadmap-arms", nargs="+")

    summ = sub.add_parser(
        "summarize", help="Print Markdown summary of a benchmark JSONL"
    )
    summ.add_argument("jsonl", type=Path)

    dprof = sub.add_parser(
        "duckdb-profile",
        help="Collect fresh-process DuckDB JSON operator timing breakdowns",
    )
    dprof.add_argument("path", type=Path)
    dprof.add_argument("--threads", type=positive_int, default=8)
    dprof.add_argument("--timeout", type=positive_int, default=120)
    dprof.add_argument(
        "--cache",
        choices=("warm", "cold", "none"),
        default="warm" if platform.system() == "Linux" else "none",
    )
    dprof.add_argument("--warmups", type=int, default=1)
    dprof.add_argument("--repeats", type=positive_int, default=7)
    dprof.add_argument(
        "--queries",
        nargs="+",
        help="Queries (space/comma separated), 'all' (q1-q22), or 'morsel'",
    )
    dprof.add_argument("--format", choices=("json", "markdown"), default="json")

    # Internal subprocess entrypoint for isolated DuckDB runs.
    dk = sub.add_parser("_duckdb-exec")
    dk.add_argument("operation", choices=("query", "measure", "profile"))
    dk.add_argument("threads", type=positive_int)
    dk.add_argument("data_dir", type=Path)
    dk.add_argument("tables_csv")
    dk.add_argument("sql")
    dk.add_argument("--memory-limit-bytes", type=positive_int, default=None)
    dk.add_argument("--spill-dir", type=Path, default=None)

    args = parser.parse_args()
    if args.command == "generate":
        resolved_chunks = (
            _default_generate_chunks(args.sf) if args.chunks is None else args.chunks
        )
        summary = generate(
            args.path, args.sf, args.row_group_size, chunks=resolved_chunks
        )
        print(
            json.dumps(
                {
                    "sf": args.sf,
                    "row_group_size": args.row_group_size,
                    "chunks": resolved_chunks,
                    "duckdb_version": duckdb.__version__,
                    "pyarrow_version": pa.__version__,
                    "tables": summary,
                },
                indent=2,
            )
        )
        return
    if args.command == "info":
        print(json.dumps(dataset_summary(args.path), indent=2))
        return
    if args.command == "verify":
        try:
            query_names = resolve_queries(args.queries, tuple(WORKLOADS.keys()))
            morsel_arms = resolve_arms(args.morsel_arms, DEFAULT_MORSEL_ARMS)
            roadmap_arms = resolve_arms(args.roadmap_arms, DEFAULT_ROADMAP_ARMS)
        except ValueError as err:
            parser.error(str(err))
        report = verify_suite(
            args.path,
            args.runner,
            args.threads,
            args.timeout,
            query_names,
            morsel_arms=morsel_arms,
            roadmap_arms=roadmap_arms,
            clickhouse_bin=args.clickhouse_bin,
            memory_limit_bytes=args.memory_limit,
            spill_dir=args.spill_dir,
            continue_on_error=args.continue_on_error,
        )
        print(json.dumps(report, indent=2))
        return
    if args.command == "bench":
        if args.warmups < 0:
            parser.error("--warmups must be non-negative")
        try:
            resolve_queries(args.queries, tuple(WORKLOADS.keys()))
            resolve_arms(args.morsel_arms, DEFAULT_MORSEL_ARMS)
            resolve_arms(args.roadmap_arms, DEFAULT_ROADMAP_ARMS)
        except ValueError as err:
            parser.error(str(err))
        run_bench(args)
        return
    if args.command == "summarize":
        summarize_jsonl(args.jsonl)
        return
    if args.command == "duckdb-profile":
        if args.warmups < 0:
            parser.error("--warmups must be non-negative")
        try:
            resolve_queries(args.queries, MORSEL_ADMITTED_QUERIES)
        except ValueError as err:
            parser.error(str(err))
        run_duckdb_profile(args)
        return
    if args.command == "_duckdb-exec":
        tables = [t.strip() for t in args.tables_csv.split(",") if t.strip()]
        _duckdb_exec(
            args.operation,
            args.threads,
            args.data_dir,
            tables,
            args.sql,
            memory_limit_bytes=args.memory_limit_bytes,
            spill_dir=args.spill_dir,
        )
        return


if __name__ == "__main__":
    main()
