// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! Tests for Materialized CTE & Common Subplan (Stage) CSE in the experimental
//! morsel DAG planner and executor (#228).

#![cfg(all(feature = "sql", feature = "parquet"))]

use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    ArrayRef, Date32Array, Decimal128Array, Int32Array, Int64Array, RecordBatch,
    StringArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::config::MorselMode;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::memory_pool::{FairSpillPool, GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::morsel::{MorselMetrics, MorselQueryPlanner};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable, execute_stream};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use futures::StreamExt;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;
use tokio::time::timeout;

fn days(year: i32, month: u32, day: u32) -> i32 {
    let y = year - i32::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400) as u32;
    let m = month;
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i32 - 719_468
}

fn write_parquet_table(
    dir: &TempDir,
    name: &str,
    batches: &[RecordBatch],
    max_rg_rows: usize,
) -> Result<String> {
    let table_dir = dir.path().join(name);
    std::fs::create_dir_all(&table_dir)?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(max_rg_rows))
        .build();
    for (idx, batch) in batches.iter().enumerate() {
        let path = table_dir.join(format!("{idx}.parquet"));
        let mut writer = ArrowWriter::try_new(
            File::create(path)?,
            batch.schema(),
            Some(props.clone()),
        )?;
        writer.write(batch)?;
        writer.close()?;
    }
    Ok(table_dir.to_string_lossy().into_owned())
}

fn stock_context(workers: usize, batch_size: usize) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = MorselMode::Off;
    SessionContext::new_with_config(config)
}

fn morsel_context(
    workers: usize,
    batch_size: usize,
    pushdown: bool,
    pool: Option<Arc<dyn MemoryPool>>,
    metrics: Option<Arc<MorselMetrics>>,
) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = MorselMode::Required;
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    config.options_mut().execution.parquet.reorder_filters = pushdown;
    config
        .options_mut()
        .optimizer
        .enable_dynamic_filter_pushdown = true;
    config
        .options_mut()
        .optimizer
        .enable_join_dynamic_filter_pushdown = true;
    if let Some(m) = metrics {
        config = config.with_extension(m);
    }
    let mut builder = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(workers).unwrap(),
        )));
    if let Some(pool) = pool {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .build_arc()
            .unwrap();
        builder = builder.with_runtime_env(runtime);
    }
    SessionContext::new_with_state(builder.build())
}

fn to_rows(batches: &[RecordBatch], sort: bool) -> Result<Vec<OwnedRow>> {
    let Some(first) = batches.iter().find(|b| b.num_rows() > 0) else {
        return Ok(Vec::new());
    };
    let fields = first
        .schema()
        .fields()
        .iter()
        .map(|f| SortField::new(f.data_type().clone()))
        .collect();
    let converter = RowConverter::new(fields)?;
    let mut out = Vec::new();
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let rows = converter.convert_columns(batch.columns())?;
        for row in rows.iter() {
            out.push(row.owned());
        }
    }
    if sort {
        out.sort();
    }
    Ok(out)
}

async fn assert_parity(
    stock: &SessionContext,
    native: &SessionContext,
    sql: &str,
    ordered: bool,
) -> Result<(Arc<dyn ExecutionPlan>, Vec<RecordBatch>)> {
    let plan = native.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(plan.name(), "MorselExec", "expected MorselExec for `{sql}`");
    let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
    let expected = stock.sql(sql).await?.collect().await?;
    assert_eq!(
        to_rows(&actual, !ordered)?,
        to_rows(&expected, !ordered)?,
        "result mismatch for `{sql}`"
    );
    Ok((plan, actual))
}

async fn wait_for_zero_reserved(pool: &Arc<dyn MemoryPool>) {
    timeout(Duration::from_secs(5), async {
        while pool.reserved() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap_or_else(|_| {
        panic!("MemoryPool leaked {} bytes", pool.reserved());
    });
}

fn build_q15_fixture() -> Result<(TempDir, String, String)> {
    let dir = TempDir::new()?;

    let lineitem_schema = Arc::new(Schema::new(vec![
        Field::new("l_suppkey", DataType::Int64, false),
        Field::new("l_extendedprice", DataType::Decimal128(15, 2), false),
        Field::new("l_discount", DataType::Decimal128(15, 2), false),
        Field::new("l_shipdate", DataType::Date32, false),
    ]));
    // 2 files × 4 row groups each (32 rows / RG) = 8 row groups total across 256 rows.
    let mut li_batches = Vec::new();
    for file_idx in 0..2i64 {
        let mut suppkeys = Vec::new();
        let mut prices = Vec::new();
        let mut discounts = Vec::new();
        let mut dates = Vec::new();
        for i in 0..128i64 {
            let supp = (i % 8) + 1;
            let in_window = (i % 2) == 0;
            suppkeys.push(supp);
            // Make supp 5 the clear revenue leader.
            let price = if supp == 5 {
                500_000 + file_idx * 10_000 + i * 100
            } else {
                10_000 + supp * 1_000 + i * 10
            };
            prices.push(price as i128);
            discounts.push(5i128);
            dates.push(if in_window {
                days(1996, 1, 1) + (i % 85) as i32
            } else {
                days(1995, 6, 1) + (i % 30) as i32
            });
        }
        li_batches.push(RecordBatch::try_new(
            Arc::clone(&lineitem_schema),
            vec![
                Arc::new(Int64Array::from(suppkeys)) as ArrayRef,
                Arc::new(Decimal128Array::from(prices).with_precision_and_scale(15, 2)?),
                Arc::new(
                    Decimal128Array::from(discounts).with_precision_and_scale(15, 2)?,
                ),
                Arc::new(Date32Array::from(dates)),
            ],
        )?);
    }

    let supplier_schema = Arc::new(Schema::new(vec![
        Field::new("s_suppkey", DataType::Int64, false),
        Field::new("s_name", DataType::Utf8, false),
        Field::new("s_address", DataType::Utf8, false),
        Field::new("s_phone", DataType::Utf8, false),
    ]));
    let supplier_batch = RecordBatch::try_new(
        supplier_schema,
        vec![
            Arc::new(Int64Array::from((1..=8).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (1..=8).map(|i| format!("Supplier#{i}")).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (1..=8).map(|i| format!("Addr#{i}")).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (1..=8).map(|i| format!("Phone#{i}")).collect::<Vec<_>>(),
            )),
        ],
    )?;

    let li_path = write_parquet_table(&dir, "lineitem", &li_batches, 32)?;
    let supp_path = write_parquet_table(&dir, "supplier", &[supplier_batch], 4)?;
    Ok((dir, li_path, supp_path))
}

#[tokio::test]
async fn q15_inlined_cte_executes_shared_stage_once_and_halves_scan_metrics() -> Result<()>
{
    let (_dir, li_path, supp_path) = build_q15_fixture()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 32);
    let native = morsel_context(
        4,
        32,
        false,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("supplier", &supp_path, ParquetReadOptions::default())
            .await?;
    }

    // Standard TPC-H Q15 (inlined non-MATERIALIZED CTE).
    let q15_sql = "
        WITH revenue0 (supplier_no, total_revenue) AS (
            SELECT
                l_suppkey,
                SUM(l_extendedprice * (1 - l_discount))
            FROM lineitem
            WHERE l_shipdate >= DATE '1996-01-01'
              AND l_shipdate < DATE '1996-01-01' + INTERVAL '3' MONTH
            GROUP BY l_suppkey
        )
        SELECT
            s_suppkey,
            s_name,
            s_address,
            s_phone,
            total_revenue
        FROM supplier, revenue0
        WHERE s_suppkey = supplier_no
          AND total_revenue = (SELECT MAX(total_revenue) FROM revenue0)
        ORDER BY s_suppkey
    ";

    let (plan, batches) = assert_parity(&stock, &native, q15_sql, true).await?;
    let total_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 1, "Q15 should return the single top supplier");

    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("(shared, consumers=2)"),
        "expected shared stage in Q15 EXPLAIN, got:\n{explain}"
    );
    assert_eq!(
        explain.matches("NativeParquet[lineitem").count(),
        1,
        "expected lineitem to be scanned ONCE in Q15, got:\n{explain}"
    );

    // 1 aggregate for shared revenue0 + 1 for MAX(total_revenue) = 2 (NOT 3).
    let agg_fins = plan
        .metrics()
        .and_then(|m| m.sum_by_name("aggregate_finalizations"))
        .map_or(0, |v| v.as_usize());
    assert_eq!(
        agg_fins, 2,
        "Q15 should execute revenue0 aggregate only once (total 2, not 3)"
    );

    // Verify per-stage metrics report lineitem row-group claims once (8 RGs, NOT 16).
    let runs = metrics.take_runs();
    assert_eq!(runs.len(), 1);
    let cse_claims: usize = runs[0]
        .iter()
        .filter(|m| {
            m.value().name() == "morsels_claimed"
                && m.labels()
                    .iter()
                    .any(|l| l.name() == "pipeline" && l.value().starts_with("cse_"))
        })
        .map(|m| m.value().as_usize())
        .sum();
    assert_eq!(
        cse_claims, 8,
        "expected 8 lineitem row groups claimed once on shared cse stage, got {cse_claims}"
    );

    // Compare bytes_scanned against a single standalone scan of revenue0.
    let single_sql = "
        SELECT l_suppkey, SUM(l_extendedprice * (1 - l_discount))
        FROM lineitem
        WHERE l_shipdate >= DATE '1996-01-01'
          AND l_shipdate < DATE '1996-01-01' + INTERVAL '3' MONTH
        GROUP BY l_suppkey
    ";
    let single_plan = native.sql(single_sql).await?.create_physical_plan().await?;
    let _ = collect(Arc::clone(&single_plan), native.task_ctx()).await?;
    let q15_bytes = plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());
    let single_bytes = single_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());
    let supp_plan = native
        .sql("SELECT s_suppkey, s_name, s_address, s_phone FROM supplier")
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&supp_plan), native.task_ctx()).await?;
    let supp_bytes = supp_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());
    assert!(
        single_bytes > 0 && q15_bytes <= single_bytes + supp_bytes,
        "Q15 bytes_scanned ({q15_bytes}) should not exceed single lineitem ({single_bytes}) + supplier ({supp_bytes})"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn q11_duplicate_filtered_join_shares_stage_once() -> Result<()> {
    let dir = TempDir::new()?;

    let nation_schema = Arc::new(Schema::new(vec![
        Field::new("n_nationkey", DataType::Int64, false),
        Field::new("n_name", DataType::Utf8, false),
    ]));
    let nation_batch = RecordBatch::try_new(
        nation_schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 7])) as ArrayRef,
            Arc::new(StringArray::from(vec!["FRANCE", "BRAZIL", "GERMANY"])),
        ],
    )?;

    let supplier_schema = Arc::new(Schema::new(vec![
        Field::new("s_suppkey", DataType::Int64, false),
        Field::new("s_nationkey", DataType::Int64, false),
    ]));
    let supplier_batch = RecordBatch::try_new(
        supplier_schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 3, 4, 5, 6])) as ArrayRef,
            Arc::new(Int64Array::from(vec![7, 1, 7, 2, 7, 1])),
        ],
    )?;

    let partsupp_schema = Arc::new(Schema::new(vec![
        Field::new("ps_partkey", DataType::Int64, false),
        Field::new("ps_suppkey", DataType::Int64, false),
        Field::new("ps_availqty", DataType::Int32, false),
        Field::new("ps_supplycost", DataType::Decimal128(15, 2), false),
    ]));
    let mut ps_partkeys = Vec::new();
    let mut ps_suppkeys = Vec::new();
    let mut ps_qtys = Vec::new();
    let mut ps_costs = Vec::new();
    for i in 0..64i64 {
        ps_partkeys.push((i % 8) + 1);
        ps_suppkeys.push((i % 6) + 1);
        ps_qtys.push(10 + (i as i32 % 5) * 10);
        ps_costs.push(((i % 8) + 1) as i128 * 10_000);
    }
    let partsupp_batch = RecordBatch::try_new(
        partsupp_schema,
        vec![
            Arc::new(Int64Array::from(ps_partkeys)) as ArrayRef,
            Arc::new(Int64Array::from(ps_suppkeys)),
            Arc::new(Int32Array::from(ps_qtys)),
            Arc::new(Decimal128Array::from(ps_costs).with_precision_and_scale(15, 2)?),
        ],
    )?;

    let nation_path = write_parquet_table(&dir, "nation", &[nation_batch], 4)?;
    let supplier_path = write_parquet_table(&dir, "supplier", &[supplier_batch], 4)?;
    let partsupp_path = write_parquet_table(&dir, "partsupp", &[partsupp_batch], 16)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 16);
    let native = morsel_context(4, 16, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("nation", &nation_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("supplier", &supplier_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("partsupp", &partsupp_path, ParquetReadOptions::default())
            .await?;
    }

    let q11_sql = "
        SELECT
            ps_partkey,
            SUM(ps_supplycost * ps_availqty) AS value
        FROM partsupp, supplier, nation
        WHERE ps_suppkey = s_suppkey
          AND s_nationkey = n_nationkey
          AND n_name = 'GERMANY'
        GROUP BY ps_partkey
        HAVING SUM(ps_supplycost * ps_availqty) > (
            SELECT SUM(ps_supplycost * ps_availqty) * 0.1
            FROM partsupp, supplier, nation
            WHERE ps_suppkey = s_suppkey
              AND s_nationkey = n_nationkey
              AND n_name = 'GERMANY'
        )
        ORDER BY value DESC
    ";

    let (plan, _) = assert_parity(&stock, &native, q11_sql, true).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("(shared, consumers=2)"),
        "expected shared join stage in Q11 EXPLAIN, got:\n{explain}"
    );
    assert_eq!(
        explain.matches("NativeParquet[partsupp").count(),
        1,
        "expected partsupp to be scanned ONCE in Q11, got:\n{explain}"
    );
    let join_builds = plan
        .metrics()
        .and_then(|m| m.sum_by_name("join_build_finalizations"))
        .map_or(0, |v| v.as_usize());
    assert_eq!(
        join_builds, 2,
        "Q11 should build supplier and nation once each (total 2, not 4)"
    );
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn explicit_materialized_cte_and_multi_consumer_fanout_2_and_3_consumers()
-> Result<()> {
    let (_dir, li_path, supp_path) = build_q15_fixture()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, false, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.sql("SET datafusion.sql_parser.dialect = 'PostgreSQL'")
            .await?
            .collect()
            .await?;
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("supplier", &supp_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Explicit WITH ... AS MATERIALIZED with 3 consumers (main + 2 scalar subqueries).
    let mat_3_sql = "
        WITH rev AS MATERIALIZED (
            SELECT l_suppkey AS sno, SUM(l_extendedprice) AS total
            FROM lineitem
            GROUP BY l_suppkey
        )
        SELECT sno, total
        FROM rev
        WHERE total >= (SELECT MIN(total) FROM rev)
          AND total <= (SELECT MAX(total) FROM rev)
        ORDER BY sno
    ";
    let (plan, _) = assert_parity(&stock, &native, mat_3_sql, true).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("Stage cte_rev (shared, consumers=3)"),
        "expected 3-consumer shared cte_rev stage, got:\n{explain}"
    );
    // 1 for cte_rev + 1 for MIN + 1 for MAX = 3.
    let agg_fins = plan
        .metrics()
        .and_then(|m| m.sum_by_name("aggregate_finalizations"))
        .map_or(0, |v| v.as_usize());
    assert_eq!(agg_fins, 3);

    // Concurrent execution of the same Arc<MorselExec> across 3 tasks.
    let expected = stock.sql(mat_3_sql).await?.collect().await?;
    let (r1, r2, r3) = tokio::try_join!(
        collect(Arc::clone(&plan), native.task_ctx()),
        collect(Arc::clone(&plan), native.task_ctx()),
        collect(Arc::clone(&plan), native.task_ctx()),
    )?;
    for r in [&r1, &r2, &r3] {
        assert_eq!(to_rows(r, false)?, to_rows(&expected, false)?);
    }

    // 2. Non-materialized inlined 3-way self-join over identical grouped aggregate.
    let inlined_3_sql = "
        WITH rev AS (
            SELECT l_suppkey AS sno, SUM(l_extendedprice) AS total
            FROM lineitem
            GROUP BY l_suppkey
        )
        SELECT a.sno, a.total, b.total AS b_total, c.total AS c_total
        FROM rev a
        JOIN rev b ON a.sno = b.sno
        JOIN rev c ON a.sno = c.sno
        ORDER BY a.sno
    ";
    let (plan3, _) = assert_parity(&stock, &native, inlined_3_sql, true).await?;
    let explain3 = displayable(plan3.as_ref()).indent(false).to_string();
    assert!(
        explain3.contains("(shared, consumers=3)"),
        "expected 3-consumer shared CSE stage, got:\n{explain3}"
    );
    assert_eq!(
        explain3.matches("NativeParquet[lineitem").count(),
        1,
        "expected lineitem scanned once for 3-way self-join, got:\n{explain3}"
    );
    let agg_fins3 = plan3
        .metrics()
        .and_then(|m| m.sum_by_name("aggregate_finalizations"))
        .map_or(0, |v| v.as_usize());
    assert_eq!(agg_fins3, 1);

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn subquery_alias_and_output_alias_differences_still_deduplicate() -> Result<()> {
    let (_dir, li_path, _) = build_q15_fixture()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, false, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT left_side.k1, left_side.rev_a, right_side.rev_b
        FROM (
            SELECT l_suppkey AS k1, SUM(l_extendedprice) AS rev_a
            FROM lineitem
            WHERE l_shipdate >= DATE '1996-01-01'
            GROUP BY l_suppkey
        ) left_side
        JOIN (
            SELECT l_suppkey AS k2, SUM(l_extendedprice) AS rev_b
            FROM lineitem
            WHERE l_shipdate >= DATE '1996-01-01'
            GROUP BY l_suppkey
        ) right_side
        ON left_side.k1 = right_side.k2
        ORDER BY left_side.k1
    ";
    let (plan, batches) = assert_parity(&stock, &native, sql, true).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("(shared, consumers=2)"),
        "expected aliased identical subplans to share a stage, got:\n{explain}"
    );
    assert_eq!(explain.matches("NativeParquet[lineitem").count(), 1);
    assert_eq!(
        batches[0]
            .schema()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect::<Vec<_>>(),
        vec!["k1", "rev_a", "rev_b"]
    );
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn volatile_expressions_are_not_deduplicated() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from((0..64).map(|i| i % 4).collect::<Vec<_>>()))
                as ArrayRef,
            Arc::new(Int64Array::from((0..64).collect::<Vec<_>>())),
        ],
    )?;
    let mem = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);

    let native = morsel_context(4, 16, false, None, None);
    native
        .sql("SET datafusion.sql_parser.dialect = 'PostgreSQL'")
        .await?
        .collect()
        .await?;
    native.register_table("t", mem)?;

    // Inlined volatile subplans must NOT be deduplicated!
    let volatile_sql = "
        SELECT a.k, a.r AS r1, b.r AS r2
        FROM (SELECT k, SUM(CAST(v AS DOUBLE) + random()) AS r FROM t GROUP BY k) a
        JOIN (SELECT k, SUM(CAST(v AS DOUBLE) + random()) AS r FROM t GROUP BY k) b
          ON a.k = b.k
        ORDER BY a.k
    ";
    let plan = native
        .sql(volatile_sql)
        .await?
        .create_physical_plan()
        .await?;
    assert_eq!(plan.name(), "MorselExec");
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "volatile subplan must NOT be deduplicated, got:\n{explain}"
    );
    let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
    let agg_fins = plan
        .metrics()
        .and_then(|m| m.sum_by_name("aggregate_finalizations"))
        .map_or(0, |v| v.as_usize());
    assert_eq!(
        agg_fins, 2,
        "both volatile subplans must execute independently"
    );
    // Verify r1 != r2 on at least one row (probability of collision is ~0).
    let mut any_diff = false;
    for b in &batches {
        let r1 = b
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        let r2 = b
            .column(2)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        for i in 0..b.num_rows() {
            if (r1.value(i) - r2.value(i)).abs() > 1e-12 {
                any_diff = true;
            }
        }
    }
    assert!(
        any_diff,
        "independent volatile random() aggregates should produce distinct values"
    );

    // By contrast, an explicit WITH ... AS MATERIALIZED CTE DOES materialize random() once.
    let explicit_mat_sql = "
        WITH c AS MATERIALIZED (
            SELECT k, SUM(CAST(v AS DOUBLE) + random()) AS r FROM t GROUP BY k
        )
        SELECT a.k, a.r AS r1, b.r AS r2
        FROM c a
        JOIN c b ON a.k = b.k
        ORDER BY a.k
    ";
    let mat_plan = native
        .sql(explicit_mat_sql)
        .await?
        .create_physical_plan()
        .await?;
    assert_eq!(mat_plan.name(), "MorselExec");
    let mat_batches = collect(Arc::clone(&mat_plan), native.task_ctx()).await?;
    for b in &mat_batches {
        let r1 = b
            .column(1)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        let r2 = b
            .column(2)
            .as_any()
            .downcast_ref::<arrow::array::Float64Array>()
            .unwrap();
        for i in 0..b.num_rows() {
            assert_eq!(
                r1.value(i),
                r2.value(i),
                "explicit MATERIALIZED CTE must return identical values to all consumers"
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn multi_consumer_dynamic_join_filter_isolation_prevents_corruption() -> Result<()>
{
    let dir = TempDir::new()?;

    // Multi-RG Parquet `fact` table with sorted keys 1..=200 across 10 RGs of 20 rows
    // so Parquet row-group pruning + dynamic join filters would aggressively prune
    // keys > 20 if a selective consumer's filter ever leaked into the shared stage!
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let fact_batch = RecordBatch::try_new(
        Arc::clone(&fact_schema),
        vec![
            Arc::new(Int64Array::from((1..=200).collect::<Vec<_>>())) as ArrayRef,
            // Key 200 has the largest value (200_000), key 1 has small value (1_000).
            Arc::new(Int64Array::from(
                (1..=200).map(|k| k * 1_000).collect::<Vec<_>>(),
            )),
        ],
    )?;

    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 199, 200])) as ArrayRef,
            Arc::new(StringArray::from(vec!["LOW", "OTHER", "OTHER", "HIGH"])),
        ],
    )?;

    let fact_path = write_parquet_table(&dir, "fact", &[fact_batch], 20)?;
    let dim_path = write_parquet_table(&dir, "dim", &[dim_batch], 4)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    // Enable full Parquet pushdown + dynamic join filter pushdown!
    let native = morsel_context(4, 32, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.sql("SET datafusion.sql_parser.dialect = 'PostgreSQL'")
            .await?
            .collect()
            .await?;
        ctx.register_parquet("fact", &fact_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("dim", &dim_path, ParquetReadOptions::default())
            .await?;
    }

    // Case 1: Inlined CSE shared stage where Consumer 1 joins with highly selective
    // `dim WHERE tag = 'LOW'` (only k=1!) and Consumer 2 reads unfiltered MAX(total)
    // (at k=200!). If k=1 leaked into the shared stage, MAX(total) would be 1_000
    // instead of 200_000!
    let sql_inlined = "
        WITH agg AS (
            SELECT k, SUM(v) AS total FROM fact GROUP BY k
        )
        SELECT a.k, a.total, (SELECT MAX(total) FROM agg) AS global_max
        FROM agg a
        JOIN dim d ON a.k = d.dk
        WHERE d.tag = 'LOW'
        ORDER BY a.k
    ";
    let (plan1, batches1) = assert_parity(&stock, &native, sql_inlined, true).await?;
    let explain1 = displayable(plan1.as_ref()).indent(false).to_string();
    assert!(
        explain1.contains("(shared, consumers=2)"),
        "expected shared stage in Case 1, got:\n{explain1}"
    );
    assert_eq!(explain1.matches("NativeParquet[fact").count(), 1);
    let max_val = batches1[0]
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(max_val, 200_000);

    // Case 2: Two consumers with DISJOINT selective dynamic join filters (tag='LOW' -> k=1
    // vs tag='HIGH' -> k=200) reading the SAME shared stage!
    let sql_disjoint = "
        WITH agg AS (
            SELECT k, SUM(v) AS total FROM fact GROUP BY k
        )
        SELECT l.k AS low_k, l.total AS low_v, h.k AS high_k, h.total AS high_v
        FROM (SELECT a.k, a.total FROM agg a JOIN dim d ON a.k = d.dk WHERE d.tag = 'LOW') l
        JOIN (SELECT a.k, a.total FROM agg a JOIN dim d ON a.k = d.dk WHERE d.tag = 'HIGH') h
          ON l.total < h.total
    ";
    let (plan2, batches2) = assert_parity(&stock, &native, sql_disjoint, true).await?;
    let explain2 = displayable(plan2.as_ref()).indent(false).to_string();
    assert!(
        explain2.contains("(shared, consumers=2)"),
        "expected shared stage in Case 2, got:\n{explain2}"
    );
    assert_eq!(explain2.matches("NativeParquet[fact").count(), 1);
    assert_eq!(batches2.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);

    // Case 3: Explicit MATERIALIZED CTE with selective join + unfiltered consumer.
    let sql_mat = "
        WITH agg AS MATERIALIZED (
            SELECT k, SUM(v) AS total FROM fact GROUP BY k
        )
        SELECT a.k, a.total, (SELECT MAX(total) FROM agg) AS global_max
        FROM agg a
        JOIN dim d ON a.k = d.dk
        WHERE d.tag = 'LOW'
        ORDER BY a.k
    ";
    let (plan3, batches3) = assert_parity(&stock, &native, sql_mat, true).await?;
    let explain3 = displayable(plan3.as_ref()).indent(false).to_string();
    assert!(
        explain3.contains("Stage cte_agg (shared, consumers=2)"),
        "expected shared cte_agg stage in Case 3, got:\n{explain3}"
    );
    let max_val3 = batches3[0]
        .column(2)
        .as_any()
        .downcast_ref::<Int64Array>()
        .unwrap()
        .value(0);
    assert_eq!(max_val3, 200_000);

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn single_consumer_cross_aggregate_dynamic_pushdown_preserved() -> Result<()> {
    // Q17 shape: single-consumer grouped Aggregate over multi-RG Parquet `lineitem`
    // joined with selective `part` must still push dynamic filter across StageSource!
    let dir = TempDir::new()?;
    let li_schema = Arc::new(Schema::new(vec![
        Field::new("l_partkey", DataType::Int64, false),
        Field::new("l_quantity", DataType::Int64, false),
        Field::new("l_extendedprice", DataType::Int64, false),
    ]));
    // 10 row groups of 20 rows each, sorted by l_partkey 1..=200.
    let li_batch = RecordBatch::try_new(
        li_schema,
        vec![
            Arc::new(Int64Array::from((1..=200).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int64Array::from(vec![10; 200])),
            Arc::new(Int64Array::from(vec![100; 200])),
        ],
    )?;
    let part_schema = Arc::new(Schema::new(vec![
        Field::new("p_partkey", DataType::Int64, false),
        Field::new("p_brand", DataType::Utf8, false),
    ]));
    let part_batch = RecordBatch::try_new(
        part_schema,
        vec![
            Arc::new(Int64Array::from(vec![1, 2, 100, 200])) as ArrayRef,
            Arc::new(StringArray::from(vec![
                "Brand#23", "Other", "Other", "Other",
            ])),
        ],
    )?;
    let li_path = write_parquet_table(&dir, "lineitem", &[li_batch], 20)?;
    let part_path = write_parquet_table(&dir, "part", &[part_batch], 4)?;

    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, true, None, Some(Arc::clone(&metrics)));
    for ctx in [&stock, &native] {
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("part", &part_path, ParquetReadOptions::default())
            .await?;
    }

    let q17_shape = "
        SELECT SUM(l_extendedprice) AS total
        FROM lineitem, part
        WHERE p_partkey = l_partkey
          AND p_brand = 'Brand#23'
          AND l_quantity <= (
              SELECT AVG(l_quantity) FROM lineitem WHERE l_partkey = p_partkey
          )
    ";
    let (plan, _) = assert_parity(&stock, &native, q17_shape, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "single-consumer Q17 stage must not be marked shared:\n{explain}"
    );
    // With cross-Aggregate dynamic pushdown active, stage_0 prunes 9 of 10 RGs
    // (claims strictly < 10 RGs!).
    let runs = metrics.take_runs();
    assert_eq!(runs.len(), 1);
    let stage0_claims: usize = runs[0]
        .iter()
        .filter(|m| {
            m.value().name() == "morsels_claimed"
                && m.labels()
                    .iter()
                    .any(|l| l.name() == "pipeline" && l.value() == "stage_0")
        })
        .map(|m| m.value().as_usize())
        .sum();
    assert!(
        stage0_claims < 10,
        "expected Q17 single-consumer stage_0 to prune row groups via dynamic filter, claimed {stage0_claims}/10"
    );
    Ok(())
}

#[tokio::test]
async fn shared_stage_memory_pool_oom_error_and_cancellation_cleanup() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // ~1.5 MB of unique group strings across 4096 groups so materializing the shared
    // stage exceeds a tiny 256 KB GreedyMemoryPool!
    let n = 4096i64;
    let payload: Vec<String> = (0..n).map(|i| format!("bad_{i:0>252}")).collect();
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(payload)),
        ],
    )?;
    let path = write_parquet_table(&dir, "big", &[batch], 512)?;

    let cse_sql = "
        WITH g AS (
            SELECT k, MAX(payload) AS p FROM big GROUP BY k
        )
        SELECT a.k, a.p
        FROM g a
        JOIN g b ON a.k = b.k
        ORDER BY a.k
    ";

    // 1. Tiny pool -> OOM cleanly without hanging or leaking.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
    let tiny_ctx = morsel_context(4, 256, false, Some(Arc::clone(&tiny_pool)), None);
    tiny_ctx
        .register_parquet("big", &path, ParquetReadOptions::default())
        .await?;
    let oom_plan = tiny_ctx.sql(cse_sql).await?.create_physical_plan().await?;
    let oom_res = timeout(
        Duration::from_secs(10),
        collect(oom_plan, tiny_ctx.task_ctx()),
    )
    .await
    .expect("OOM must not hang");
    assert!(
        matches!(oom_res, Err(DataFusionError::ResourcesExhausted(_))),
        "expected ResourcesExhausted, got: {oom_res:?}"
    );
    wait_for_zero_reserved(&tiny_pool).await;

    // 2. Early drop / cancellation mid-execution -> clean abort & 0 leaked bytes.
    let ok_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let ok_ctx = morsel_context(4, 64, false, Some(Arc::clone(&ok_pool)), None);
    ok_ctx
        .register_parquet("big", &path, ParquetReadOptions::default())
        .await?;
    let cancel_plan = ok_ctx.sql(cse_sql).await?.create_physical_plan().await?;
    {
        let mut stream = execute_stream(Arc::clone(&cancel_plan), ok_ctx.task_ctx())?;
        // Poll one batch then drop immediately.
        let _ = stream.next().await;
    }
    wait_for_zero_reserved(&ok_pool).await;

    // Drop before first poll.
    {
        let stream = execute_stream(Arc::clone(&cancel_plan), ok_ctx.task_ctx())?;
        drop(stream);
    }
    wait_for_zero_reserved(&ok_pool).await;

    // 3. Mid-execution runtime error inside shared stage (CAST invalid string to INT) ->
    //    both consumers abort cleanly with error, no hang, 0 leaked bytes.
    let err_sql = "
        WITH bad AS (
            SELECT k, MAX(CAST(payload AS BIGINT)) AS p FROM big GROUP BY k
        )
        SELECT a.k, a.p
        FROM bad a
        WHERE a.p = (SELECT MAX(p) FROM bad)
    ";
    let err_plan = ok_ctx.sql(err_sql).await?.create_physical_plan().await?;
    let err_res = timeout(
        Duration::from_secs(10),
        collect(err_plan, ok_ctx.task_ctx()),
    )
    .await
    .expect("error inside shared stage must not hang");
    assert!(
        err_res.is_err(),
        "expected execution error from invalid CAST"
    );
    wait_for_zero_reserved(&ok_pool).await;

    Ok(())
}

#[tokio::test]
async fn nested_multi_level_cse_and_deduplicated_scalar_subquery() -> Result<()> {
    let (_dir, li_path, _) = build_q15_fixture()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, false, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Nested multi-level CSE: `a` shared inside `b`, and `b` shared in outer query.
    let nested_sql = "
        WITH a AS (
            SELECT l_suppkey AS k, SUM(l_extendedprice) AS rev
            FROM lineitem
            GROUP BY l_suppkey
        ),
        b AS (
            SELECT x.k, x.rev + y.rev AS doubled
            FROM a x
            JOIN a y ON x.k = y.k
        )
        SELECT b1.k, b1.doubled, b2.doubled AS doubled2
        FROM b b1
        JOIN b b2 ON b1.k = b2.k
        ORDER BY b1.k
    ";
    let (nested_plan, _) = assert_parity(&stock, &native, nested_sql, true).await?;
    let explain = displayable(nested_plan.as_ref()).indent(false).to_string();
    assert_eq!(
        explain.matches("NativeParquet[lineitem").count(),
        1,
        "nested multi-level CSE should scan lineitem only once, got:\n{explain}"
    );
    assert_eq!(
        nested_plan
            .metrics()
            .and_then(|m| m.sum_by_name("aggregate_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1,
        "inner aggregate `a` should execute only once"
    );

    // 2. Identical scalar subquery referenced twice in WHERE is already deduplicated
    //    by SubqueryIndex (must execute aggregate once and produce exact parity).
    let repeated_sq = "
        SELECT l_suppkey
        FROM lineitem
        WHERE l_extendedprice >= (SELECT AVG(l_extendedprice) FROM lineitem)
          AND l_extendedprice <= (SELECT AVG(l_extendedprice) FROM lineitem) * 10
        ORDER BY l_suppkey
    ";
    let (sq_plan, _) = assert_parity(&stock, &native, repeated_sq, true).await?;
    assert_eq!(
        sq_plan
            .metrics()
            .and_then(|m| m.sum_by_name("aggregate_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1,
        "repeated identical scalar subquery should execute only once"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn distinct_topn_empty_shared_stage_and_subset_before_superset_join_cse()
-> Result<()> {
    let (_dir, li_path, supp_path) = build_q15_fixture()?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("lineitem", &li_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("supplier", &supp_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Duplicate DISTINCT subplan shares a single stage.
    let distinct_sql = "
        WITH d AS (
            SELECT DISTINCT l_suppkey FROM lineitem WHERE l_shipdate >= DATE '1996-01-01'
        )
        SELECT a.l_suppkey, (SELECT COUNT(*) FROM d) AS total_distinct
        FROM d a
        ORDER BY a.l_suppkey
    ";
    let (d_plan, _) = assert_parity(&stock, &native, distinct_sql, true).await?;
    let d_explain = displayable(d_plan.as_ref()).indent(false).to_string();
    assert!(
        d_explain.contains("(shared, consumers=2)"),
        "expected duplicate DISTINCT to share a stage, got:\n{d_explain}"
    );
    assert_eq!(d_explain.matches("NativeParquet[lineitem").count(), 1);

    // 2. Duplicate TopN (ORDER BY ... LIMIT) subplan shares a single stage.
    let topn_sql = "
        WITH top3 AS (
            SELECT s_suppkey, s_name FROM supplier ORDER BY s_suppkey DESC LIMIT 3
        )
        SELECT a.s_suppkey, a.s_name, b.s_name AS b_name
        FROM top3 a
        JOIN top3 b ON a.s_suppkey = b.s_suppkey
        ORDER BY a.s_suppkey
    ";
    let (t_plan, _) = assert_parity(&stock, &native, topn_sql, true).await?;
    let t_explain = displayable(t_plan.as_ref()).indent(false).to_string();
    assert!(
        t_explain.contains("(shared, consumers=2)"),
        "expected duplicate TopN to share a stage, got:\n{t_explain}"
    );
    assert_eq!(t_explain.matches("NativeParquet[supplier").count(), 1);

    // 3. Empty shared stage (0 rows) feeding 2 consumers + empty-build short-circuit.
    let empty_sql = "
        WITH empty_rev AS (
            SELECT l_suppkey AS sno, SUM(l_extendedprice) AS total
            FROM lineitem
            WHERE l_shipdate > DATE '2099-01-01'
            GROUP BY l_suppkey
        )
        SELECT a.sno, a.total, b.total AS b_total
        FROM empty_rev a
        JOIN empty_rev b ON a.sno = b.sno
    ";
    let (e_plan, e_batches) = assert_parity(&stock, &native, empty_sql, false).await?;
    let e_explain = displayable(e_plan.as_ref()).indent(false).to_string();
    assert!(
        e_explain.contains("(shared, consumers=2)"),
        "expected empty duplicate aggregate to share a stage, got:\n{e_explain}"
    );
    assert_eq!(
        e_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        0
    );

    // 4. Projection-subsumed Join CSE where the NARROWER (subset) branch is on
    //    the LEFT (visited first) and the WIDER (superset) branch is on the RIGHT!
    let subset_first_sql = "
        SELECT a.s_suppkey, a.sum_p, b.s_name, b.sum_p AS sum_p2
        FROM (
            SELECT s.s_suppkey, SUM(l.l_extendedprice) AS sum_p
            FROM lineitem l
            JOIN supplier s ON l.l_suppkey = s.s_suppkey
            WHERE l.l_shipdate >= DATE '1996-01-01'
            GROUP BY s.s_suppkey
        ) a
        JOIN (
            SELECT s.s_suppkey, s.s_name, SUM(l.l_extendedprice) AS sum_p
            FROM lineitem l
            JOIN supplier s ON l.l_suppkey = s.s_suppkey
            WHERE l.l_shipdate >= DATE '1996-01-01'
            GROUP BY s.s_suppkey, s.s_name
        ) b ON a.s_suppkey = b.s_suppkey
        ORDER BY a.s_suppkey
    ";
    let (s_plan, _) = assert_parity(&stock, &native, subset_first_sql, true).await?;
    let s_explain = displayable(s_plan.as_ref()).indent(false).to_string();
    assert!(
        s_explain.contains("(shared, consumers=2)"),
        "expected subset-before-superset Join CSE to share a stage, got:\n{s_explain}"
    );
    assert_eq!(
        s_explain.matches("NativeParquet[lineitem").count(),
        1,
        "expected lineitem scanned once in subset-before-superset Join CSE, got:\n{s_explain}"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn trivially_true_union_tag_filter_does_not_materialize_unfiltered_join_under_selective_dim()
-> Result<()> {
    // Regression test for TPC-DS Q4/Q11/Q74: pushing a literal tag filter
    // (`sale_type = 's'`) through `UNION ALL` eliminates the other branch but
    // leaves `partial_filters=[Boolean(true)]` on the surviving `customer`
    // scan. That trivially-true filter must NOT fool Join CSE into
    // materializing the unfiltered `customer ⋈ store_sales` join and blocking
    // per-consumer `date_dim` (`d_year = 2001` vs `d_year = 2002`) dynamic
    // join filter pruning.
    let dir = TempDir::new()?;

    let cust_schema = Arc::new(Schema::new(vec![
        Field::new("c_customer_sk", DataType::Int64, false),
        Field::new("c_customer_id", DataType::Utf8, false),
    ]));
    let cust_batch = RecordBatch::try_new(
        cust_schema,
        vec![
            Arc::new(Int64Array::from((1..=20).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (1..=20).map(|i| format!("CUST_{i:02}")).collect::<Vec<_>>(),
            )),
        ],
    )?;

    // 10 years (2000..=2009), 10 date keys per year -> 100 date_dim rows.
    let date_schema = Arc::new(Schema::new(vec![
        Field::new("d_date_sk", DataType::Int64, false),
        Field::new("d_year", DataType::Int32, false),
    ]));
    let date_batch = RecordBatch::try_new(
        date_schema,
        vec![
            Arc::new(Int64Array::from((0..100).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..100).map(|d| 2000 + (d / 10)).collect::<Vec<_>>(),
            )),
        ],
    )?;

    // 10 row groups of 20 rows each, sorted by date_sk so each year occupies
    // exactly 1 row group (10% of the fact table).
    let make_sales = |cust_col: &str, date_col: &str, amt_col: &str, scale: i64| {
        let schema = Arc::new(Schema::new(vec![
            Field::new(cust_col, DataType::Int64, false),
            Field::new(date_col, DataType::Int64, false),
            Field::new(amt_col, DataType::Int64, false),
        ]));
        let mut csk = Vec::with_capacity(200);
        let mut dsk = Vec::with_capacity(200);
        let mut amt = Vec::with_capacity(200);
        for year_idx in 0..10i64 {
            for r in 0..20i64 {
                csk.push((r % 20) + 1);
                dsk.push(year_idx * 10 + (r % 10));
                amt.push(scale * (year_idx + 1) * (r + 1));
            }
        }
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(csk)) as ArrayRef,
                Arc::new(Int64Array::from(dsk)),
                Arc::new(Int64Array::from(amt)),
            ],
        )
    };
    let ss_batch = make_sales("ss_customer_sk", "ss_sold_date_sk", "ss_amt", 10)?;
    let ws_batch = make_sales("ws_customer_sk", "ws_sold_date_sk", "ws_amt", 20)?;

    let cust_path = write_parquet_table(&dir, "customer", &[cust_batch], 20)?;
    let date_path = write_parquet_table(&dir, "date_dim", &[date_batch], 100)?;
    let ss_path = write_parquet_table(&dir, "store_sales", &[ss_batch], 20)?;
    let ws_path = write_parquet_table(&dir, "web_sales", &[ws_batch], 20)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 32);
    let native = morsel_context(
        4,
        32,
        true,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("customer", &cust_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("date_dim", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("web_sales", &ws_path, ParquetReadOptions::default())
            .await?;
    }

    let union_cte_sql = "
        WITH year_total AS (
            SELECT c_customer_id AS cid, d_year AS dyear, SUM(ss_amt) AS total, 's' AS sale_type
            FROM customer, store_sales, date_dim
            WHERE c_customer_sk = ss_customer_sk
              AND ss_sold_date_sk = d_date_sk
            GROUP BY c_customer_id, d_year
            UNION ALL
            SELECT c_customer_id AS cid, d_year AS dyear, SUM(ws_amt) AS total, 'w' AS sale_type
            FROM customer, web_sales, date_dim
            WHERE c_customer_sk = ws_customer_sk
              AND ws_sold_date_sk = d_date_sk
            GROUP BY c_customer_id, d_year
        )
        SELECT t1.cid, t1.total AS y1, t2.total AS y2
        FROM year_total t1, year_total t2
        WHERE t1.cid = t2.cid
          AND t1.sale_type = 's'
          AND t2.sale_type = 's'
          AND t1.dyear = 2001
          AND t2.dyear = 2002
        ORDER BY t1.cid
    ";

    let direct_sql = "
        SELECT t1.cid, t1.total AS y1, t2.total AS y2
        FROM (
            SELECT c_customer_id AS cid, SUM(ss_amt) AS total
            FROM customer, store_sales, date_dim
            WHERE c_customer_sk = ss_customer_sk
              AND ss_sold_date_sk = d_date_sk
              AND d_year = 2001
            GROUP BY c_customer_id
        ) t1
        JOIN (
            SELECT c_customer_id AS cid, SUM(ss_amt) AS total
            FROM customer, store_sales, date_dim
            WHERE c_customer_sk = ss_customer_sk
              AND ss_sold_date_sk = d_date_sk
              AND d_year = 2002
            GROUP BY c_customer_id
        ) t2 ON t1.cid = t2.cid
        ORDER BY t1.cid
    ";

    let (union_plan, _) = assert_parity(&stock, &native, union_cte_sql, true).await?;
    let union_explain = displayable(union_plan.as_ref()).indent(false).to_string();
    // Wave 7A filter-factored Stage CSE shares the `Aggregate` stage under the
    // combined `date_dim` predicate (`d_year >= 2001 AND d_year <= 2002`)
    // rather than materializing the unfiltered inner `customer ⋈ store_sales`
    // join, preserving dynamic-filter RG pruning on `store_sales` while
    // eliminating the duplicate `customer` + `date_dim` scans.
    assert!(
        union_explain.contains("(shared, consumers=2)")
            && union_explain.contains("AggregateSink")
            && union_explain.matches("NativeParquet[store_sales").count() == 1,
        "expected filter-factored Aggregate stage (not unfiltered inner join), got:\n{union_explain}"
    );
    let union_runs = metrics.take_runs();
    assert_eq!(union_runs.len(), 1);
    let union_claims: usize = union_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());

    let (direct_plan, _) = assert_parity(&stock, &native, direct_sql, true).await?;
    let direct_explain = displayable(direct_plan.as_ref()).indent(false).to_string();
    assert!(
        !direct_explain.contains("(shared, consumers="),
        "direct query without d_year in GROUP BY must not materialize unfiltered inner fact⋈dim join, got:\n{direct_explain}"
    );
    let direct_runs = metrics.take_runs();
    assert_eq!(direct_runs.len(), 1);
    let direct_claims: usize = direct_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());

    assert!(
        union_claims < direct_claims,
        "filter-factored UNION ALL tagged CTE must preserve dynamic-filter RG pruning and claim strictly fewer morsels than unshared direct query (union={union_claims}, direct={direct_claims})\nunion plan:\n{union_explain}\ndirect plan:\n{direct_explain}"
    );
    let union_bytes = union_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());
    let direct_bytes = direct_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());
    assert!(
        union_bytes <= direct_bytes,
        "expected filter-factored UNION ALL CTE bytes_scanned ({union_bytes}) <= direct ({direct_bytes}) with dynamic filter pruning preserved"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

fn build_selective_year_sales_fixture(
    rows_per_year: usize,
) -> Result<(TempDir, String, String, String)> {
    let dir = TempDir::new()?;

    let cust_schema = Arc::new(Schema::new(vec![
        Field::new("c_customer_sk", DataType::Int64, false),
        Field::new("c_customer_id", DataType::Utf8, false),
    ]));
    let cust_batch = RecordBatch::try_new(
        cust_schema,
        vec![
            Arc::new(Int64Array::from((1..=200).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (1..=200)
                    .map(|i| format!("CUSTOMER_IDENTIFIER_{i:04}"))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    // 10 years (2000..=2009), 10 date keys per year -> 100 date_dim rows.
    let date_schema = Arc::new(Schema::new(vec![
        Field::new("d_date_sk", DataType::Int64, false),
        Field::new("d_year", DataType::Int32, false),
    ]));
    let date_batch = RecordBatch::try_new(
        date_schema,
        vec![
            Arc::new(Int64Array::from((0..100).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..100).map(|d| 2000 + (d / 10)).collect::<Vec<_>>(),
            )),
        ],
    )?;

    // 10 row groups (1 per year), sorted by ss_sold_date_sk so date_dim
    // dynamic join filter pruning skips 9 of 10 row groups per branch.
    // All ss_amt values are strictly positive (1..=1000), making `ss_amt > 0`
    // a 100%-pass weak predicate.
    let ss_schema = Arc::new(Schema::new(vec![
        Field::new("ss_customer_sk", DataType::Int64, false),
        Field::new("ss_sold_date_sk", DataType::Int64, false),
        Field::new("ss_amt", DataType::Int64, false),
    ]));
    let total_rows = 10 * rows_per_year;
    let mut csk = Vec::with_capacity(total_rows);
    let mut dsk = Vec::with_capacity(total_rows);
    let mut amt = Vec::with_capacity(total_rows);
    for year_idx in 0..10i64 {
        for r in 0..rows_per_year as i64 {
            csk.push((r % 200) + 1);
            dsk.push(year_idx * 10 + (r % 10));
            amt.push((r % 1000) + 1);
        }
    }
    let ss_batch = RecordBatch::try_new(
        ss_schema,
        vec![
            Arc::new(Int64Array::from(csk)) as ArrayRef,
            Arc::new(Int64Array::from(dsk)),
            Arc::new(Int64Array::from(amt)),
        ],
    )?;

    let cust_path = write_parquet_table(&dir, "customer", &[cust_batch], 200)?;
    let date_path = write_parquet_table(&dir, "date_dim", &[date_batch], 100)?;
    let ss_path = write_parquet_table(&dir, "store_sales", &[ss_batch], rows_per_year)?;
    Ok((dir, cust_path, date_path, ss_path))
}

#[tokio::test]
async fn weak_predicate_join_under_selective_outer_joins_skips_cse_and_stays_bounded()
-> Result<()> {
    // 200,000 rows across 10 RGs (~8+ MB materialized join output), with weak
    // predicate `ss_amt > 0` (100% pass). Materializing `customer ⋈ store_sales`
    // would blow a 4 MB pool and scan 5x more row groups than per-branch
    // `date_dim` dynamic-filter pruning.
    let (_dir, cust_path, date_path, ss_path) =
        build_selective_year_sales_fixture(20_000)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 2048);
    let native = morsel_context(
        4,
        2048,
        true,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("customer", &cust_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("date_dim", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
    }

    let shared_shape_sql = "
        WITH joined AS (
            SELECT c_customer_id AS cid, ss_sold_date_sk, ss_amt
            FROM customer, store_sales
            WHERE c_customer_sk = ss_customer_sk
              AND ss_amt > 0
        )
        SELECT t1.cid, t1.y1, t2.y2
        FROM (
            SELECT cid, SUM(ss_amt) AS y1
            FROM joined, date_dim
            WHERE ss_sold_date_sk = d_date_sk AND d_year = 2001
            GROUP BY cid
        ) t1
        JOIN (
            SELECT cid, SUM(ss_amt) AS y2
            FROM joined, date_dim
            WHERE ss_sold_date_sk = d_date_sk AND d_year = 2002
            GROUP BY cid
        ) t2 ON t1.cid = t2.cid
        ORDER BY t1.cid
    ";

    let non_shareable_sql = "
        SELECT t1.cid, t1.y1, t2.y2
        FROM (
            SELECT c_customer_id AS cid, SUM(ss_amt) AS y1
            FROM customer, store_sales, date_dim
            WHERE c_customer_sk = ss_customer_sk
              AND ss_sold_date_sk = d_date_sk
              AND ss_amt > 0
              AND d_year = 2001
            GROUP BY c_customer_id
        ) t1
        JOIN (
            SELECT c_customer_id AS cid, SUM(ss_amt) AS y2
            FROM customer, store_sales, date_dim
            WHERE c_customer_sk = ss_customer_sk
              AND ss_sold_date_sk = d_date_sk
              AND ss_amt > -1
              AND d_year = 2002
            GROUP BY c_customer_id
        ) t2 ON t1.cid = t2.cid
        ORDER BY t1.cid
    ";

    // Must succeed under the tight 4 MB pool without OOMing in MorselStageOutput!
    let (plan, _) = assert_parity(&stock, &native, shared_shape_sql, true).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "weak-predicate join under selective outer joins must not be materialized as a shared stage, got:\n{explain}"
    );
    let shared_runs = metrics.take_runs();
    assert_eq!(shared_runs.len(), 1);
    let shared_claims: usize = shared_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let shared_bytes = plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (base_plan, _) = assert_parity(&stock, &native, non_shareable_sql, true).await?;
    let base_runs = metrics.take_runs();
    assert_eq!(base_runs.len(), 1);
    let base_claims: usize = base_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let base_bytes = base_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        shared_claims <= base_claims,
        "weak-predicate join claimed more morsels ({shared_claims}) than non-shareable baseline ({base_claims})"
    );
    assert!(
        shared_bytes <= base_bytes,
        "weak-predicate join scanned more bytes ({shared_bytes}) than non-shareable baseline ({base_bytes})"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn blocking_aggregate_under_selective_outer_joins_preserves_cross_aggregate_pushdown()
-> Result<()> {
    let (_dir, _cust_path, date_path, ss_path) =
        build_selective_year_sales_fixture(20_000)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 2048);
    let native = morsel_context(
        4,
        2048,
        true,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("date_dim", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
    }

    let shared_shape_sql = "
        WITH by_date AS (
            SELECT ss_sold_date_sk, SUM(ss_amt) AS total
            FROM store_sales
            GROUP BY ss_sold_date_sk
        )
        SELECT a.y1, b.y2
        FROM (
            SELECT SUM(total) AS y1
            FROM by_date JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2001
        ) a
        CROSS JOIN (
            SELECT SUM(total) AS y2
            FROM by_date JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2002
        ) b
    ";

    let non_shareable_sql = "
        SELECT a.y1, b.y2
        FROM (
            SELECT SUM(total) AS y1
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS total
                FROM store_sales
                GROUP BY ss_sold_date_sk
            ) by_date1
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2001
        ) a
        CROSS JOIN (
            SELECT SUM(total) AS y2
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS total
                FROM store_sales
                WHERE ss_amt > -1
                GROUP BY ss_sold_date_sk
            ) by_date2
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2002
        ) b
    ";

    let (plan, _) = assert_parity(&stock, &native, shared_shape_sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "duplicate GROUP BY under selective outer joins must not block #206 cross-aggregate pushdown, got:\n{explain}"
    );
    let shared_runs = metrics.take_runs();
    assert_eq!(shared_runs.len(), 1);
    let shared_claims: usize = shared_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let shared_bytes = plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (base_plan, _) = assert_parity(&stock, &native, non_shareable_sql, false).await?;
    let base_runs = metrics.take_runs();
    assert_eq!(base_runs.len(), 1);
    let base_claims: usize = base_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let base_bytes = base_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        shared_claims <= base_claims,
        "duplicate GROUP BY claimed more morsels ({shared_claims}) than non-shareable baseline ({base_claims})"
    );
    assert!(
        shared_bytes <= base_bytes,
        "duplicate GROUP BY scanned more bytes ({shared_bytes}) than non-shareable baseline ({base_bytes})"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn shared_join_beneath_distinct_grouped_aggregates_under_selective_dim_skips_cse()
-> Result<()> {
    // Regression test: `under_filtered_outer_join` must propagate through grouped
    // `Aggregate` (which #206 pushes dynamic filters across). Otherwise a shared
    // `customer ⋈ store_sales` join beneath two different grouped aggregates
    // (`SUM` vs `AVG`), each joined to a different selective `date_dim` year,
    // materializes the full join, loses #206 pruning, and OOMs a bounded pool.
    let (_dir, cust_path, date_path, ss_path) =
        build_selective_year_sales_fixture(20_000)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 2048);
    let native = morsel_context(
        4,
        2048,
        true,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("customer", &cust_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("date_dim", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
    }

    let shared_shape_sql = "
        WITH j AS (
            SELECT c_customer_id AS cid, ss_sold_date_sk, ss_amt
            FROM customer, store_sales
            WHERE c_customer_sk = ss_customer_sk
        )
        SELECT a.total_sum, b.avg_amt
        FROM (
            SELECT SUM(s) AS total_sum
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS s
                FROM j
                GROUP BY ss_sold_date_sk
            ) g1
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2001
        ) a
        CROSS JOIN (
            SELECT AVG(av) AS avg_amt
            FROM (
                SELECT ss_sold_date_sk, AVG(ss_amt) AS av
                FROM j
                GROUP BY ss_sold_date_sk
            ) g2
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2002
        ) b
    ";

    let baseline_sql = "
        SELECT a.total_sum, b.avg_amt
        FROM (
            SELECT SUM(s) AS total_sum
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS s
                FROM customer, store_sales
                WHERE c_customer_sk = ss_customer_sk
                GROUP BY ss_sold_date_sk
            ) g1
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2001
        ) a
        CROSS JOIN (
            SELECT AVG(av) AS avg_amt
            FROM (
                SELECT ss_sold_date_sk, AVG(ss_amt) AS av
                FROM customer, store_sales
                WHERE c_customer_sk = ss_customer_sk
                  AND ss_amt > -1
                GROUP BY ss_sold_date_sk
            ) g2
            JOIN date_dim ON ss_sold_date_sk = d_date_sk
            WHERE d_year = 2002
        ) b
    ";

    let (plan, _) = assert_parity(&stock, &native, shared_shape_sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "unfiltered join beneath grouped aggregates under selective date_dim must not share a stage, got:\n{explain}"
    );
    let shared_runs = metrics.take_runs();
    assert_eq!(shared_runs.len(), 1);
    let shared_claims: usize = shared_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let shared_bytes = plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (base_plan, _) = assert_parity(&stock, &native, baseline_sql, false).await?;
    let base_runs = metrics.take_runs();
    assert_eq!(base_runs.len(), 1);
    let base_claims: usize = base_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let base_bytes = base_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        shared_claims <= base_claims,
        "shared join beneath grouped aggregates claimed more morsels ({shared_claims}) than baseline ({base_claims})"
    );
    assert!(
        shared_bytes <= base_bytes,
        "shared join beneath grouped aggregates scanned more bytes ({shared_bytes}) than baseline ({base_bytes})"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn streaming_join_without_outer_filter_skips_cse_under_bounded_pool() -> Result<()>
{
    // Regression test: even when there is no filtered outer join, materializing
    // a large streaming join into non-spillable `MorselStageOutput` must respect
    // the finite `MemoryPool` cap so bounded-memory queries succeed instead of
    // hitting `ResourcesExhausted`.
    // 400,000 rows × 8B ss_amt ≈ 3.2 MB (plus batch overhead > 2 MB pool cap).
    let (_dir, cust_path, _date_path, ss_path) =
        build_selective_year_sales_fixture(40_000)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("customer", &cust_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(ss_amt) FROM customer, store_sales WHERE c_customer_sk = ss_customer_sk) AS s,
            (SELECT AVG(ss_amt) FROM customer, store_sales WHERE c_customer_sk = ss_customer_sk) AS a
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "large streaming join exceeding finite pool cap must not materialize as a shared stage, got:\n{explain}"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn many_to_many_equijoin_skips_cse_under_bounded_pool() -> Result<()> {
    // Regression test: many-to-many equi-joins (4,000 rows with 4 distinct keys
    // -> 4M output rows) must scale the open-join CSE estimate by build fan-out
    // (`build_rows / distinct_bound`) instead of assuming 1:1 probe cardinality,
    // so bounded-pool streaming queries succeed instead of OOMing in
    // `MorselStageOutput`.
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from((0..n).map(|i| i % 4).collect::<Vec<_>>()))
                as ArrayRef,
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "t", &[batch], 1000)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(a.v) FROM t a JOIN t b ON a.k = b.k) AS s,
            (SELECT AVG(a.v) FROM t a JOIN t b ON a.k = b.k) AS avg_v
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "high-fanout many-to-many equi-join must not materialize as a shared stage, got:\n{explain}"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn cross_join_skips_cse_under_bounded_pool() -> Result<()> {
    // Regression test: CROSS JOINs must never be materialized as shared open
    // stages (1,000 × 1,000 = 1M rows would OOM a 4 MB pool in MorselStageOutput).
    let dir = TempDir::new()?;
    let n = 1_000i64;
    let u_schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int64, false)]));
    let v_schema = Arc::new(Schema::new(vec![Field::new("y", DataType::Int64, false)]));
    let u_batch = RecordBatch::try_new(
        u_schema,
        vec![Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef],
    )?;
    let v_batch = RecordBatch::try_new(
        v_schema,
        vec![Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef],
    )?;
    let u_path = write_parquet_table(&dir, "u", &[u_batch], 500)?;
    let v_path = write_parquet_table(&dir, "v", &[v_batch], 500)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("u", &u_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("v", &v_path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(u.x + v.y) FROM u CROSS JOIN v) AS s,
            (SELECT AVG(u.x + v.y) FROM u CROSS JOIN v) AS avg_xy
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "CROSS JOIN must not materialize as a shared stage, got:\n{explain}"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn selective_duplicated_sibling_still_guards_fact_aggregate_cross_pushdown()
-> Result<()> {
    // Regression test: when a selective join sibling (`dd = DISTINCT(date_dim
    // WHERE d_year = 2001)`) is ITSELF an eligible CSE subplan, its filter must
    // still be visible when checking whether another candidate (`g = GROUP BY
    // ss_sold_date_sk`) sits under a filtered outer join; otherwise `g` shares
    // and loses #206 cross-aggregate pruning.
    let (_dir, _cust_path, date_path, ss_path) =
        build_selective_year_sales_fixture(20_000)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 2048);
    let native = morsel_context(
        4,
        2048,
        true,
        Some(Arc::clone(&pool)),
        Some(Arc::clone(&metrics)),
    );
    for ctx in [&stock, &native] {
        ctx.register_parquet("date_dim", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("store_sales", &ss_path, ParquetReadOptions::default())
            .await?;
    }

    let shared_sibling_sql = "
        WITH g AS (
            SELECT ss_sold_date_sk, SUM(ss_amt) AS total
            FROM store_sales
            GROUP BY ss_sold_date_sk
        ),
        dd AS (
            SELECT DISTINCT d_date_sk
            FROM date_dim
            WHERE d_year = 2001
        )
        SELECT a.s, b.m
        FROM (
            SELECT SUM(total) AS s
            FROM g JOIN dd ON ss_sold_date_sk = d_date_sk
        ) a
        CROSS JOIN (
            SELECT MAX(total) AS m
            FROM g JOIN dd ON ss_sold_date_sk = d_date_sk
            WHERE total > 0
        ) b
    ";

    let baseline_sql = "
        WITH dd AS (
            SELECT DISTINCT d_date_sk
            FROM date_dim
            WHERE d_year = 2001
        )
        SELECT a.s, b.m
        FROM (
            SELECT SUM(total) AS s
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS total
                FROM store_sales
                GROUP BY ss_sold_date_sk
            ) g1
            JOIN dd ON ss_sold_date_sk = d_date_sk
        ) a
        CROSS JOIN (
            SELECT MAX(total) AS m
            FROM (
                SELECT ss_sold_date_sk, SUM(ss_amt) AS total
                FROM store_sales
                WHERE ss_amt > -1
                GROUP BY ss_sold_date_sk
            ) g2
            JOIN dd ON ss_sold_date_sk = d_date_sk
            WHERE total > 0
        ) b
    ";

    let (plan, _) = assert_parity(&stock, &native, shared_sibling_sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert_eq!(
        explain.matches("NativeParquet[store_sales").count(),
        2,
        "fact aggregate `g` joined with duplicated selective sibling `dd` must not be shared, got:\n{explain}"
    );
    let shared_runs = metrics.take_runs();
    assert_eq!(shared_runs.len(), 1);
    let shared_claims: usize = shared_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let shared_bytes = plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (base_plan, _) = assert_parity(&stock, &native, baseline_sql, false).await?;
    let base_runs = metrics.take_runs();
    assert_eq!(base_runs.len(), 1);
    let base_claims: usize = base_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let base_bytes = base_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        shared_claims <= base_claims,
        "fact aggregate with duplicated selective sibling claimed more morsels ({shared_claims}) than baseline ({base_claims})\nshared plan:\n{explain}\nbase plan:\n{}",
        displayable(base_plan.as_ref()).indent(false)
    );
    assert!(
        shared_bytes <= base_bytes,
        "fact aggregate with duplicated selective sibling scanned more bytes ({shared_bytes}) than baseline ({base_bytes})"
    );

    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn sparse_key_equijoin_skips_cse_under_bounded_pool() -> Result<()> {
    // Regression test: sparse keys `k = (i % 4) * 1_000_000` over 4,000 rows
    // produce 4M output rows despite a wide min/max span; exact per-key
    // multiplicity inspection rejects sharing so the join streams cleanly with
    // 0 spills under an 8 MB GreedyMemoryPool.
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i % 4) * 1_000_000).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "t", &[batch], 1000)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(a.v) FROM t a JOIN t b ON a.k = b.k) AS s,
            (SELECT AVG(a.v) FROM t a JOIN t b ON a.k = b.k) AS avg_v
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "high-fanout sparse-key equi-join must not be shared as a CSE stage, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "unshared sparse-key join should stream with 0 spills"
    );
    drop(plan);
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn skewed_key_equijoin_skips_cse_under_bounded_pool() -> Result<()> {
    // Regression test: skewed keys (`k = 0` for 2,000 rows, unique keys
    // otherwise -> 4M+ output rows) are rejected by exact per-key multiplicity
    // inspection so the join streams cleanly with 0 spills under an 8 MB pool.
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                (0..n)
                    .map(|i| if i < 2_000 { 0 } else { i })
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "t", &[batch], 1000)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(8 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(a.v) FROM t a JOIN t b ON a.k = b.k) AS s,
            (SELECT AVG(a.v) FROM t a JOIN t b ON a.k = b.k) AS avg_v
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "high-fanout skewed-key equi-join must not be shared as a CSE stage, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "unshared skewed-key join should stream with 0 spills"
    );
    drop(plan);
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn long_string_fk_join_spills_stage_cleanly_under_bounded_pools() -> Result<()> {
    // Regression test: 40K rows with 300-char string payloads on a 1:1 FK join
    // (~12 MB materialized output) must succeed cleanly under 6, 10, and 12 MB
    // GreedyMemoryPools by spilling `MorselStageOutput` to disk instead of OOMing.
    let dir = TempDir::new()?;
    let n = 40_000i64;
    let t_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payloads: Vec<String> =
        (0..n).map(|i| format!("row_{i:06}_{:a>289}", "")).collect();
    let t_batch = RecordBatch::try_new(
        t_schema,
        vec![
            Arc::new(Int64Array::from(
                (0..n).map(|i| i % 100).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(StringArray::from(payloads)),
        ],
    )?;
    let d_schema = Arc::new(Schema::new(vec![Field::new("dk", DataType::Int64, false)]));
    let d_batch = RecordBatch::try_new(
        d_schema,
        vec![Arc::new(Int64Array::from((0..100).collect::<Vec<_>>())) as ArrayRef],
    )?;
    let t_path = write_parquet_table(&dir, "t", &[t_batch], 4_000)?;
    let d_path = write_parquet_table(&dir, "d", &[d_batch], 100)?;

    let stock = stock_context(4, 2048);
    stock
        .register_parquet("t", &t_path, ParquetReadOptions::default())
        .await?;
    stock
        .register_parquet("d", &d_path, ParquetReadOptions::default())
        .await?;

    let sql = "
        SELECT
            (SELECT MAX(t.payload) FROM t JOIN d ON t.k = d.dk) AS max_p,
            (SELECT MIN(t.payload) FROM t JOIN d ON t.k = d.dk) AS min_p
    ";

    for pool_mb in [6usize, 10, 12] {
        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(pool_mb * 1024 * 1024));
        let native = morsel_context(4, 2048, true, Some(Arc::clone(&pool)), None);
        native
            .register_parquet("t", &t_path, ParquetReadOptions::default())
            .await?;
        native
            .register_parquet("d", &d_path, ParquetReadOptions::default())
            .await?;

        let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
        let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
        assert!(
            spills > 0,
            "expected long-string FK join shared stage to spill cleanly under {pool_mb} MB pool"
        );
        drop(plan);
        wait_for_zero_reserved(&pool).await;
        let progress = native.runtime_env().disk_manager.spilling_progress();
        assert_eq!(
            (progress.active_files_count, progress.current_bytes),
            (0, 0),
            "spilled shared stage leaked temp spill files under {pool_mb} MB pool"
        );
    }

    // Also verify early drop / cancellation of a spilled shared stage releases
    // both MemoryPool reservations and temporary spill files on disk.
    let cancel_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(6 * 1024 * 1024));
    let cancel_ctx = morsel_context(4, 2048, true, Some(Arc::clone(&cancel_pool)), None);
    cancel_ctx
        .register_parquet("t", &t_path, ParquetReadOptions::default())
        .await?;
    cancel_ctx
        .register_parquet("d", &d_path, ParquetReadOptions::default())
        .await?;
    let cancel_sql = "
        WITH joined AS (
            SELECT t.k, t.payload FROM t JOIN d ON t.k = d.dk
        )
        SELECT a.k, a.payload
        FROM joined a
        WHERE a.payload <= (SELECT MAX(payload) FROM joined)
    ";
    let cancel_plan = cancel_ctx
        .sql(cancel_sql)
        .await?
        .create_physical_plan()
        .await?;
    {
        let mut stream = execute_stream(Arc::clone(&cancel_plan), cancel_ctx.task_ctx())?;
        let _ = stream.next().await;
    }
    drop(cancel_plan);
    wait_for_zero_reserved(&cancel_pool).await;
    timeout(Duration::from_secs(5), async {
        loop {
            let p = cancel_ctx.runtime_env().disk_manager.spilling_progress();
            if p.active_files_count == 0 && p.current_bytes == 0 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled spilled shared stage leaked temp spill files");

    Ok(())
}

#[tokio::test]
async fn single_consumer_stage_fitting_in_bounded_pool_does_not_proactively_spill()
-> Result<()> {
    // Regression test for TPC-DS Q78: a single-consumer stage whose output is
    // 30-60% of a finite GreedyMemoryPool fits comfortably in memory and must
    // NOT be proactively spilled at `pool_limit / 4`.
    let dir = TempDir::new()?;
    let n = 16_384i64;
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    // 16,384 unique groups × ~300B string ≈ 5.0 MB stage output (~42% of 12 MB
    // pool, well above pool/4 = 3.0 MB).
    let payloads: Vec<String> =
        (0..n).map(|i| format!("grp_{i:06}_{:x>289}", "")).collect();
    let fact_batch = RecordBatch::try_new(
        fact_schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(payloads)),
        ],
    )?;
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("tag", DataType::Int64, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int64Array::from((0..128).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..128).map(|i| i * 10).collect::<Vec<_>>(),
            )),
        ],
    )?;
    let fact_path = write_parquet_table(&dir, "fact", &[fact_batch], 2_048)?;
    let dim_path = write_parquet_table(&dir, "dim", &[dim_batch], 128)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, false, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("fact", &fact_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("dim", &dim_path, ParquetReadOptions::default())
            .await?;
    }

    // Single-consumer GROUP BY stage feeding a LEFT JOIN probe (no filter on
    // dim, so stage_0 outputs all 8,192 groups ≈ 2.5 MB).
    let sql = "
        SELECT g.k, g.p, d.tag
        FROM (
            SELECT k, MAX(payload) AS p
            FROM fact
            GROUP BY k
        ) g
        LEFT JOIN dim d ON g.k = d.dk
        ORDER BY d.tag, g.k
        LIMIT 20
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, true).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("[Stage stage_0:") && !explain.contains("(shared, consumers="),
        "expected a single-consumer stage_0, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "single-consumer stage fitting in 12 MB pool must not proactively spill (got {spills} spills)"
    );
    drop(plan);
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn sparse_key_equijoin_skips_cse_under_default_unbounded_pool() -> Result<()> {
    // Regression test: under the default unbounded memory pool, exact per-key
    // multiplicity inspection rejects high-fanout sparse-key joins (`k = (i % 4)
    // * 1_000_000`) instead of materializing or spilling exploded outputs.
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i % 4) * 1_000_000).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "t", &[batch], 1000)?;

    let stock = stock_context(4, 2048);
    // Default unbounded memory pool (`None`)!
    let native = morsel_context(4, 2048, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        SELECT
            (SELECT SUM(a.v) FROM t a JOIN t b ON a.k = b.k) AS s,
            (SELECT AVG(a.v) FROM t a JOIN t b ON a.k = b.k) AS avg_v
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        !explain.contains("(shared, consumers="),
        "high-fanout sparse-key join must not be shared under default unbounded pool, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "unshared sparse-key join should stream with 0 spills under default unbounded pool"
    );
    drop(plan);
    Ok(())
}

#[tokio::test]
async fn shared_blocking_stage_fitting_in_bounded_pool_does_not_proactively_spill()
-> Result<()> {
    // Regression test for TPC-DS Q65: a shared blocking stage (GROUP BY) whose
    // output (~5 MB) fits in a 12 MB GreedyMemoryPool must NOT be proactively
    // spilled at `pool_limit / 4` (3 MB); proactive pool/4 spilling applies
    // only to Open-join CSE stages carrying a `spill_budget_bytes`.
    let dir = TempDir::new()?;
    let n = 16_384i64;
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payloads: Vec<String> =
        (0..n).map(|i| format!("grp_{i:06}_{:x>289}", "")).collect();
    let fact_batch = RecordBatch::try_new(
        fact_schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(payloads)),
        ],
    )?;
    let fact_path = write_parquet_table(&dir, "fact", &[fact_batch], 2_048)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(12 * 1024 * 1024));
    let stock = stock_context(4, 2048);
    let native = morsel_context(4, 2048, false, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("fact", &fact_path, ParquetReadOptions::default())
            .await?;
    }

    let sql = "
        WITH g AS (
            SELECT k, MAX(payload) AS p
            FROM fact
            GROUP BY k
        )
        SELECT (SELECT MIN(p) FROM g) AS min_p, (SELECT MAX(p) FROM g) AS max_p
    ";

    let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("(shared, consumers=2)"),
        "expected shared blocking stage cse_0, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "shared blocking stage fitting in 12 MB pool must not proactively spill (got {spills} spills)"
    );
    drop(plan);
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn fair_spill_pool_stages_fitting_in_pool_do_not_spill() -> Result<()> {
    // Regression test: `MorselStageOutput` must register with `can_spill=false`
    // (matching resident data in hash_join / radix_agg) so `FairSpillPool` does
    // not cap single-consumer or shared blocking stages at a small fair share
    // and force unnecessary spilling when the pool has plenty of room.
    let dir = TempDir::new()?;
    let n = 16_384i64;
    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let payloads: Vec<String> =
        (0..n).map(|i| format!("grp_{i:06}_{:x>289}", "")).collect();
    let fact_batch = RecordBatch::try_new(
        fact_schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(payloads)),
        ],
    )?;
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("tag", DataType::Int64, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int64Array::from((0..128).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..128).map(|i| i * 10).collect::<Vec<_>>(),
            )),
        ],
    )?;
    let fact_path = write_parquet_table(&dir, "fact", &[fact_batch], 2_048)?;
    let dim_path = write_parquet_table(&dir, "dim", &[dim_batch], 128)?;

    let stock = stock_context(4, 2048);
    stock
        .register_parquet("fact", &fact_path, ParquetReadOptions::default())
        .await?;
    stock
        .register_parquet("dim", &dim_path, ParquetReadOptions::default())
        .await?;

    let single_consumer_sql = "
        SELECT g.k, g.p, d.tag
        FROM (
            SELECT k, MAX(payload) AS p
            FROM fact
            GROUP BY k
        ) g
        LEFT JOIN dim d ON g.k = d.dk
        ORDER BY d.tag, g.k
        LIMIT 20
    ";
    for pool_mb in [16usize, 24] {
        let pool: Arc<dyn MemoryPool> =
            Arc::new(FairSpillPool::new(pool_mb * 1024 * 1024));
        let native = morsel_context(4, 2048, false, Some(Arc::clone(&pool)), None);
        native
            .register_parquet("fact", &fact_path, ParquetReadOptions::default())
            .await?;
        native
            .register_parquet("dim", &dim_path, ParquetReadOptions::default())
            .await?;
        let (plan, _) = assert_parity(&stock, &native, single_consumer_sql, true).await?;
        let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
        assert_eq!(
            spills, 0,
            "single-consumer stage must not spill under {pool_mb} MiB FairSpillPool (got {spills})"
        );
        drop(plan);
        wait_for_zero_reserved(&pool).await;
    }

    let shared_blocking_sql = "
        WITH g AS (
            SELECT k, MAX(payload) AS p
            FROM fact
            GROUP BY k
        )
        SELECT (SELECT MIN(p) FROM g) AS min_p, (SELECT MAX(p) FROM g) AS max_p
    ";
    let pool_16: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(16 * 1024 * 1024));
    let native_16 = morsel_context(4, 2048, false, Some(Arc::clone(&pool_16)), None);
    native_16
        .register_parquet("fact", &fact_path, ParquetReadOptions::default())
        .await?;
    let (plan, _) = assert_parity(&stock, &native_16, shared_blocking_sql, false).await?;
    let explain = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        explain.contains("(shared, consumers=2)"),
        "expected shared blocking stage cse_0 under FairSpillPool, got:\n{explain}"
    );
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills, 0,
        "shared blocking stage must not spill under 16 MiB FairSpillPool (got {spills})"
    );
    drop(plan);
    wait_for_zero_reserved(&pool_16).await;
    Ok(())
}

#[tokio::test]
async fn open_join_cse_utf8_no_filter_and_float_eq_do_not_spill_under_default_pool()
-> Result<()> {
    // Regression test:
    // 1. Open-join spill-budget accounting must use deduplicated buffer deltas
    //    (not raw `get_record_batch_memory_size` sums that double-count shared
    //    Utf8View page buffers across batches).
    // 2. Non-integer equality (`d.x = 1.5` on Float64, 50% pass) must not clamp
    //    to `1e-6` interval selectivity and produce a tiny spill budget that
    //    spills unnecessarily under the default unbounded pool.
    let dir = TempDir::new()?;
    let n = 400_000i64;
    let f_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
        Field::new("pad", DataType::Utf8, false),
    ]));
    let pads: Vec<String> = (0..n).map(|i| format!("row_{i:07}_{:p>39}", "")).collect();
    let f_batch = RecordBatch::try_new(
        f_schema,
        vec![
            Arc::new(Int64Array::from(
                (0..n).map(|i| i % 1000).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
            Arc::new(StringArray::from(pads)),
        ],
    )?;

    let d_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("x", DataType::Float64, false),
    ]));
    let d_batch = RecordBatch::try_new(
        d_schema,
        vec![
            Arc::new(Int64Array::from((0..1000).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(arrow::array::Float64Array::from(
                (0..1000)
                    .map(|i| if i % 2 == 0 { 1.5 } else { 2.5 })
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    let f_path = write_parquet_table(&dir, "f", &[f_batch], 65_536)?;
    let d_path = write_parquet_table(&dir, "d", &[d_batch], 1000)?;

    let stock = stock_context(4, 8192);
    let native = morsel_context(4, 8192, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("f", &f_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("d", &d_path, ParquetReadOptions::default())
            .await?;
    }

    let no_filter_sql = "
        SELECT
            (SELECT MAX(f.pad) FROM f JOIN d ON f.k = d.dk) AS max_p,
            (SELECT MIN(f.pad) FROM f JOIN d ON f.k = d.dk) AS min_p
    ";
    let (plan1, _) = assert_parity(&stock, &native, no_filter_sql, false).await?;
    let spills1 = plan1.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills1, 0,
        "no-filter Open-join CSE on 400K Utf8 rows must not spill under default unbounded pool (got {spills1})"
    );

    let float_eq_sql = "
        SELECT
            (SELECT MAX(f.pad) FROM f JOIN d ON f.k = d.dk WHERE d.x = 1.5) AS max_p,
            (SELECT MIN(f.pad) FROM f JOIN d ON f.k = d.dk WHERE d.x = 1.5) AS min_p
    ";
    let (plan2, _) = assert_parity(&stock, &native, float_eq_sql, false).await?;
    let spills2 = plan2.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert_eq!(
        spills2, 0,
        "float-equality Open-join CSE on 400K Utf8 rows must not spill under default unbounded pool (got {spills2})"
    );

    Ok(())
}

// =============================================================================
// Wave 7A (#256): Filter-Factored Stage CSE & Multi-Consumer Shared Table Scans
// =============================================================================

#[tokio::test]
async fn wave7a_filter_factored_yoy_and_quarterly_cte_self_join() -> Result<()> {
    let dir = TempDir::new()?;

    // 40 customers across 2 countries ('US', 'CA').
    let cust_schema = Arc::new(Schema::new(vec![
        Field::new("c_sk", DataType::Int64, false),
        Field::new("c_id", DataType::Utf8, false),
        Field::new("c_country", DataType::Utf8, false),
    ]));
    let cust_batch = RecordBatch::try_new(
        cust_schema,
        vec![
            Arc::new(Int64Array::from((1..=40i64).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (1..=40).map(|i| format!("C{i:03}")).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (1..=40)
                    .map(|i| if i % 2 == 0 { "US" } else { "CA" })
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    // 40 dates spanning 10 years (2015..2024), 4 quarters per year.
    let date_schema = Arc::new(Schema::new(vec![
        Field::new("d_sk", DataType::Int64, false),
        Field::new("d_year", DataType::Int32, false),
        Field::new("d_qtr", DataType::Int32, false),
    ]));
    let mut d_sks = Vec::new();
    let mut d_years = Vec::new();
    let mut d_qtrs = Vec::new();
    for yr in 2015..2025i32 {
        for q in 1..=4i32 {
            d_sks.push(i64::from((yr - 2015) * 4 + q));
            d_years.push(yr);
            d_qtrs.push(q);
        }
    }
    let date_batch = RecordBatch::try_new(
        date_schema,
        vec![
            Arc::new(Int64Array::from(d_sks)) as ArrayRef,
            Arc::new(Int32Array::from(d_years)),
            Arc::new(Int32Array::from(d_qtrs)),
        ],
    )?;

    // 2 fact tables (channel_a, channel_b) across 8 row groups.
    let make_facts = |scale: i64, cust_mod: i64| -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("f_c_sk", DataType::Int64, false),
            Field::new("f_d_sk", DataType::Int64, false),
            Field::new("f_amt", DataType::Int64, false),
        ]));
        let mut csk = Vec::new();
        let mut dsk = Vec::new();
        let mut amt = Vec::new();
        for i in 0..1600i64 {
            csk.push((i % cust_mod) + 1);
            dsk.push(((i / cust_mod) % 40) + 1);
            amt.push(scale * ((i % 17) + 1));
        }
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(csk)) as ArrayRef,
                Arc::new(Int64Array::from(dsk)),
                Arc::new(Int64Array::from(amt)),
            ],
        )
        .map_err(Into::into)
    };
    let fa_batch = make_facts(10, 40)?;
    let fb_batch = make_facts(25, 12)?; // selective customer subset for universal pushdown

    let cust_path = write_parquet_table(&dir, "dim_cust", &[cust_batch], 40)?;
    let date_path = write_parquet_table(&dir, "dim_date", &[date_batch], 40)?;
    let fa_path = write_parquet_table(&dir, "facts_a", &[fa_batch], 100)?;
    let fb_path = write_parquet_table(&dir, "facts_b", &[fb_batch], 100)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 64);
    let native = morsel_context(4, 64, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("dim_cust", &cust_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("dim_date", &date_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("facts_a", &fa_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("facts_b", &fb_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. YoY CTE self-join with common pinned non-group-key filter (`c_country = 'US'`)
    //    and varying group-key filter (`d_year = 2021` vs `d_year = 2022`).
    let yoy_sql = "
        WITH yearly AS (
            SELECT c.c_id, d.d_year, SUM(f.f_amt) AS total
            FROM facts_a f
            JOIN dim_cust c ON f.f_c_sk = c.c_sk
            JOIN dim_date d ON f.f_d_sk = d.d_sk
            WHERE c.c_country = 'US'
            GROUP BY c.c_id, d.d_year
        )
        SELECT a.c_id, a.total AS y21, b.total AS y22
        FROM yearly a
        JOIN yearly b ON a.c_id = b.c_id
        WHERE a.d_year = 2021
          AND b.d_year = 2022
          AND a.total > 0
        ORDER BY a.c_id
    ";
    let (yoy_plan, yoy_batches) = assert_parity(&stock, &native, yoy_sql, true).await?;
    assert!(!yoy_batches.is_empty());
    let yoy_explain = displayable(yoy_plan.as_ref()).indent(false).to_string();
    assert!(
        yoy_explain.contains("(shared, consumers=2)"),
        "expected filter-factored shared stage for YoY CTE, got:\n{yoy_explain}"
    );
    assert_eq!(
        yoy_explain.matches("NativeParquet[facts_a").count(),
        1,
        "facts_a must be scanned ONCE in YoY self-join, got:\n{yoy_explain}"
    );

    // 2. 3-way quarterly cohort self-join (common `d_year = 2020`, varying `d_qtr = 1, 2, 3`).
    let qtr_sql = "
        WITH qtr_sales AS (
            SELECT c.c_id, d.d_year, d.d_qtr, SUM(f.f_amt) AS total
            FROM facts_a f
            JOIN dim_cust c ON f.f_c_sk = c.c_sk
            JOIN dim_date d ON f.f_d_sk = d.d_sk
            GROUP BY c.c_id, d.d_year, d.d_qtr
        )
        SELECT q1.c_id, q1.total AS t1, q2.total AS t2, q3.total AS t3
        FROM qtr_sales q1
        JOIN qtr_sales q2 ON q1.c_id = q2.c_id
        JOIN qtr_sales q3 ON q2.c_id = q3.c_id
        WHERE q1.d_year = 2020 AND q1.d_qtr = 1
          AND q2.d_year = 2020 AND q2.d_qtr = 2
          AND q3.d_year = 2020 AND q3.d_qtr = 3
        ORDER BY q1.c_id
    ";
    let (qtr_plan, _) = assert_parity(&stock, &native, qtr_sql, true).await?;
    let qtr_explain = displayable(qtr_plan.as_ref()).indent(false).to_string();
    assert!(
        qtr_explain.contains("(shared, consumers=3)"),
        "expected 3-consumer filter-factored stage for quarterly CTE, got:\n{qtr_explain}"
    );
    assert_eq!(
        qtr_explain.matches("NativeParquet[facts_a").count(),
        1,
        "facts_a must be scanned ONCE across 3 quarterly refs, got:\n{qtr_explain}"
    );

    // 3. Multi-channel YoY self-join exercising universal multi-consumer
    //    dynamic filter pushdown from `facts_b` CTE into `facts_a` CTE.
    let multi_channel_sql = "
        WITH combined AS (
            SELECT c.c_id, d.d_year, SUM(f.f_amt) AS total, 'a' AS ch
            FROM facts_a f
            JOIN dim_cust c ON f.f_c_sk = c.c_sk
            JOIN dim_date d ON f.f_d_sk = d.d_sk
            GROUP BY c.c_id, d.d_year
            UNION ALL
            SELECT c.c_id, d.d_year, SUM(f.f_amt) AS total, 'b' AS ch
            FROM facts_b f
            JOIN dim_cust c ON f.f_c_sk = c.c_sk
            JOIN dim_date d ON f.f_d_sk = d.d_sk
            GROUP BY c.c_id, d.d_year
        )
        SELECT a1.c_id, a1.total AS a21, a2.total AS a22, b1.total AS b21, b2.total AS b22
        FROM combined a1
        JOIN combined a2 ON a1.c_id = a2.c_id
        JOIN combined b1 ON a1.c_id = b1.c_id
        JOIN combined b2 ON a1.c_id = b2.c_id
        WHERE a1.ch = 'a' AND a1.d_year = 2021
          AND a2.ch = 'a' AND a2.d_year = 2022
          AND b1.ch = 'b' AND b1.d_year = 2021
          AND b2.ch = 'b' AND b2.d_year = 2022
        ORDER BY a1.c_id
    ";
    let (mc_plan, _) = assert_parity(&stock, &native, multi_channel_sql, true).await?;
    let mc_explain = displayable(mc_plan.as_ref()).indent(false).to_string();
    assert_eq!(
        mc_explain.matches("NativeParquet[facts_a").count(),
        1,
        "facts_a must be scanned ONCE in multi-channel YoY query, got:\n{mc_explain}"
    );
    assert_eq!(
        mc_explain.matches("NativeParquet[facts_b").count(),
        1,
        "facts_b must be scanned ONCE in multi-channel YoY query, got:\n{mc_explain}"
    );

    drop((yoy_plan, qtr_plan, mc_plan));
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn wave7a_filter_factored_union_all_and_window_cte_reuse() -> Result<()> {
    let dir = TempDir::new()?;

    let make_src = |offset: i64| -> Result<RecordBatch> {
        let schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("yr", DataType::Int32, false),
            Field::new("region", DataType::Utf8, false),
            Field::new("amt", DataType::Int64, false),
        ]));
        let mut ks = Vec::new();
        let mut yrs = Vec::new();
        let mut regs = Vec::new();
        let mut amts = Vec::new();
        for i in 0..400i64 {
            ks.push((i % 10) + 1);
            yrs.push(2015 + (i % 10) as i32);
            regs.push(match i % 4 {
                0 => "North",
                1 => "South",
                2 => "East",
                _ => "West",
            });
            amts.push(offset + (i % 13) + 1);
        }
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from(ks)) as ArrayRef,
                Arc::new(Int32Array::from(yrs)),
                Arc::new(StringArray::from(regs)),
                Arc::new(Int64Array::from(amts)),
            ],
        )
        .map_err(Into::into)
    };
    let p1 = write_parquet_table(&dir, "src1", &[make_src(10)?], 40)?;
    let p2 = write_parquet_table(&dir, "src2", &[make_src(50)?], 40)?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("src1", &p1, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("src2", &p2, ParquetReadOptions::default())
            .await?;
    }

    // 1. Full unpruned UNION ALL CTE reused with different `yr` filters pushed
    //    into BOTH union branches simultaneously.
    let union_sql = "
        WITH u AS (
            SELECT k, yr, SUM(amt) AS total FROM src1 GROUP BY k, yr
            UNION ALL
            SELECT k, yr, SUM(amt) AS total FROM src2 GROUP BY k, yr
        )
        SELECT a.k, SUM(a.total) AS y21, SUM(b.total) AS y22
        FROM u a
        JOIN u b ON a.k = b.k
        WHERE a.yr = 2021 AND b.yr = 2022
        GROUP BY a.k
        ORDER BY a.k
    ";
    let (u_plan, _) = assert_parity(&stock, &native, union_sql, true).await?;
    let u_explain = displayable(u_plan.as_ref()).indent(false).to_string();
    assert!(
        u_explain.contains("(shared, consumers=2)"),
        "expected filter-factored shared UNION ALL stage, got:\n{u_explain}"
    );
    assert_eq!(
        u_explain.matches("NativeParquet[src1").count(),
        1,
        "src1 should be scanned once inside shared UNION ALL stage, got:\n{u_explain}"
    );
    assert_eq!(
        u_explain.matches("NativeParquet[src2").count(),
        1,
        "src2 should be scanned once inside shared UNION ALL stage, got:\n{u_explain}"
    );

    // 2. Filter-factored Window CTE where filter column (`region`) is in
    //    `PARTITION BY` -> safe to factor and share once.
    let win_part_sql = "
        WITH ranked AS (
            SELECT
                k,
                region,
                yr,
                SUM(amt) OVER (PARTITION BY region ORDER BY k, yr ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum
            FROM src1
        )
        SELECT a.k, a.running_sum AS east_sum, b.running_sum AS west_sum
        FROM ranked a
        JOIN ranked b ON a.k = b.k AND a.yr = b.yr
        WHERE a.region = 'East' AND b.region = 'West'
        ORDER BY a.k, a.running_sum, b.running_sum
    ";
    let (w_plan, _) = assert_parity(&stock, &native, win_part_sql, true).await?;
    let w_explain = displayable(w_plan.as_ref()).indent(false).to_string();
    assert!(
        w_explain.contains("(shared, consumers=2)"),
        "expected filter-factored shared Window stage for PARTITION BY filter, got:\n{w_explain}"
    );

    // 3. Window CTE with non-PARTITION BY filter (`yr` is NOT in PARTITION BY):
    //    must preserve exact parity (filter cannot be wrongly pulled past Window).
    let win_nonpart_sql = "
        WITH w AS (
            SELECT k, region, yr, ROW_NUMBER() OVER (PARTITION BY region ORDER BY amt, k) AS rn
            FROM src1
            WHERE yr = 2021
        ),
        w2 AS (
            SELECT k, region, yr, ROW_NUMBER() OVER (PARTITION BY region ORDER BY amt, k) AS rn
            FROM src1
            WHERE yr = 2022
        )
        SELECT w.region, w.rn, w.k AS k1, w2.k AS k2
        FROM w
        JOIN w2 ON w.region = w2.region AND w.rn = w2.rn
        ORDER BY w.region, w.rn
    ";
    let (wnp_plan, _) = assert_parity(&stock, &native, win_nonpart_sql, true).await?;
    let wnp_explain = displayable(wnp_plan.as_ref()).indent(false).to_string();
    assert_eq!(
        wnp_explain.matches("WindowSink").count(),
        2,
        "non-PARTITION BY filter must NOT be factored through Window, got:\n{wnp_explain}"
    );

    drop((u_plan, w_plan, wnp_plan));
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn wave7a_shared_multi_consumer_table_scan_overlapping_and_disjoint_predicates()
-> Result<()> {
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, false),
        Field::new("price", DataType::Int64, false),
        Field::new("tax", DataType::Int64, false),
        Field::new("net", DataType::Int64, false),
        Field::new("bucket", DataType::Int32, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(
                (0..n)
                    .map(|i| ((i * 7) % 100) as i32 + 1)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i * 13) % 500).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i * 3) % 50).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i * 11) % 300).collect::<Vec<_>>(),
            )),
            Arc::new(Int32Array::from(
                (0..n).map(|i| (i % 10) as i32).collect::<Vec<_>>(),
            )),
        ],
    )?;
    let pq_path =
        write_parquet_table(&dir, "sales_pq", std::slice::from_ref(&batch), 500)?;
    let mem: Arc<dyn datafusion::datasource::TableProvider> =
        Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let stock = stock_context(4, 256);
    let native = morsel_context(4, 256, true, Some(Arc::clone(&pool)), None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("sales_pq", &pq_path, ParquetReadOptions::default())
            .await?;
        ctx.register_table("sales_mem", Arc::clone(&mem))?;
    }

    // 1. Multi-KPI scalar subqueries with disjoint ranges & differing narrow
    //    column subsets -> fused into ONE shared Parquet scan stage.
    let multi_kpi_sq_sql = "
        SELECT
            (SELECT COUNT(*) FROM sales_pq WHERE qty BETWEEN 1 AND 25) AS c1,
            (SELECT AVG(tax) FROM sales_pq WHERE qty BETWEEN 1 AND 25) AS t1,
            (SELECT AVG(net) FROM sales_pq WHERE qty BETWEEN 1 AND 25) AS n1,
            (SELECT COUNT(*) FROM sales_pq WHERE qty BETWEEN 26 AND 50) AS c2,
            (SELECT AVG(tax) FROM sales_pq WHERE qty BETWEEN 26 AND 50) AS t2,
            (SELECT AVG(net) FROM sales_pq WHERE qty BETWEEN 26 AND 50) AS n2,
            (SELECT COUNT(*) FROM sales_pq WHERE qty BETWEEN 51 AND 75) AS c3,
            (SELECT AVG(tax) FROM sales_pq WHERE qty BETWEEN 51 AND 75) AS t3,
            (SELECT AVG(net) FROM sales_pq WHERE qty BETWEEN 51 AND 75) AS n3
    ";
    let (sq_plan, _) = assert_parity(&stock, &native, multi_kpi_sq_sql, false).await?;
    let sq_explain = displayable(sq_plan.as_ref()).indent(false).to_string();
    assert!(
        sq_explain.contains("cse_scan_") && sq_explain.contains("(shared, consumers=9)"),
        "expected 9-consumer shared table scan stage, got:\n{sq_explain}"
    );
    assert_eq!(
        sq_explain.matches("NativeParquet[sales_pq").count(),
        1,
        "sales_pq must be scanned ONCE across all 9 KPI subqueries, got:\n{sq_explain}"
    );

    // 2. Overlapping compound predicates across cross-joined bucket aggregates.
    let overlap_sql = "
        SELECT *
        FROM
            (SELECT COUNT(*) AS c1, SUM(price) AS s1 FROM sales_pq
             WHERE qty BETWEEN 1 AND 40 AND (price < 100 OR tax < 10)) b1,
            (SELECT COUNT(*) AS c2, SUM(price) AS s2 FROM sales_pq
             WHERE qty BETWEEN 20 AND 60 AND (price > 300 OR net < 50)) b2,
            (SELECT COUNT(*) AS c3, AVG(net) AS a3 FROM sales_pq
             WHERE qty BETWEEN 40 AND 80 AND (tax > 30 OR net > 200)) b3
    ";
    let (ov_plan, _) = assert_parity(&stock, &native, overlap_sql, false).await?;
    let ov_explain = displayable(ov_plan.as_ref()).indent(false).to_string();
    assert!(
        ov_explain.contains("cse_scan_") && ov_explain.contains("(shared, consumers=3)"),
        "expected 3-consumer shared scan for overlapping compound KPIs, got:\n{ov_explain}"
    );
    assert_eq!(
        ov_explain.matches("NativeParquet[sales_pq").count(),
        1,
        "sales_pq must be scanned ONCE for overlapping KPIs, got:\n{ov_explain}"
    );

    // 3. MemTable multi-KPI filtered scan sharing.
    let mem_sql = "
        SELECT
            (SELECT SUM(price) FROM sales_mem WHERE qty BETWEEN 1 AND 30) AS p1,
            (SELECT AVG(price) FROM sales_mem WHERE qty BETWEEN 20 AND 50) AS p2,
            (SELECT COUNT(price) FROM sales_mem WHERE qty BETWEEN 40 AND 80) AS p3
    ";
    let (mem_plan, _) = assert_parity(&stock, &native, mem_sql, false).await?;
    let mem_explain = displayable(mem_plan.as_ref()).indent(false).to_string();
    assert!(
        mem_explain.contains("cse_scan_")
            && mem_explain.contains("(shared, consumers=3)"),
        "expected 3-consumer shared MemTable scan stage, got:\n{mem_explain}"
    );

    // 4. Identical filter predicates across multiple consumers (redundant filter skip).
    let ident_sql = "
        SELECT
            (SELECT SUM(price) FROM sales_pq WHERE qty BETWEEN 10 AND 30) AS s_p,
            (SELECT AVG(price) FROM sales_pq WHERE qty BETWEEN 10 AND 30) AS a_p,
            (SELECT MAX(price) FROM sales_pq WHERE qty BETWEEN 10 AND 30) AS m_p
    ";
    let (id_plan, _) = assert_parity(&stock, &native, ident_sql, false).await?;
    let id_explain = displayable(id_plan.as_ref()).indent(false).to_string();
    assert!(
        id_explain.contains("cse_scan_") && id_explain.contains("(shared, consumers=3)"),
        "expected shared scan for identical-predicate consumers, got:\n{id_explain}"
    );

    drop((sq_plan, ov_plan, mem_plan, id_plan));
    wait_for_zero_reserved(&pool).await;
    Ok(())
}

#[tokio::test]
async fn wave7a_null_three_valued_logic_edge_cases() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("yr", DataType::Int32, true),
        Field::new("flag", DataType::Int32, true),
        Field::new("amt", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                Some(3),
                Some(3),
                None,
                None,
                Some(4),
                Some(4),
            ])) as ArrayRef,
            Arc::new(Int32Array::from(vec![
                Some(2021),
                Some(2022),
                Some(2021),
                None,
                None,
                Some(2022),
                Some(2021),
                None,
                Some(2023),
                Some(2021),
            ])),
            Arc::new(Int32Array::from(vec![
                Some(1),
                None,
                Some(0),
                Some(1),
                None,
                Some(0),
                Some(1),
                None,
                Some(2),
                None,
            ])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(30),
                Some(40),
                None,
                Some(60),
                Some(70),
                Some(80),
                Some(90),
                None,
            ])),
        ],
    )?;
    let path = write_parquet_table(&dir, "null_sales", &[batch], 5)?;

    let stock = stock_context(4, 16);
    let native = morsel_context(4, 16, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("null_sales", &path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Filter-factored CTE with `yr = 2021` vs `yr IS NULL` (nullable group key!).
    let cte_null_sql = "
        WITH g AS (
            SELECT k, yr, SUM(amt) AS s, COUNT(*) AS cnt
            FROM null_sales
            GROUP BY k, yr
        )
        SELECT a.k, a.s AS s_2021, b.s AS s_null, b.cnt AS c_null
        FROM g a
        JOIN g b ON a.k = b.k
        WHERE a.yr = 2021 AND b.yr IS NULL
        ORDER BY a.k
    ";
    let (p1, _) = assert_parity(&stock, &native, cte_null_sql, true).await?;
    let e1 = displayable(p1.as_ref()).indent(false).to_string();
    assert!(
        e1.contains("(shared, consumers=2)"),
        "expected filter-factored CSE on nullable group key, got:\n{e1}"
    );

    // 2. Shared table scan with 3VL NULL predicates (`=`, `!=`, `IS NULL`,
    //    `IS NOT NULL`, `OR` with NULL-producing branches).
    let scan_null_sql = "
        SELECT
            (SELECT COUNT(*) FROM null_sales WHERE yr = 2021) AS c_eq,
            (SELECT COUNT(*) FROM null_sales WHERE yr != 2021) AS c_neq,
            (SELECT COUNT(*) FROM null_sales WHERE yr IS NULL) AS c_null,
            (SELECT SUM(amt) FROM null_sales WHERE yr IS NOT NULL AND flag = 1) AS s_nn_f1,
            (SELECT SUM(amt) FROM null_sales WHERE yr = 2021 OR flag IS NULL) AS s_or_null
    ";
    let (p2, _) = assert_parity(&stock, &native, scan_null_sql, false).await?;
    let e2 = displayable(p2.as_ref()).indent(false).to_string();
    assert!(
        e2.contains("cse_scan_") && e2.contains("(shared, consumers=5)"),
        "expected 5-consumer shared scan with 3VL predicates, got:\n{e2}"
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_volatile_function_exclusion() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                (0..200).map(|i| i % 8).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..200).map(|i| 2020 + (i % 4)).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((0..200).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "vol_t", &[batch], 50)?;
    let native = morsel_context(4, 32, true, None, None);
    native
        .register_parquet("vol_t", &path, ParquetReadOptions::default())
        .await?;

    // 1. Volatile predicate inside a repeated aggregated CTE must NOT be factored.
    let vol_cte_sql = "
        WITH agg AS (
            SELECT k, yr, SUM(v) AS s
            FROM vol_t
            WHERE random() >= 0.0
            GROUP BY k, yr
        )
        SELECT a.k, a.s AS s1, b.s AS s2
        FROM agg a
        JOIN agg b ON a.k = b.k
        WHERE a.yr = 2021 AND b.yr = 2022
    ";
    let p1 = native
        .sql(vol_cte_sql)
        .await?
        .create_physical_plan()
        .await?;
    let e1 = displayable(p1.as_ref()).indent(false).to_string();
    assert!(
        !e1.contains("(shared, consumers="),
        "volatile filter inside CTE must NOT be deduplicated, got:\n{e1}"
    );
    let _ = collect(Arc::clone(&p1), native.task_ctx()).await?;

    // 2. Volatile predicate on repeated table scans must NOT fuse into shared scan.
    let vol_scan_sql = "
        SELECT
            (SELECT COUNT(*) FROM vol_t WHERE yr = 2021 AND random() >= 0.0) AS c1,
            (SELECT COUNT(*) FROM vol_t WHERE yr = 2022 AND random() >= 0.0) AS c2
    ";
    let p2 = native
        .sql(vol_scan_sql)
        .await?
        .create_physical_plan()
        .await?;
    let e2 = displayable(p2.as_ref()).indent(false).to_string();
    assert!(
        !e2.contains("cse_scan_"),
        "volatile table-scan filters must NOT fuse into a shared scan, got:\n{e2}"
    );
    let _ = collect(Arc::clone(&p2), native.task_ctx()).await?;

    Ok(())
}

#[tokio::test]
async fn wave7a_shared_scan_wide_vs_narrow_and_rg_pruning_guards() -> Result<()> {
    let dir = TempDir::new()?;

    // 1. Wide table with 52 columns (1 filter key + 51 payload columns).
    let mut fields = vec![Field::new("k", DataType::Int32, false)];
    for c in 0..51 {
        fields.push(Field::new(format!("c{c}"), DataType::Int64, false));
    }
    let wide_schema = Arc::new(Schema::new(fields));
    let mut cols: Vec<ArrayRef> = vec![Arc::new(Int32Array::from(
        (0..400i32).map(|i| i % 20).collect::<Vec<_>>(),
    ))];
    for c in 0..51i64 {
        cols.push(Arc::new(Int64Array::from(
            (0..400i64).map(|i| i + c).collect::<Vec<_>>(),
        )));
    }
    let wide_batch = RecordBatch::try_new(wide_schema, cols)?;
    let wide_path = write_parquet_table(&dir, "wide_t", &[wide_batch], 100)?;

    // 2. Sorted table across 8 row groups (`rg_key` 0..7, 100 rows per RG) for
    //    exact Parquet row-group pruning guard verification.
    let sorted_schema = Arc::new(Schema::new(vec![
        Field::new("rg_key", DataType::Int32, false),
        Field::new("val", DataType::Int64, false),
    ]));
    let mut rg_keys = Vec::with_capacity(800);
    let mut vals = Vec::with_capacity(800);
    for rg in 0..8i32 {
        for r in 0..100i64 {
            rg_keys.push(rg);
            vals.push(i64::from(rg) * 100 + r);
        }
    }
    let sorted_batch = RecordBatch::try_new(
        sorted_schema,
        vec![
            Arc::new(Int32Array::from(rg_keys)) as ArrayRef,
            Arc::new(Int64Array::from(vals)),
        ],
    )?;
    let sorted_path = write_parquet_table(&dir, "sorted_t", &[sorted_batch], 100)?;

    let stock = stock_context(4, 64);
    let native = morsel_context(4, 64, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("wide_t", &wide_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("sorted_t", &sorted_path, ParquetReadOptions::default())
            .await?;
    }

    // Guard A: Wide (50 cols) vs Narrow (2 cols) projection bloat guard.
    let wide_sum_expr: String = (0..50)
        .map(|c| format!("c{c}"))
        .collect::<Vec<_>>()
        .join(" + ");
    let wide_vs_narrow_sql = format!(
        "
        SELECT
            (SELECT SUM(c0) FROM wide_t WHERE k BETWEEN 0 AND 5) AS narrow_s,
            (SELECT SUM({wide_sum_expr}) FROM wide_t WHERE k BETWEEN 6 AND 10) AS wide_s
        "
    );
    let (wn_plan, _) = assert_parity(&stock, &native, &wide_vs_narrow_sql, false).await?;
    let wn_explain = displayable(wn_plan.as_ref()).indent(false).to_string();
    assert!(
        !wn_explain.contains("cse_scan_"),
        "wide-vs-narrow (50 cols vs 2 cols) scans must NOT fuse, got:\n{wn_explain}"
    );

    // Guard B: Selective RG-pruning predicate vs unfiltered branch guard.
    let sel_vs_unfiltered_sql = "
        SELECT
            (SELECT SUM(val) FROM sorted_t WHERE rg_key = 0) AS selective_rg,
            (SELECT SUM(val) FROM sorted_t) AS full_scan
    ";
    let (su_plan, _) =
        assert_parity(&stock, &native, sel_vs_unfiltered_sql, false).await?;
    let su_explain = displayable(su_plan.as_ref()).indent(false).to_string();
    assert!(
        !su_explain.contains("cse_scan_"),
        "selective RG-pruned scan + unfiltered scan must NOT fuse, got:\n{su_explain}"
    );

    // Guard C: Disjoint RG-pruned ranges on sorted Parquet (`rg_key = 0` vs
    // `rg_key = 7` -> 1 RG each = 2 RGs unshared vs 2 RGs shared = 1.0x ratio).
    let disjoint_rg_sql = "
        SELECT
            (SELECT SUM(val) FROM sorted_t WHERE rg_key = 0) AS first_rg,
            (SELECT SUM(val) FROM sorted_t WHERE rg_key = 7) AS last_rg
    ";
    let (drg_plan, _) = assert_parity(&stock, &native, disjoint_rg_sql, false).await?;
    let drg_explain = displayable(drg_plan.as_ref()).indent(false).to_string();
    assert!(
        !drg_explain.contains("cse_scan_"),
        "disjoint RG-pruned ranges with zero I/O savings must NOT fuse, got:\n{drg_explain}"
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_empty_branches_and_zero_row_tables() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(
                (0..100).map(|i| i % 5).collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..100).map(|i| 2020 + (i % 2)).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((1..=100i64).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "eb_t", &[batch], 50)?;

    let stock = stock_context(4, 32);
    let native = morsel_context(4, 32, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("eb_t", &path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Filter-factored CTE with one empty branch (`yr = 9999`) via LEFT JOIN.
    let one_empty_cte = "
        WITH agg AS (
            SELECT k, yr, SUM(amt) AS s FROM eb_t GROUP BY k, yr
        )
        SELECT a.k, a.s AS s20, b.s AS s99
        FROM (SELECT k, s FROM agg WHERE yr = 2020) a
        LEFT JOIN (SELECT k, s FROM agg WHERE yr = 9999) b ON a.k = b.k
        ORDER BY a.k
    ";
    let (_, b1) = assert_parity(&stock, &native, one_empty_cte, true).await?;
    assert_eq!(b1.iter().map(RecordBatch::num_rows).sum::<usize>(), 5);

    // 2. Filter-factored CTE where ALL branches match 0 rows.
    let all_empty_cte = "
        WITH agg AS (
            SELECT k, yr, SUM(amt) AS s FROM eb_t GROUP BY k, yr
        )
        SELECT a.k, a.s, b.s AS s2
        FROM agg a
        JOIN agg b ON a.k = b.k
        WHERE a.yr = 9998 AND b.yr = 9999
    ";
    let (_, b2) = assert_parity(&stock, &native, all_empty_cte, false).await?;
    assert_eq!(b2.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);

    // 3. Shared table scan with mix of matching and empty buckets, plus all-empty buckets.
    let mixed_scan = "
        SELECT
            (SELECT COUNT(*) FROM eb_t WHERE yr = 2020) AS c_hit,
            (SELECT SUM(amt) FROM eb_t WHERE yr = 9999) AS s_empty,
            (SELECT COUNT(*) FROM eb_t WHERE yr = 9999) AS c_empty
    ";
    assert_parity(&stock, &native, mixed_scan, false).await?;

    let all_empty_scan = "
        SELECT
            (SELECT COUNT(*) FROM eb_t WHERE yr = 9998) AS c1,
            (SELECT AVG(amt) FROM eb_t WHERE yr = 9999) AS a2
    ";
    assert_parity(&stock, &native, all_empty_scan, false).await?;

    Ok(())
}

#[tokio::test]
async fn wave7a_oom_and_cancellation_cleanup() -> Result<()> {
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int32Array::from(
                (0..n).map(|i| 2020 + (i % 4) as i32).collect::<Vec<_>>(),
            )),
            Arc::new(StringArray::from(
                (0..n)
                    .map(|i| format!("payload_{i:06}_{:x>64}", ""))
                    .collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "oom_t", &[batch], 500)?;

    // 1. Mid-stream cancellation on filter-factored Stage CSE frees 100% of MemoryPool.
    let cancel_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let cancel_ctx = morsel_context(4, 32, true, Some(Arc::clone(&cancel_pool)), None);
    cancel_ctx
        .register_parquet("oom_t", &path, ParquetReadOptions::default())
        .await?;
    let cancel_sql = "
        WITH agg AS (
            SELECT k, yr, MAX(payload) AS p, SUM(amt) AS s
            FROM oom_t
            GROUP BY k, yr
        )
        SELECT a.k, a.p, b.s
        FROM agg a
        JOIN agg b ON a.k + 1 = b.k
        WHERE a.yr = 2020 AND b.yr = 2021
    ";
    let cancel_plan = cancel_ctx
        .sql(cancel_sql)
        .await?
        .create_physical_plan()
        .await?;
    let mut stream = execute_stream(Arc::clone(&cancel_plan), cancel_ctx.task_ctx())?;
    let _first = stream.next().await;
    drop(stream);
    drop(cancel_plan);
    wait_for_zero_reserved(&cancel_pool).await;

    // 2. Shared table scan mid-stream cancellation frees 100% of MemoryPool.
    let scan_cancel_sql = "
        SELECT a.k, a.s1, b.s2
        FROM (SELECT k, SUM(amt) AS s1 FROM oom_t WHERE yr = 2020 GROUP BY k) a
        JOIN (SELECT k, SUM(amt) AS s2 FROM oom_t WHERE yr = 2021 GROUP BY k) b
          ON a.k + 1 = b.k
    ";
    let scan_plan = cancel_ctx
        .sql(scan_cancel_sql)
        .await?
        .create_physical_plan()
        .await?;
    let mut scan_stream = execute_stream(Arc::clone(&scan_plan), cancel_ctx.task_ctx())?;
    let _first = scan_stream.next().await;
    drop(scan_stream);
    drop(scan_plan);
    wait_for_zero_reserved(&cancel_pool).await;

    // 3. Tight OOM pool (no spill / tiny 32 KB limit) returns clean ResourcesExhausted
    //    error (or succeeds safely) with 0 bytes leaked in MemoryPool.
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 * 1024));
    let mut config = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(64);
    config.options_mut().execution.morsel_mode = MorselMode::Required;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&tiny_pool))
        .with_disk_manager_builder(
            datafusion::execution::disk_manager::DiskManagerBuilder::default().with_mode(
                datafusion::execution::disk_manager::DiskManagerMode::Disabled,
            ),
        )
        .build_arc()?;
    let oom_ctx = SessionContext::new_with_state(
        SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(4).unwrap(),
            )))
            .build(),
    );
    oom_ctx
        .register_parquet("oom_t", &path, ParquetReadOptions::default())
        .await?;
    let oom_plan = oom_ctx
        .sql(cancel_sql)
        .await?
        .create_physical_plan()
        .await?;
    let res = collect(Arc::clone(&oom_plan), oom_ctx.task_ctx()).await;
    assert!(
        matches!(res, Err(DataFusionError::ResourcesExhausted(_))),
        "expected ResourcesExhausted under 32 KB no-spill pool, got: {res:?}"
    );
    drop(oom_plan);
    wait_for_zero_reserved(&tiny_pool).await;

    Ok(())
}

#[tokio::test]
async fn wave7a_universal_dynamic_filter_nested_stage_prefer_required_and_refusal()
-> Result<()> {
    let dir = TempDir::new()?;

    // 10 sorted row groups on `k` (RG r has k in [r*10 .. r*10 + 9]) so a
    // selective `dim` filter (`dk < 10`) prunes 9/10 row groups of `f1` when
    // universal dynamic join filter pushdown binds across the nested stage.
    let f1_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("cat", DataType::Int32, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let mut ks = Vec::new();
    let mut cats = Vec::new();
    let mut amts = Vec::new();
    for rg in 0..10i64 {
        for r in 0..100i64 {
            ks.push(rg * 10 + (r % 10));
            cats.push((r % 4) as i32);
            amts.push((rg + 1) * 10 + r);
        }
    }
    let f1_batch = RecordBatch::try_new(
        f1_schema,
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int32Array::from(cats)),
            Arc::new(Int64Array::from(amts)),
        ],
    )?;

    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int64Array::from((0..100i64).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (0..100)
                    .map(|i| if i < 5 { "hot" } else { "cold" })
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    let f1_path = write_parquet_table(&dir, "f1", &[f1_batch], 100)?;
    let dim_path = write_parquet_table(&dir, "dim", &[dim_batch], 100)?;

    let make_ctx = |mode: MorselMode, metrics: Option<Arc<MorselMetrics>>| {
        let mut config = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(64);
        config.options_mut().execution.morsel_mode = mode;
        config.options_mut().execution.parquet.pushdown_filters = true;
        config.options_mut().execution.parquet.reorder_filters = true;
        config
            .options_mut()
            .optimizer
            .enable_dynamic_filter_pushdown = true;
        config
            .options_mut()
            .optimizer
            .enable_join_dynamic_filter_pushdown = true;
        if let Some(m) = metrics {
            config = config.with_extension(m);
        }
        SessionContext::new_with_state(
            SessionStateBuilder::new_with_default_features()
                .with_config(config)
                .with_query_planner(Arc::new(MorselQueryPlanner::new(
                    NonZeroUsize::new(4).unwrap(),
                )))
                .build(),
        )
    };

    let stock = stock_context(4, 64);
    let metrics_req = Arc::new(MorselMetrics::default());
    let native_req = make_ctx(MorselMode::Required, Some(Arc::clone(&metrics_req)));
    let native_pref = make_ctx(MorselMode::Prefer, None);
    for ctx in [&stock, &native_req, &native_pref] {
        ctx.register_parquet("f1", &f1_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("dim", &dim_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Nested aggregate CTE `g` joined with itself AND selective `dim`:
    //    both consumers of `g` join on `k = d.dk`, so universal dynamic join
    //    filter pushdown must cross `Stage 1 (cse) -> Stage 0 (f1)` cleanly in
    //    both Prefer and Required modes and prune `f1` row groups!
    let nested_univ_sql = "
        WITH g AS (
            SELECT k, SUM(s) AS ss
            FROM (
                SELECT k, cat, SUM(amt) AS s
                FROM f1
                GROUP BY k, cat
            ) inner_g
            GROUP BY k
        )
        SELECT a.k, a.ss AS s1, b.ss AS s2, d.tag
        FROM g a
        JOIN g b ON a.k = b.k
        JOIN dim d ON a.k = d.dk
        WHERE d.tag = 'hot'
        ORDER BY a.k
    ";

    let (req_plan, req_batches) =
        assert_parity(&stock, &native_req, nested_univ_sql, true).await?;
    assert_eq!(
        req_batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        5
    );
    let req_explain = displayable(req_plan.as_ref()).indent(false).to_string();
    assert!(
        req_explain.contains("(shared, consumers=2)"),
        "expected shared stage for nested aggregate CTE, got:\n{req_explain}"
    );
    let dyn_pushed = req_plan
        .metrics()
        .and_then(|m| m.sum_by_name("join_dynamic_filters_pushed"))
        .map_or(0, |v| v.as_usize());
    assert!(
        dyn_pushed > 0,
        "expected universal dynamic join filter to bind across nested stage (dyn_pushed={dyn_pushed})\n{req_explain}"
    );
    let runs = metrics_req.take_runs();
    assert_eq!(runs.len(), 1);
    let f1_claims: usize = runs[0]
        .iter()
        .filter(|m| {
            m.value().name() == "morsels_claimed"
                && m.labels()
                    .iter()
                    .any(|l| l.name() == "pipeline" && l.value() == "stage_0")
        })
        .map(|m| m.value().as_usize())
        .sum();
    assert!(
        f1_claims < 10,
        "universal dynamic filter should prune f1 row groups (expected < 10, got {f1_claims})\n{req_explain}"
    );

    // Also verify `MorselMode::Prefer` plans natively without error and matches Stock.
    let (pref_plan, _) =
        assert_parity(&stock, &native_pref, nested_univ_sql, true).await?;
    assert_eq!(pref_plan.name(), "MorselExec");

    // 2. Negative refusal case: `g` has 2 consumers, but ONLY ONE consumer is
    //    inner-joined with `dim` while the other is NOT constrained by `dim`.
    //    Universal pushdown MUST be refused so the unfiltered consumer is never
    //    corrupted by `dim`'s selective filter!
    let non_universal_sql = "
        WITH g AS (
            SELECT k, SUM(s) AS ss
            FROM (
                SELECT k, cat, SUM(amt) AS s
                FROM f1
                GROUP BY k, cat
            ) inner_g
            GROUP BY k
        )
        SELECT a.hot_sum, b.all_sum
        FROM (
            SELECT SUM(g.ss) AS hot_sum
            FROM g
            JOIN dim d ON g.k = d.dk
            WHERE d.tag = 'hot'
        ) a
        CROSS JOIN (
            SELECT SUM(g.ss) AS all_sum
            FROM g
        ) b
    ";
    let (nu_plan, _) =
        assert_parity(&stock, &native_req, non_universal_sql, false).await?;
    let nu_explain = displayable(nu_plan.as_ref()).indent(false).to_string();
    assert!(
        nu_explain.contains("(shared, consumers=2)"),
        "expected shared stage for non-universal refusal test, got:\n{nu_explain}"
    );
    let nu_runs = metrics_req.take_runs();
    assert_eq!(nu_runs.len(), 1);
    let nu_f1_claims: usize = nu_runs[0]
        .iter()
        .filter(|m| {
            m.value().name() == "morsels_claimed"
                && m.labels()
                    .iter()
                    .any(|l| l.name() == "pipeline" && l.value() == "stage_0")
        })
        .map(|m| m.value().as_usize())
        .sum();
    assert_eq!(
        nu_f1_claims, 10,
        "non-universal dim filter must NOT prune shared f1 stage (expected all 10 RGs, got {nu_f1_claims})\n{nu_explain}"
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_filter_factored_different_slot_common_conjunct_preserves_residual()
-> Result<()> {
    use datafusion::optimizer::Optimizer;

    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    // 50 distinct keys (0..50) across 5 years (2018..2022) = 250 rows.
    let mut ks = Vec::new();
    let mut yrs = Vec::new();
    let mut amts = Vec::new();
    for k in 0..50i64 {
        for yr in 2018..2023i32 {
            ks.push(k);
            yrs.push(yr);
            amts.push(k * 10 + i64::from(yr));
        }
    }
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int32Array::from(yrs)),
            Arc::new(Int64Array::from(amts)),
        ],
    )?;
    let path = write_parquet_table(&dir, "f1", &[batch], 50)?;

    // Remove `push_down_filter` so the two branches keep `yr = 2020` at
    // DIFFERENT slots (slot [] above inner Agg vs slot [0, 0] below inner Agg).
    let make_no_pushdown_ctx = |morsel_mode: MorselMode| {
        let mut config = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(64);
        config.options_mut().execution.morsel_mode = morsel_mode;
        let rules: Vec<_> = Optimizer::new()
            .rules
            .into_iter()
            .filter(|r| r.name() != "push_down_filter")
            .collect();
        let mut builder = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_optimizer_rules(rules);
        if morsel_mode != MorselMode::Off {
            builder = builder.with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(4).unwrap(),
            )));
        }
        SessionContext::new_with_state(builder.build())
    };

    let stock = make_no_pushdown_ctx(MorselMode::Off);
    let native = make_no_pushdown_ctx(MorselMode::Required);
    for ctx in [&stock, &native] {
        ctx.register_parquet("f1", &path, ParquetReadOptions::default())
            .await?;
    }

    async fn build_union_plan(
        ctx: &SessionContext,
    ) -> Result<datafusion::logical_expr::LogicalPlan> {
        use datafusion::logical_expr::{LogicalPlanBuilder, col, lit};
        let scan1 = ctx.table("f1").await?.into_unoptimized_plan();
        // Branch 1: Agg(k, yr) <- Filter(yr = 2020) <- Agg(k, yr) <- Filter(k < 10) <- f1
        let b1 = LogicalPlanBuilder::from(scan1)
            .filter(col("k").lt(lit(10i64)))?
            .aggregate(
                vec![col("k"), col("yr")],
                Vec::<datafusion::logical_expr::Expr>::new(),
            )?
            .filter(col("yr").eq(lit(2020i32)))?
            .aggregate(
                vec![col("k"), col("yr")],
                Vec::<datafusion::logical_expr::Expr>::new(),
            )?
            .build()?;

        let scan2 = ctx.table("f1").await?.into_unoptimized_plan();
        // Branch 2: Agg(k, yr) <- Agg(k, yr) <- Filter(yr = 2020 AND k > 40) <- f1
        let b2 = LogicalPlanBuilder::from(scan2)
            .filter(col("yr").eq(lit(2020i32)).and(col("k").gt(lit(40i64))))?
            .aggregate(
                vec![col("k"), col("yr")],
                Vec::<datafusion::logical_expr::Expr>::new(),
            )?
            .aggregate(
                vec![col("k"), col("yr")],
                Vec::<datafusion::logical_expr::Expr>::new(),
            )?
            .build()?;

        LogicalPlanBuilder::from(b1).union(b2)?.build()
    }

    let stock_lp = build_union_plan(&stock).await?;
    let native_lp = build_union_plan(&native).await?;

    let stock_df = stock.execute_logical_plan(stock_lp).await?;
    let expected = stock_df.collect().await?;

    let native_df = native.execute_logical_plan(native_lp).await?;
    let native_plan = native_df.create_physical_plan().await?;
    assert_eq!(native_plan.name(), "MorselExec");
    let actual = collect(Arc::clone(&native_plan), native.task_ctx()).await?;

    let actual_rows = to_rows(&actual, true)?;
    let expected_rows = to_rows(&expected, true)?;
    assert_eq!(
        expected_rows.len(),
        19,
        "expected 10 (k<10) + 9 (k>40) = 19 rows for yr=2020"
    );
    assert_eq!(
        actual_rows, expected_rows,
        "common root conjunct from different slots must NOT be dropped from residual filter"
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_shared_scan_skips_limit_and_topn_subqueries() -> Result<()> {
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("qty", DataType::Int32, false),
        Field::new("price", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int32Array::from(
                (0..n)
                    .map(|i| ((i * 7) % 100) as i32 + 1)
                    .collect::<Vec<_>>(),
            )) as ArrayRef,
            Arc::new(Int64Array::from(
                (0..n).map(|i| (i * 19) % 10_000).collect::<Vec<_>>(),
            )),
        ],
    )?;
    let path = write_parquet_table(&dir, "lim_t", &[batch], 500)?;

    let stock = stock_context(4, 256);
    let native = morsel_context(4, 256, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("lim_t", &path, ParquetReadOptions::default())
            .await?;
    }

    // 1. Multiple filtered TopN (`ORDER BY ... LIMIT n`) subqueries must NOT
    //    fuse into a fully materialized `cse_scan_` stage (preserves TopN
    //    dynamic-filter pruning).
    let topn_sql = "
        SELECT a.price AS p1, b.price AS p2, c.price AS p3
        FROM
            (SELECT price FROM lim_t WHERE qty BETWEEN 1 AND 30 ORDER BY price DESC LIMIT 5) a,
            (SELECT price FROM lim_t WHERE qty BETWEEN 31 AND 60 ORDER BY price DESC LIMIT 5) b,
            (SELECT price FROM lim_t WHERE qty BETWEEN 61 AND 90 ORDER BY price DESC LIMIT 5) c
        ORDER BY p1, p2, p3
    ";
    let (topn_plan, _) = assert_parity(&stock, &native, topn_sql, true).await?;
    let topn_explain = displayable(topn_plan.as_ref()).indent(false).to_string();
    assert!(
        !topn_explain.contains("cse_scan_"),
        "filtered TopN subqueries must NOT fuse into cse_scan_ stage, got:\n{topn_explain}"
    );

    // 2. Multiple filtered streaming `LIMIT n` subqueries must NOT fuse into a
    //    fully materialized `cse_scan_` stage (preserves early termination).
    let limit_sql = "
        SELECT
            (SELECT COUNT(*) FROM (SELECT price FROM lim_t WHERE qty BETWEEN 1 AND 30 LIMIT 5) s1) AS c1,
            (SELECT COUNT(*) FROM (SELECT price FROM lim_t WHERE qty BETWEEN 31 AND 60 LIMIT 5) s2) AS c2,
            (SELECT COUNT(*) FROM (SELECT price FROM lim_t WHERE qty BETWEEN 61 AND 90 LIMIT 5) s3) AS c3
    ";
    let (lim_plan, _) = assert_parity(&stock, &native, limit_sql, false).await?;
    let lim_explain = displayable(lim_plan.as_ref()).indent(false).to_string();
    assert!(
        !lim_explain.contains("cse_scan_"),
        "filtered LIMIT subqueries must NOT fuse into cse_scan_ stage, got:\n{lim_explain}"
    );

    // 3. Positive control: `LIMIT 100` ABOVE an ungrouped scalar aggregate
    //    (which always consumes 100% of its input) STILL fuses into `cse_scan_`.
    let scalar_agg_limit_sql = "
        SELECT *
        FROM
            (SELECT AVG(price) AS a1 FROM lim_t WHERE qty BETWEEN 1 AND 30) s1,
            (SELECT AVG(price) AS a2 FROM lim_t WHERE qty BETWEEN 31 AND 60) s2,
            (SELECT AVG(price) AS a3 FROM lim_t WHERE qty BETWEEN 61 AND 90) s3
        LIMIT 100
    ";
    let (agg_plan, _) =
        assert_parity(&stock, &native, scalar_agg_limit_sql, false).await?;
    let agg_explain = displayable(agg_plan.as_ref()).indent(false).to_string();
    assert!(
        agg_explain.contains("cse_scan_")
            && agg_explain.contains("(shared, consumers=3)"),
        "LIMIT above ungrouped scalar aggregates should still fuse into cse_scan_, got:\n{agg_explain}"
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_shared_scan_preserves_parquet_metadata_aggregate_folding() -> Result<()> {
    let dir = TempDir::new()?;
    let n = 4_000i64;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(Int64Array::from((0..n).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(Int64Array::from((0..n).map(|i| i * 3).collect::<Vec<_>>())),
        ],
    )?;
    let path = write_parquet_table(&dir, "meta_t", &[batch], 500)?;

    let stock = stock_context(4, 256);
    let native = morsel_context(4, 256, true, None, None);
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &path, ParquetReadOptions::default())
            .await?;
    }

    for sql in [
        "SELECT (SELECT MIN(k) FROM t) AS lo, (SELECT MAX(k) FROM t) AS hi",
        "SELECT (SELECT MIN(k) FROM t) AS lo, (SELECT MAX(k) FROM t) AS hi, (SELECT COUNT(*) FROM t) AS cnt",
    ] {
        let (plan, _) = assert_parity(&stock, &native, sql, false).await?;
        let explain = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            explain.contains("MetadataValues[t]") && !explain.contains("cse_scan_"),
            "metadata-foldable scalar aggregates must use MetadataValues (not cse_scan_), got:\n{explain}"
        );
        let bytes_scanned = plan
            .metrics()
            .and_then(|m| m.sum_by_name("bytes_scanned"))
            .map_or(0, |v| v.as_usize());
        assert_eq!(
            bytes_scanned, 0,
            "metadata-foldable scalar aggregates must scan 0 bytes, got {bytes_scanned}\n{explain}"
        );
    }

    Ok(())
}

#[tokio::test]
async fn wave7a_filter_factored_partial_outer_join_preserves_dynamic_filter_pruning()
-> Result<()> {
    let dir = TempDir::new()?;

    // Fact table `t3` sorted by `(yr, k)` with 8 row groups per year across
    // 3 years (2021, 2022, 2023) = 24 row groups total.
    let t3_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let mut ks = Vec::new();
    let mut yrs = Vec::new();
    let mut vs = Vec::new();
    for yr in [2021i32, 2022, 2023] {
        for rg in 0..8i64 {
            for r in 0..50i64 {
                ks.push(rg * 50 + r);
                yrs.push(yr);
                vs.push(i64::from(yr) + rg * 10 + r);
            }
        }
    }
    let t3_batch = RecordBatch::try_new(
        t3_schema,
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int32Array::from(yrs)),
            Arc::new(Int64Array::from(vs)),
        ],
    )?;

    // Dimension table `d` where only `w < 50` (1 of 8 RGs per year) is 'hot'.
    let d_schema = Arc::new(Schema::new(vec![
        Field::new("w", DataType::Int64, false),
        Field::new("flag", DataType::Utf8, false),
    ]));
    let d_batch = RecordBatch::try_new(
        d_schema,
        vec![
            Arc::new(Int64Array::from((0..400i64).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (0..400)
                    .map(|i| if i < 20 { "hot" } else { "cold" })
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    let t3_path = write_parquet_table(&dir, "t3", &[t3_batch], 50)?;
    let d_path = write_parquet_table(&dir, "d", &[d_batch], 400)?;

    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(4, 64);
    let native = morsel_context(4, 64, true, None, Some(Arc::clone(&metrics)));
    for ctx in [&stock, &native] {
        ctx.register_parquet("t3", &t3_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("d", &d_path, ParquetReadOptions::default())
            .await?;
    }

    // 1. 2-branch mixed case: one consumer joins selective `d`, the other does not.
    let cte_2_sql = "
        WITH g AS (SELECT k, yr, SUM(v) AS s FROM t3 GROUP BY k, yr)
        SELECT
            (SELECT SUM(a.s) FROM g a JOIN d ON a.k = d.w WHERE d.flag = 'hot' AND a.yr = 2021) AS s21,
            (SELECT SUM(s) FROM g WHERE yr = 2022) AS s22
    ";
    let unshared_2_sql = "
        SELECT
            (SELECT SUM(a.s) FROM (SELECT k, yr, SUM(v) AS s FROM t3 WHERE yr = 2021 GROUP BY k, yr) a JOIN d ON a.k = d.w WHERE d.flag = 'hot') AS s21,
            (SELECT SUM(s) FROM (SELECT k, yr, SUM(v + 0) AS s FROM t3 WHERE yr = 2022 GROUP BY k, yr) b) AS s22
    ";

    let (cte_2_plan, _) = assert_parity(&stock, &native, cte_2_sql, false).await?;
    let cte_2_runs = metrics.take_runs();
    let cte_2_claims: usize = cte_2_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let cte_2_bytes = cte_2_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (unsh_2_plan, _) = assert_parity(&stock, &native, unshared_2_sql, false).await?;
    let unsh_2_runs = metrics.take_runs();
    let unsh_2_claims: usize = unsh_2_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let unsh_2_bytes = unsh_2_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        cte_2_claims <= unsh_2_claims,
        "2-branch partial-outer-join CTE claimed more morsels ({cte_2_claims}) than unshared ({unsh_2_claims})\n{}",
        displayable(cte_2_plan.as_ref()).indent(false)
    );
    assert!(
        cte_2_bytes <= unsh_2_bytes,
        "2-branch partial-outer-join CTE scanned more bytes ({cte_2_bytes}) than unshared ({unsh_2_bytes})\n{}",
        displayable(cte_2_plan.as_ref()).indent(false)
    );

    // 2. 3-branch mixed case: two dim-filtered years + one unjoined year.
    let cte_3_sql = "
        WITH g AS (SELECT k, yr, SUM(v) AS s FROM t3 GROUP BY k, yr)
        SELECT
            (SELECT SUM(a.s) FROM g a JOIN d ON a.k = d.w WHERE d.flag = 'hot' AND a.yr = 2021) AS s21,
            (SELECT SUM(s) FROM g WHERE yr = 2022) AS s22,
            (SELECT SUM(b.s) FROM g b JOIN d ON b.k = d.w WHERE d.flag = 'hot' AND b.yr = 2023) AS s23
    ";
    let unshared_3_sql = "
        SELECT
            (SELECT SUM(a.s) FROM (SELECT k, yr, SUM(v) AS s FROM t3 WHERE yr = 2021 GROUP BY k, yr) a JOIN d ON a.k = d.w WHERE d.flag = 'hot') AS s21,
            (SELECT SUM(s) FROM (SELECT k, yr, SUM(v + 0) AS s FROM t3 WHERE yr = 2022 GROUP BY k, yr) b) AS s22,
            (SELECT SUM(c.s) FROM (SELECT k, yr, SUM(v + 0 + 0) AS s FROM t3 WHERE yr = 2023 GROUP BY k, yr) c JOIN d ON c.k = d.w WHERE d.flag = 'hot') AS s23
    ";

    let (cte_3_plan, _) = assert_parity(&stock, &native, cte_3_sql, false).await?;
    let cte_3_runs = metrics.take_runs();
    let cte_3_claims: usize = cte_3_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let cte_3_bytes = cte_3_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    let (unsh_3_plan, _) = assert_parity(&stock, &native, unshared_3_sql, false).await?;
    let unsh_3_runs = metrics.take_runs();
    let unsh_3_claims: usize = unsh_3_runs[0]
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let unsh_3_bytes = unsh_3_plan
        .metrics()
        .and_then(|m| m.sum_by_name("bytes_scanned"))
        .map_or(0, |v| v.as_usize());

    assert!(
        cte_3_claims <= unsh_3_claims,
        "3-branch partial-outer-join CTE claimed more morsels ({cte_3_claims}) than unshared ({unsh_3_claims})\n{}",
        displayable(cte_3_plan.as_ref()).indent(false)
    );
    assert!(
        cte_3_bytes <= unsh_3_bytes,
        "3-branch partial-outer-join CTE scanned more bytes ({cte_3_bytes}) than unshared ({unsh_3_bytes})\n{}",
        displayable(cte_3_plan.as_ref()).indent(false)
    );

    Ok(())
}

#[tokio::test]
async fn wave7a_filter_factored_skips_early_stoppable_limit_shapes_and_keeps_scalar_agg_limit()
-> Result<()> {
    let dir = TempDir::new()?;

    // Multi-RG Parquet table sorted by `yr` (10 row groups per year across
    // 4 years = 40 row groups total, 200 rows per RG) so `LIMIT 5` early
    // termination reads far fewer RGs and bytes than a full materialized stage.
    let t_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let mut ks = Vec::new();
    let mut yrs = Vec::new();
    let mut vs = Vec::new();
    for yr in [2020i32, 2021, 2022, 2023] {
        for rg in 0..10i64 {
            for r in 0..200i64 {
                ks.push(rg * 200 + r);
                yrs.push(yr);
                vs.push(i64::from(yr) + rg * 100 + r);
            }
        }
    }
    let t_batch = RecordBatch::try_new(
        t_schema,
        vec![
            Arc::new(Int64Array::from(ks)) as ArrayRef,
            Arc::new(Int32Array::from(yrs)),
            Arc::new(Int64Array::from(vs)),
        ],
    )?;

    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int64, false),
        Field::new("label", DataType::Utf8, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        dim_schema,
        vec![
            Arc::new(Int64Array::from((0..2_000i64).collect::<Vec<_>>())) as ArrayRef,
            Arc::new(StringArray::from(
                (0..2_000).map(|i| format!("L{i:04}")).collect::<Vec<_>>(),
            )),
        ],
    )?;

    let t_path = write_parquet_table(&dir, "t", &[t_batch], 200)?;
    let dim_path = write_parquet_table(&dir, "dim", &[dim_batch], 2_000)?;

    // Use 1 worker so streaming `LIMIT 5` early termination is deterministic
    // when comparing `morsels_claimed` and `bytes_scanned` against unshared plans.
    let metrics = Arc::new(MorselMetrics::default());
    let stock = stock_context(1, 64);
    let native = morsel_context(1, 64, true, None, Some(Arc::clone(&metrics)));
    for ctx in [&stock, &native] {
        ctx.register_parquet("t", &t_path, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("dim", &dim_path, ParquetReadOptions::default())
            .await?;
    }

    let check_not_shared = |label: &str,
                            plan: &Arc<dyn ExecutionPlan>,
                            batches: &[RecordBatch],
                            expected_rows: usize,
                            unsh_plan: &Arc<dyn ExecutionPlan>,
                            claims: usize,
                            unsh_claims: usize| {
        let explain = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            !explain.contains("cse_") && !explain.contains("(shared, consumers="),
            "{label}: early-stoppable LIMIT shape must not create a shared cse stage, got:\n{explain}"
        );
        let rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
        assert_eq!(rows, expected_rows, "{label}: unexpected row count");
        let bytes = plan
            .metrics()
            .and_then(|m| m.sum_by_name("bytes_scanned"))
            .map_or(0, |v| v.as_usize());
        let unsh_bytes = unsh_plan
            .metrics()
            .and_then(|m| m.sum_by_name("bytes_scanned"))
            .map_or(0, |v| v.as_usize());
        assert!(
            bytes <= unsh_bytes,
            "{label}: scanned more bytes ({bytes}) than unshared ({unsh_bytes})\n{explain}"
        );
        assert!(
            claims <= unsh_claims,
            "{label}: claimed more morsels ({claims}) than unshared ({unsh_claims})\n{explain}"
        );
    };

    // 1. Limited Distinct (`LimitedDistinctSink`).
    let lim_distinct_sql = "
        SELECT * FROM (SELECT DISTINCT k, yr FROM t WHERE yr = 2020 LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT DISTINCT k, yr FROM t WHERE yr = 2021 LIMIT 5)
    ";
    let unsh_distinct_sql = "
        SELECT * FROM (SELECT DISTINCT k, yr FROM t WHERE yr = 2020 LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT DISTINCT k + 0 AS k, yr FROM t WHERE yr = 2021 LIMIT 5)
    ";
    let p1 = native
        .sql(lim_distinct_sql)
        .await?
        .create_physical_plan()
        .await?;
    let b1 = collect(Arc::clone(&p1), native.task_ctx()).await?;
    let c1: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let u1 = native
        .sql(unsh_distinct_sql)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&u1), native.task_ctx()).await?;
    let uc1: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    check_not_shared("limited_distinct", &p1, &b1, 10, &u1, c1, uc1);

    // 2. Limited Grouped Aggregate (`LimitedAggregateSink`).
    let lim_agg_sql = "
        SELECT * FROM (SELECT k, yr, SUM(v) AS s FROM t WHERE yr = 2020 GROUP BY k, yr LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT k, yr, SUM(v) AS s FROM t WHERE yr = 2021 GROUP BY k, yr LIMIT 5)
    ";
    let unsh_agg_sql = "
        SELECT * FROM (SELECT k, yr, SUM(v) AS s FROM t WHERE yr = 2020 GROUP BY k, yr LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT k, yr, SUM(v + 0) AS s FROM t WHERE yr = 2021 GROUP BY k, yr LIMIT 5)
    ";
    let p2 = native
        .sql(lim_agg_sql)
        .await?
        .create_physical_plan()
        .await?;
    let b2 = collect(Arc::clone(&p2), native.task_ctx()).await?;
    let c2: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let u2 = native
        .sql(unsh_agg_sql)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&u2), native.task_ctx()).await?;
    let uc2: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    check_not_shared("limited_aggregate", &p2, &b2, 10, &u2, c2, uc2);

    // 3. Non-blocking Join CTE under `LIMIT 5` per branch (`Sink::Limit`).
    let lim_join_sql = "
        WITH j AS (
            SELECT t.k, t.yr, d.label
            FROM t
            JOIN dim d ON t.k = d.dk
        )
        SELECT * FROM (SELECT k, yr, label FROM j WHERE yr = 2020 LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT k, yr, label FROM j WHERE yr = 2021 LIMIT 5)
    ";
    let unsh_join_sql = "
        SELECT * FROM (SELECT t.k, t.yr, d.label FROM t JOIN dim d ON t.k = d.dk WHERE t.yr = 2020 LIMIT 5)
        UNION ALL
        SELECT * FROM (SELECT t.k + 0 AS k, t.yr, d.label FROM t JOIN dim d ON t.k = d.dk WHERE t.yr = 2021 LIMIT 5)
    ";
    let p3 = native
        .sql(lim_join_sql)
        .await?
        .create_physical_plan()
        .await?;
    let b3 = collect(Arc::clone(&p3), native.task_ctx()).await?;
    let c3: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    let u3 = native
        .sql(unsh_join_sql)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&u3), native.task_ctx()).await?;
    let uc3: usize = metrics
        .take_runs()
        .pop()
        .unwrap()
        .sum_by_name("morsels_claimed")
        .map_or(0, |v| v.as_usize());
    check_not_shared("limited_join", &p3, &b3, 10, &u3, c3, uc3);

    // 4. Positive control: `LIMIT` above an ungrouped scalar aggregate still
    //    resets the limit context and shares the filter-factored CTE once.
    let scalar_agg_limit_cte_sql = "
        WITH agg AS (
            SELECT k, yr, SUM(v) AS s
            FROM t
            GROUP BY k, yr
        )
        SELECT *
        FROM
            (SELECT SUM(s) AS s20 FROM agg WHERE yr = 2020) a,
            (SELECT SUM(s) AS s21 FROM agg WHERE yr = 2021) b
        LIMIT 100
    ";
    let (p4, _) = assert_parity(&stock, &native, scalar_agg_limit_cte_sql, false).await?;
    let e4 = displayable(p4.as_ref()).indent(false).to_string();
    assert!(
        e4.contains("(shared, consumers=2)")
            && e4.matches("NativeParquet[t").count() == 1,
        "LIMIT above ungrouped scalar aggregates over filter-factored CTE should still share, got:\n{e4}"
    );

    Ok(())
}
