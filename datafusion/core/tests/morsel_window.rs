// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(feature = "sql", feature = "parquet"))]

use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;

use arrow::array::{
    Decimal128Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::config::MorselMode;
use datafusion::common::hash_utils::{RandomState, create_hashes};
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{FairSpillPool, GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::morsel::MorselQueryPlanner;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use futures::StreamExt;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;

fn stock_context(workers: usize, batch_size: usize) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = MorselMode::Off;
    SessionContext::new_with_config(config)
}

fn morsel_context(workers: usize, batch_size: usize, mode: MorselMode) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = mode;
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(workers).unwrap(),
        )))
        .build();
    SessionContext::new_with_state(state)
}

fn morsel_context_with_runtime(
    workers: usize,
    batch_size: usize,
    pool: Arc<dyn MemoryPool>,
    disk_mode: DiskManagerMode,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = MorselMode::Required;
    config.options_mut().execution.sort_spill_reservation_bytes = 32 * 1024;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .with_disk_manager_builder(DiskManagerBuilder::default().with_mode(disk_mode))
        .build_arc()?;
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_runtime_env(runtime)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(workers).unwrap(),
        )))
        .build();
    Ok(SessionContext::new_with_state(state))
}

async fn physical(ctx: &SessionContext, sql: &str) -> Result<Arc<dyn ExecutionPlan>> {
    ctx.sql(sql).await?.create_physical_plan().await
}

fn to_rows(batches: &[RecordBatch], sorted: bool) -> Result<Vec<OwnedRow>> {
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
    let mut rows = Vec::new();
    for batch in batches {
        if batch.num_rows() == 0 {
            continue;
        }
        let converted = converter.convert_columns(batch.columns())?;
        rows.extend(converted.iter().map(|r| r.owned()));
    }
    if sorted {
        rows.sort();
    }
    Ok(rows)
}

async fn assert_window_parity(
    stock: &SessionContext,
    morsel: &SessionContext,
    sql: &str,
    ordered: bool,
) -> Result<()> {
    let stock_plan = physical(stock, sql).await?;
    let morsel_plan = physical(morsel, sql).await?;
    let plan_str = displayable(morsel_plan.as_ref()).indent(true).to_string();
    assert!(
        plan_str.contains("MorselExec") && plan_str.contains("WindowSink"),
        "expected native MorselExec WindowSink plan for:\n{sql}\ngot:\n{plan_str}"
    );
    let stock_batches = collect(stock_plan, stock.task_ctx()).await?;
    let morsel_batches = collect(morsel_plan, morsel.task_ctx()).await?;
    let stock_rows = to_rows(&stock_batches, !ordered)?;
    let morsel_rows = to_rows(&morsel_batches, !ordered)?;
    assert_eq!(
        morsel_rows.len(),
        stock_rows.len(),
        "row count mismatch for:\n{sql}"
    );
    assert_eq!(morsel_rows, stock_rows, "row value mismatch for:\n{sql}");
    Ok(())
}

fn register_sales_table(ctx: &SessionContext) -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("dept", DataType::Utf8, true),
        Field::new("grp", DataType::Int32, true),
        Field::new("ts", DataType::Int32, true),
        Field::new("val", DataType::Int64, true),
        Field::new("fval", DataType::Float64, true),
        Field::new("dval", DataType::Decimal128(10, 2), true),
    ]));

    let mut batches = Vec::new();
    let depts = [Some("a"), Some("b"), Some("c"), None];
    let mut id = 0i32;
    for chunk in 0..4 {
        let mut ids = Vec::new();
        let mut dept_vec = Vec::new();
        let mut grp_vec = Vec::new();
        let mut ts_vec = Vec::new();
        let mut val_vec = Vec::new();
        let mut fval_vec = Vec::new();
        let mut dval_vec = Vec::new();
        for i in 0..32 {
            id += 1;
            ids.push(id);
            dept_vec.push(depts[(chunk + i) % depts.len()]);
            grp_vec.push(if i % 7 == 0 {
                None
            } else {
                Some((i % 5) as i32)
            });
            // Intentional ties and NULLs in ordering column
            ts_vec.push(if i % 9 == 0 {
                None
            } else {
                Some(((i * 3 + chunk) % 11) as i32)
            });
            val_vec.push(if i % 11 == 0 {
                None
            } else {
                Some(((id * 17) % 41) as i64 - 10)
            });
            fval_vec.push(if i % 13 == 0 {
                None
            } else if i % 17 == 0 {
                Some(-0.0)
            } else if i % 19 == 0 {
                Some(0.0)
            } else {
                Some(((id * 7) % 23) as f64 * 0.5)
            });
            dval_vec.push(if i % 11 == 0 {
                None
            } else {
                Some(((id * 13) % 97) as i128 * 25)
            });
        }
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(dept_vec)),
                Arc::new(Int32Array::from(grp_vec)),
                Arc::new(Int32Array::from(ts_vec)),
                Arc::new(Int64Array::from(val_vec)),
                Arc::new(Float64Array::from(fval_vec)),
                Arc::new(
                    Decimal128Array::from(dval_vec).with_precision_and_scale(10, 2)?,
                ),
            ],
        )?);
    }

    let table = Arc::new(MemTable::try_new(schema, vec![batches])?);
    ctx.register_table("sales", table)?;
    Ok(())
}

#[tokio::test]
async fn morsel_window_ranking_functions_parity() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required);
    register_sales_table(&stock)?;
    register_sales_table(&morsel)?;

    let queries = [
        // Partitioned ROW_NUMBER, RANK, DENSE_RANK with ties and NULLs
        "SELECT id, dept, ts, \
                ROW_NUMBER() OVER (PARTITION BY dept ORDER BY ts ASC NULLS FIRST, id ASC) AS rn, \
                RANK() OVER (PARTITION BY dept ORDER BY ts ASC NULLS FIRST) AS rk, \
                DENSE_RANK() OVER (PARTITION BY dept ORDER BY ts ASC NULLS FIRST) AS drk \
         FROM sales ORDER BY id",
        // DESC NULLS LAST
        "SELECT id, dept, grp, ts, \
                RANK() OVER (PARTITION BY dept, grp ORDER BY ts DESC NULLS LAST, val ASC NULLS FIRST) AS rk, \
                DENSE_RANK() OVER (PARTITION BY dept, grp ORDER BY ts DESC NULLS LAST, val ASC NULLS FIRST) AS drk \
         FROM sales ORDER BY id",
        // Unpartitioned OVER (ORDER BY ...)
        "SELECT id, ts, \
                ROW_NUMBER() OVER (ORDER BY ts DESC NULLS FIRST, id ASC) AS rn, \
                RANK() OVER (ORDER BY ts DESC NULLS FIRST) AS rk, \
                DENSE_RANK() OVER (ORDER BY ts DESC NULLS FIRST) AS drk \
         FROM sales ORDER BY id",
        // Window -> Filter(rn <= K) Top-N pattern (q44/q49/q67/q70/q86)
        "SELECT id, dept, rk FROM ( \
            SELECT id, dept, RANK() OVER (PARTITION BY dept ORDER BY val DESC NULLS LAST, id ASC) AS rk \
            FROM sales \
         ) t WHERE rk <= 3 ORDER BY dept NULLS LAST, rk, id",
        // Unpartitioned Window -> Filter(rk < 11)
        "SELECT id, rk FROM ( \
            SELECT id, RANK() OVER (ORDER BY val ASC NULLS LAST) AS rk FROM sales \
         ) t WHERE rk < 11 ORDER BY rk, id",
    ];

    for sql in queries {
        assert_window_parity(&stock, &morsel, sql, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn morsel_window_value_navigation_parity() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required);
    register_sales_table(&stock)?;
    register_sales_table(&morsel)?;

    let queries = [
        "SELECT id, dept, ts, val, \
                LAG(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC) AS prev_val, \
                LAG(val, 2, -999) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC) AS prev2_val, \
                LEAD(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC) AS next_val, \
                LEAD(val, 3, 777) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC) AS next3_val, \
                FIRST_VALUE(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC) AS fv, \
                LAST_VALUE(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS lv \
         FROM sales ORDER BY id",
        "SELECT id, val, \
                LAG(val, 1) OVER (ORDER BY id DESC) AS prev_unpart, \
                LEAD(val, 2, 0) OVER (ORDER BY id DESC) AS next_unpart, \
                FIRST_VALUE(dept) OVER (ORDER BY id ASC) AS first_dept \
         FROM sales ORDER BY id",
    ];

    for sql in queries {
        assert_window_parity(&stock, &morsel, sql, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn morsel_window_aggregates_and_frames_parity() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required);
    register_sales_table(&stock)?;
    register_sales_table(&morsel)?;

    let queries = [
        // Full partition aggregates (q12/q20/q53/q63/q89/q98 pattern)
        "SELECT id, dept, \
                SUM(val) OVER (PARTITION BY dept) AS s_val, \
                AVG(val) OVER (PARTITION BY dept) AS a_val, \
                COUNT(val) OVER (PARTITION BY dept) AS c_val, \
                COUNT(*) OVER (PARTITION BY dept) AS c_all, \
                MIN(val) OVER (PARTITION BY dept) AS min_val, \
                MAX(val) OVER (PARTITION BY dept) AS max_val, \
                SUM(dval) OVER (PARTITION BY dept) AS s_dec, \
                AVG(fval) OVER (PARTITION BY dept) AS a_flt \
         FROM sales ORDER BY id",
        // Unpartitioned full-table OVER ()
        "SELECT id, \
                SUM(val) OVER () AS total_val, \
                COUNT(*) OVER () AS total_rows, \
                MAX(dval) OVER () AS max_dec \
         FROM sales ORDER BY id",
        // Ordered ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW (q51 pattern)
        "SELECT id, dept, ts, \
                SUM(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume_sum, \
                MAX(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume_max, \
                AVG(fval) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cume_avg \
         FROM sales ORDER BY id",
        // Default RANGE frame with peer ties
        "SELECT id, dept, ts, \
                SUM(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST) AS range_sum, \
                COUNT(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST) AS range_cnt \
         FROM sales ORDER BY id",
        // Sliding ROWS frame
        "SELECT id, dept, ts, \
                SUM(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN 2 PRECEDING AND 1 FOLLOWING) AS slide_sum, \
                AVG(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING) AS slide_avg, \
                MIN(val) OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST, id ASC ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS suffix_min \
         FROM sales ORDER BY id",
        // Float partition key (-0.0 vs +0.0 and NULLs)
        "SELECT id, fval, SUM(val) OVER (PARTITION BY fval) AS s_fval, COUNT(*) OVER (PARTITION BY fval) AS c_fval \
         FROM sales ORDER BY id",
        // Aggregate inside Window + ROLLUP + GROUPING() (q36/q70/q86 pattern)
        "SELECT dept, grp, SUM(val) AS sum_v, \
                GROUPING(dept) + GROUPING(grp) AS lochierarchy, \
                RANK() OVER ( \
                    PARTITION BY GROUPING(dept) + GROUPING(grp), \
                                 CASE WHEN GROUPING(grp) = 0 THEN dept END \
                    ORDER BY SUM(val) DESC NULLS LAST \
                ) AS rnk \
         FROM sales \
         GROUP BY ROLLUP(dept, grp) \
         ORDER BY lochierarchy DESC, dept NULLS LAST, grp NULLS LAST",
    ];

    for sql in queries {
        assert_window_parity(&stock, &morsel, sql, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn morsel_window_stacked_and_cte_and_empty_parity() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required);
    register_sales_table(&stock)?;
    register_sales_table(&morsel)?;

    // Empty input table
    let empty_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let empty_table = Arc::new(MemTable::try_new(empty_schema, vec![vec![]])?);
    stock.register_table("empty_t", Arc::clone(&empty_table) as _)?;
    morsel.register_table("empty_t", empty_table)?;

    let queries = [
        // Empty input table
        "SELECT k, ROW_NUMBER() OVER (PARTITION BY k ORDER BY v) AS rn, SUM(v) OVER (PARTITION BY k) AS s FROM empty_t",
        // Filtered-to-empty input
        "SELECT id, RANK() OVER (PARTITION BY dept ORDER BY val DESC) AS rk FROM sales WHERE id < 0",
        // Zero-input-column window
        "SELECT ROW_NUMBER() OVER () AS rn FROM sales ORDER BY rn",
        // Stacked Window nodes with different PARTITION BY / ORDER BY (q47/q49/q57 pattern)
        "SELECT id, dept, grp, \
                SUM(val) OVER (PARTITION BY dept) AS dept_sum, \
                RANK() OVER (PARTITION BY grp ORDER BY val DESC NULLS LAST, id ASC) AS grp_rk, \
                ROW_NUMBER() OVER (ORDER BY ts ASC NULLS LAST, id ASC) AS global_rn \
         FROM sales ORDER BY id",
        // CTE with stacked windows + 3-way self-join (q47/q57 pattern)
        "WITH v1 AS ( \
            SELECT dept, ts, SUM(val) AS sum_sales, \
                   AVG(SUM(val)) OVER (PARTITION BY dept) AS avg_sales, \
                   RANK() OVER (PARTITION BY dept ORDER BY ts ASC NULLS LAST) AS rn \
            FROM sales \
            WHERE dept IS NOT NULL AND ts IS NOT NULL \
            GROUP BY dept, ts \
         ) \
         SELECT v1.dept, v1.ts, v1.sum_sales, v1.avg_sales, \
                v1_lag.sum_sales AS psum, v1_lead.sum_sales AS nsum \
         FROM v1 \
         JOIN v1 v1_lag ON v1.dept = v1_lag.dept AND v1.rn = v1_lag.rn + 1 \
         JOIN v1 v1_lead ON v1.dept = v1_lead.dept AND v1.rn = v1_lead.rn - 1 \
         ORDER BY v1.dept, v1.ts",
        // FULL OUTER JOIN -> Window (q51 pattern)
        "WITH w AS ( \
            SELECT grp AS item_sk, ts AS d, SUM(val) AS w_sales \
            FROM sales WHERE dept = 'a' AND grp IS NOT NULL AND ts IS NOT NULL \
            GROUP BY grp, ts \
         ), s AS ( \
            SELECT grp AS item_sk, ts AS d, SUM(val) AS s_sales \
            FROM sales WHERE dept = 'b' AND grp IS NOT NULL AND ts IS NOT NULL \
            GROUP BY grp, ts \
         ) \
         SELECT item_sk, d, \
                MAX(w_sales) OVER (PARTITION BY item_sk ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS wc, \
                MAX(s_sales) OVER (PARTITION BY item_sk ORDER BY d ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS sc \
         FROM ( \
            SELECT COALESCE(w.item_sk, s.item_sk) AS item_sk, \
                   COALESCE(w.d, s.d) AS d, \
                   w.w_sales, s.s_sales \
            FROM w FULL OUTER JOIN s ON w.item_sk = s.item_sk AND w.d = s.d \
         ) j \
         ORDER BY item_sk, d",
    ];

    for sql in queries {
        assert_window_parity(&stock, &morsel, sql, true).await?;
    }
    Ok(())
}

#[tokio::test]
async fn morsel_window_parquet_parallel_and_spill_parity() -> Result<()> {
    let dir = TempDir::new()?;
    let path = dir.path().join("window_data.parquet");
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("part_key", DataType::Int32, false),
        Field::new("ord_key", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
        Field::new("amount", DataType::Int64, false),
    ]));

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(512))
        .build();
    let file = File::create(&path)?;
    let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
    // 4,096 rows across 128 distinct partitions (exercises all 64 radix partitions + spilling)
    let mut id = 0i32;
    for rg in 0..8 {
        let mut ids = Vec::with_capacity(512);
        let mut parts = Vec::with_capacity(512);
        let mut ords = Vec::with_capacity(512);
        let mut payloads = Vec::with_capacity(512);
        let mut amounts = Vec::with_capacity(512);
        for i in 0..512 {
            id += 1;
            ids.push(id);
            parts.push((id * 37 + rg) % 128);
            ords.push((id * 53 + i) % 97);
            payloads.push(format!("row_payload_padding_{id:06}_{rg:02}"));
            amounts.push(((id * 19) % 1000) as i64);
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(parts)),
                Arc::new(Int32Array::from(ords)),
                Arc::new(StringArray::from(payloads)),
                Arc::new(Int64Array::from(amounts)),
            ],
        )?;
        writer.write(&batch)?;
    }
    writer.close()?;

    let stock = stock_context(4, 256);
    stock
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;

    let sql = "SELECT id, part_key, \
                      ROW_NUMBER() OVER (PARTITION BY part_key ORDER BY ord_key ASC, id ASC) AS rn, \
                      SUM(amount) OVER (PARTITION BY part_key ORDER BY ord_key ASC, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_amt, \
                      AVG(amount) OVER (PARTITION BY part_key) AS part_avg \
               FROM pq_win \
               ORDER BY id";

    // 1. Unbounded in-memory parallel execution
    let morsel = morsel_context(4, 256, MorselMode::Required);
    morsel
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    assert_window_parity(&stock, &morsel, sql, true).await?;

    // 2. Tight-memory pure-Window spilling with GreedyMemoryPool (forces disk spill)
    let pure_window_sql = "SELECT id, part_key, \
                                  ROW_NUMBER() OVER (PARTITION BY part_key ORDER BY ord_key ASC, id ASC) AS rn, \
                                  SUM(amount) OVER (PARTITION BY part_key ORDER BY ord_key ASC, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_amt, \
                                  AVG(amount) OVER (PARTITION BY part_key) AS part_avg \
                           FROM pq_win";
    let greedy_spill_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(256 * 1024));
    let morsel_greedy_spill = morsel_context_with_runtime(
        4,
        256,
        Arc::clone(&greedy_spill_pool),
        DiskManagerMode::OsTmpDirectory,
    )?;
    morsel_greedy_spill
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let spill_plan = physical(&morsel_greedy_spill, pure_window_sql).await?;
    let morsel_spill_batches =
        collect(Arc::clone(&spill_plan), morsel_greedy_spill.task_ctx()).await?;
    let stock_pure_batches =
        collect(physical(&stock, pure_window_sql).await?, stock.task_ctx()).await?;
    assert_eq!(
        to_rows(&morsel_spill_batches, true)?,
        to_rows(&stock_pure_batches, true)?,
        "spilled pure-window output must match stock DataFusion"
    );
    let spill_count = spill_plan
        .metrics()
        .and_then(|m| m.spill_count())
        .unwrap_or(0);
    assert!(
        spill_count > 0,
        "expected tight-memory Window to spill to disk, got spill_count={spill_count}"
    );
    assert_eq!(
        greedy_spill_pool.reserved(),
        0,
        "greedy memory pool must be fully released after spilled window execution"
    );

    // 2b. Tight-memory Window + PostSort spilling with FairSpillPool
    let spill_pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(512 * 1024));
    let morsel_spill = morsel_context_with_runtime(
        4,
        256,
        Arc::clone(&spill_pool),
        DiskManagerMode::OsTmpDirectory,
    )?;
    morsel_spill
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    assert_window_parity(&stock, &morsel_spill, sql, true).await?;
    assert_eq!(
        spill_pool.reserved(),
        0,
        "memory pool must be fully released after spilled window+sort execution"
    );

    // 3. Cancellation mid-stream releases all memory reservations
    let cancel_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let morsel_cancel = morsel_context_with_runtime(
        4,
        64,
        Arc::clone(&cancel_pool),
        DiskManagerMode::OsTmpDirectory,
    )?;
    morsel_cancel
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let plan = physical(&morsel_cancel, sql).await?;
    let mut stream = plan.execute(0, morsel_cancel.task_ctx())?;
    let first_batch = stream.next().await.transpose()?;
    assert!(first_batch.is_some());
    drop(stream);
    // Give spawned supervisor a brief moment to observe closed channel and drop state
    for _ in 0..50 {
        if cancel_pool.reserved() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        cancel_pool.reserved(),
        0,
        "memory pool must be fully released after cancelling window stream"
    );

    // 4. Non-spillable tiny pool returns ResourcesExhausted and releases all memory
    let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024));
    let morsel_oom = morsel_context_with_runtime(
        4,
        256,
        Arc::clone(&tiny_pool),
        DiskManagerMode::Disabled,
    )?;
    morsel_oom
        .register_parquet(
            "pq_win",
            path.to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let oom_plan = physical(&morsel_oom, sql).await?;
    let err = collect(oom_plan, morsel_oom.task_ctx())
        .await
        .expect_err("expected ResourcesExhausted on non-spillable tiny pool");
    assert!(
        matches!(err, DataFusionError::ResourcesExhausted(_))
            || err.to_string().contains("Resources exhausted"),
        "expected ResourcesExhausted, got: {err}"
    );
    for _ in 0..50 {
        if tiny_pool.reserved() == 0 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(
        tiny_pool.reserved(),
        0,
        "memory pool must be fully released after window OOM"
    );

    Ok(())
}

#[tokio::test]
async fn morsel_window_utf8view_many_partitions_and_skew_spill_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("cat", DataType::Utf8View, true),
        Field::new("brand", DataType::Utf8View, true),
        Field::new("ord", DataType::Int32, false),
        Field::new("val", DataType::Int64, false),
    ]));

    // 2,400 rows across 800 distinct (cat, brand) Utf8View partitions of 3 rows each
    // (exercises StringView zero-copy input slicing and Utf8View window output concat).
    let mut batches = Vec::new();
    let mut id = 0i32;
    for chunk in 0..8 {
        let mut ids = Vec::with_capacity(300);
        let mut cats = Vec::with_capacity(300);
        let mut brands = Vec::with_capacity(300);
        let mut ords = Vec::with_capacity(300);
        let mut vals = Vec::with_capacity(300);
        for i in 0..300 {
            id += 1;
            let group_id = chunk * 100 + i / 3;
            ids.push(id);
            cats.push(Some(format!("category_long_name_{:04}", group_id % 40)));
            brands.push(Some(format!("brand_long_identifier_{group_id:05}")));
            ords.push(i % 3);
            vals.push((id * 11) as i64);
        }
        batches.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringViewArray::from(cats)),
                Arc::new(StringViewArray::from(brands)),
                Arc::new(Int32Array::from(ords)),
                Arc::new(Int64Array::from(vals)),
            ],
        )?);
    }

    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![batches])?);
    let stock = stock_context(4, 128);
    let morsel = morsel_context(4, 128, MorselMode::Required);
    stock.register_table("sv", Arc::clone(&table) as _)?;
    morsel.register_table("sv", Arc::clone(&table) as _)?;

    let sql = "SELECT id, cat, brand, \
                      RANK() OVER (PARTITION BY cat, brand ORDER BY ord ASC, id ASC) AS rk, \
                      LAG(brand) OVER (PARTITION BY cat, brand ORDER BY ord ASC, id ASC) AS prev_brand, \
                      SUM(val) OVER (PARTITION BY cat, brand) AS part_sum \
               FROM sv ORDER BY id";
    assert_window_parity(&stock, &morsel, sql, true).await?;

    // Tight-memory finalize-time spill on a skewed dataset (90% of rows in one
    // partition key, 10% across 20 keys) verifying Stock parity and zero leaked memory.
    let skew_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("k", DataType::Int32, false),
        Field::new("ord", DataType::Int32, false),
        Field::new("pad", DataType::Utf8, false),
    ]));
    let mut skew_batches = Vec::new();
    let mut sid = 0i32;
    for _ in 0..8 {
        let mut ids = Vec::with_capacity(256);
        let mut ks = Vec::with_capacity(256);
        let mut ords = Vec::with_capacity(256);
        let mut pads = Vec::with_capacity(256);
        for i in 0..256 {
            sid += 1;
            ids.push(sid);
            // 90% of rows share k = 0, 10% share k = 1..20
            ks.push(if i % 10 == 0 { i / 10 + 1 } else { 0 });
            ords.push((sid * 31) % 500);
            pads.push(format!("skew_payload_padding_{sid:06}_abcdefghijkl"));
        }
        skew_batches.push(RecordBatch::try_new(
            Arc::clone(&skew_schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(ks)),
                Arc::new(Int32Array::from(ords)),
                Arc::new(StringArray::from(pads)),
            ],
        )?);
    }
    let skew_table = Arc::new(MemTable::try_new(
        Arc::clone(&skew_schema),
        vec![skew_batches],
    )?);
    stock.register_table("skew_w", Arc::clone(&skew_table) as _)?;

    let skew_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(192 * 1024));
    let morsel_skew = morsel_context_with_runtime(
        2,
        128,
        Arc::clone(&skew_pool),
        DiskManagerMode::OsTmpDirectory,
    )?;
    morsel_skew.register_table("skew_w", skew_table)?;

    let skew_sql = "SELECT id, k, \
                           ROW_NUMBER() OVER (PARTITION BY k ORDER BY ord ASC, id ASC) AS rn, \
                           COUNT(*) OVER (PARTITION BY k) AS cnt \
                    FROM skew_w";
    let stock_batches =
        collect(physical(&stock, skew_sql).await?, stock.task_ctx()).await?;
    let morsel_batches = collect(
        physical(&morsel_skew, skew_sql).await?,
        morsel_skew.task_ctx(),
    )
    .await?;
    assert_eq!(
        to_rows(&morsel_batches, true)?,
        to_rows(&stock_batches, true)?,
        "skewed spilled window output must match stock DataFusion"
    );
    assert_eq!(
        skew_pool.reserved(),
        0,
        "skew spill memory pool must be fully released"
    );

    Ok(())
}

#[tokio::test]
async fn morsel_window_many_small_batches_no_spurious_spill() -> Result<()> {
    // Regression test for slice memory accounting in `evaluate_partition_batches`:
    // `RadixChunk::part_slice` shares the permuted chunk's underlying buffers across
    // all 64 radix partitions, so charging full buffer size per slice caused parallel
    // workers to reserve ~W * total_input and trigger spurious spills even when the
    // memory pool had plenty of headroom (2x-4x the input size).
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("o", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));

    let rows_per_batch = 1024usize;
    let num_batches = 128usize;
    let mut batches = Vec::with_capacity(num_batches);
    let mut input_bytes = 0usize;
    for b in 0..num_batches {
        let mut ps = Vec::with_capacity(rows_per_batch);
        let mut os = Vec::with_capacity(rows_per_batch);
        let mut vs = Vec::with_capacity(rows_per_batch);
        for i in 0..rows_per_batch {
            let row = (b * rows_per_batch + i) as i64;
            ps.push((row * 37) % 1024);
            os.push((row * 53) % 10_000);
            vs.push(row);
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(os)),
                Arc::new(Int64Array::from(vs)),
            ],
        )?;
        input_bytes += batch.get_array_memory_size();
        batches.push(batch);
    }

    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![batches])?);
    let sql = "SELECT p, o, v, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, v ASC) AS rn \
         FROM t";

    let stock = stock_context(8, 1024);
    stock.register_table("t", Arc::clone(&table) as _)?;
    let expected = to_rows(
        &collect(physical(&stock, sql).await?, stock.task_ctx()).await?,
        true,
    )?;

    for mult in [2usize, 4] {
        let pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(input_bytes * mult));
        let morsel = morsel_context_with_runtime(
            8,
            1024,
            Arc::clone(&pool),
            DiskManagerMode::OsTmpDirectory,
        )?;
        morsel.register_table("t", Arc::clone(&table) as _)?;

        let plan = physical(&morsel, sql).await?;
        let actual_batches = collect(Arc::clone(&plan), morsel.task_ctx()).await?;
        let actual = to_rows(&actual_batches, true)?;
        assert_eq!(actual, expected, "parity mismatch at {mult}x input pool");

        let spill_count = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
        assert_eq!(
            spill_count, 0,
            "expected zero spills at {mult}x input pool ({input_bytes} B input), got {spill_count}"
        );
        assert_eq!(
            pool.reserved(),
            0,
            "memory pool must be fully released after execution at {mult}x input pool"
        );
    }

    Ok(())
}

#[tokio::test]
async fn morsel_window_self_join_and_stacked_unpartitioned_no_memory_blowup() -> Result<()>
{
    // Regression tests for:
    // 1. Downstream memory overcounting when `flush_window_chunk` emitted zero-copy
    //    slices of a large sorted partition into `MorselHashJoinBuild`.
    // 2. Unpartitioned `WindowPartitionStore` (`radix_bits == 0`) overcounting
    //    zero-copy input slices in stacked unpartitioned (`q49`-shaped) windows.
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int64, false),
        Field::new("o", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));

    let rows_per_batch = 1024usize;
    let num_batches = 128usize; // 131,072 rows
    let mut batches = Vec::with_capacity(num_batches);
    let mut input_bytes = 0usize;
    for b in 0..num_batches {
        let mut ps = Vec::with_capacity(rows_per_batch);
        let mut os = Vec::with_capacity(rows_per_batch);
        let mut vs = Vec::with_capacity(rows_per_batch);
        for i in 0..rows_per_batch {
            let row = (b * rows_per_batch + i) as i64;
            ps.push((row * 37) % 4);
            os.push((row * 53) % 10_000);
            vs.push(row);
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ps)),
                Arc::new(Int64Array::from(os)),
                Arc::new(Int64Array::from(vs)),
            ],
        )?;
        input_bytes += batch.get_array_memory_size();
        batches.push(batch);
    }

    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![batches])?);
    let stock = stock_context(8, 1024);
    stock.register_table("t", Arc::clone(&table) as _)?;

    let cases = [
        (
            "window_self_join",
            "WITH w AS (SELECT p, v, RANK() OVER (PARTITION BY p ORDER BY o, v) rk FROM t) \
             SELECT a.v, a.rk, b.rk FROM w a JOIN w b ON a.p = b.p AND a.rk = b.rk + 1",
        ),
        (
            "stacked_unpartitioned_q49",
            "SELECT v, r1, r2 FROM ( \
                SELECT v, RANK() OVER (ORDER BY o, v) r1, RANK() OVER (ORDER BY v DESC) r2 \
                FROM t \
             ) x WHERE r1 <= 10 OR r2 <= 10",
        ),
    ];

    for (label, sql) in cases {
        let expected = to_rows(
            &collect(physical(&stock, sql).await?, stock.task_ctx()).await?,
            true,
        )?;

        // 1. Disk disabled: must succeed cleanly without ResourcesExhausted
        let nodisk_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(input_bytes * 8));
        let morsel_nodisk = morsel_context_with_runtime(
            8,
            1024,
            Arc::clone(&nodisk_pool),
            DiskManagerMode::Disabled,
        )?;
        morsel_nodisk.register_table("t", Arc::clone(&table) as _)?;
        let plan = physical(&morsel_nodisk, sql).await?;
        let actual = to_rows(
            &collect(Arc::clone(&plan), morsel_nodisk.task_ctx()).await?,
            true,
        )?;
        assert_eq!(actual, expected, "{label} (no-disk) parity mismatch");
        assert_eq!(
            nodisk_pool.reserved(),
            0,
            "{label} (no-disk) memory pool must be fully released"
        );

        // 2. Disk enabled: must succeed with 0 spills
        let disk_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(input_bytes * 8));
        let morsel_disk = morsel_context_with_runtime(
            8,
            1024,
            Arc::clone(&disk_pool),
            DiskManagerMode::OsTmpDirectory,
        )?;
        morsel_disk.register_table("t", Arc::clone(&table) as _)?;
        let plan = physical(&morsel_disk, sql).await?;
        let actual = to_rows(
            &collect(Arc::clone(&plan), morsel_disk.task_ctx()).await?,
            true,
        )?;
        assert_eq!(actual, expected, "{label} (disk) parity mismatch");
        let spill_count = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
        assert_eq!(
            spill_count, 0,
            "{label}: expected 0 spills at 8x input pool, got {spill_count}"
        );
        assert_eq!(
            disk_pool.reserved(),
            0,
            "{label} (disk) memory pool must be fully released"
        );
    }

    Ok(())
}

#[tokio::test]
async fn morsel_window_out_of_core_ingest_recursive_split_and_sorted_fallback_parity()
-> Result<()> {
    // Forces all three Window out-of-core spill paths under a tight GreedyMemoryPool:
    // (a) ingestion-time spilling in `WindowPartitionStore::push_permuted_batch`,
    // (b) recursive radix split in `finalize_spilled_partition` (L0 bits [51..57)
    //     colliding, L1 bits [47..51) spread uniformly), and
    // (c) `finalize_sorted_spill_fallback` (L0+L1 bits [47..57) all colliding so
    //     L1 split makes no progress, while each individual PARTITION BY group is small).
    const GROUP_HASH_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
    let rs = RandomState::with_seed(GROUP_HASH_SEED);

    let mine_keys = |count: usize, collide_l1: bool| -> Result<Vec<i64>> {
        let mut out = Vec::with_capacity(count);
        let mut base = 0i64;
        let mut hashes = vec![0u64; 8192];
        while out.len() < count {
            let cands: Vec<i64> = (base..base + 8192).collect();
            let arr: arrow::array::ArrayRef = Arc::new(Int64Array::from(cands.clone()));
            hashes.fill(0);
            create_hashes(&[arr], &rs, &mut hashes)?;
            for (i, &h) in hashes.iter().enumerate() {
                let matched = if collide_l1 {
                    (h >> 47).trailing_zeros() >= 10
                } else {
                    (h >> 51).trailing_zeros() >= 6
                };
                if matched {
                    out.push(cands[i]);
                    if out.len() >= count {
                        break;
                    }
                }
            }
            base += 8192;
        }
        Ok(out)
    };

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("o", DataType::Int64, false),
        Field::new("v", DataType::Int64, true),
        Field::new("pad", DataType::Utf8, false),
    ]));
    let pad_str = "p".repeat(160);

    let make_colliding_table = |keys: &[i64]| -> Result<Arc<MemTable>> {
        let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
        for rep in 0..3i64 {
            for (chunk_idx, chunk) in keys.chunks(256).enumerate() {
                let mut ks: Vec<Option<i64>> = Vec::with_capacity(chunk.len() + 1);
                let mut os: Vec<i64> = Vec::with_capacity(chunk.len() + 1);
                let mut vs: Vec<Option<i64>> = Vec::with_capacity(chunk.len() + 1);
                let mut pads: Vec<String> = Vec::with_capacity(chunk.len() + 1);
                // Include NULL partition keys alongside colliding keys.
                ks.push(None);
                os.push(rep * 100 + chunk_idx as i64);
                vs.push(Some(rep + 1));
                pads.push(format!("{pad_str}_null_{rep}_{chunk_idx:03}"));
                for (j, &k) in chunk.iter().enumerate() {
                    ks.push(Some(k));
                    os.push(((j as i64) * 19 + rep * 11) % 251);
                    vs.push(if (j + rep as usize).is_multiple_of(9) {
                        None
                    } else {
                        Some(((j as i64) * 7 + rep * 3) % 100)
                    });
                    pads.push(format!("{pad_str}_{rep}_{j:04}"));
                }
                parts[(rep as usize * 8 + chunk_idx) % 4].push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(ks)),
                        Arc::new(Int64Array::from(os)),
                        Arc::new(Int64Array::from(vs)),
                        Arc::new(StringArray::from(pads)),
                    ],
                )?);
            }
        }
        Ok(Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?))
    };

    let sql = "SELECT k, o, v, \
                      ROW_NUMBER() OVER (PARTITION BY k ORDER BY o ASC, pad ASC) AS rn, \
                      RANK() OVER (PARTITION BY k ORDER BY o ASC) AS rk, \
                      SUM(v) OVER (PARTITION BY k ORDER BY o ASC, pad ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum, \
                      LAG(v) OVER (PARTITION BY k ORDER BY o ASC, pad ASC) AS prev_v \
               FROM t";

    for (label, key_count, collide_l1) in [
        ("ingest_and_recursive_l1_split", 1_500usize, false),
        ("ingest_and_sorted_spill_fallback", 1_024usize, true),
    ] {
        let keys = mine_keys(key_count, collide_l1)?;
        let table = make_colliding_table(&keys)?;

        let stock = stock_context(4, 256);
        stock.register_table("t", Arc::clone(&table) as _)?;
        let expected = to_rows(
            &collect(physical(&stock, sql).await?, stock.task_ctx()).await?,
            true,
        )?;

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let morsel = morsel_context_with_runtime(
            4,
            256,
            Arc::clone(&pool),
            DiskManagerMode::OsTmpDirectory,
        )?;
        morsel.register_table("t", Arc::clone(&table) as _)?;

        let plan = physical(&morsel, sql).await?;
        let actual_batches = collect(Arc::clone(&plan), morsel.task_ctx()).await?;
        let actual = to_rows(&actual_batches, true)?;
        assert_eq!(actual, expected, "{label}: parity mismatch");

        let metrics = plan.metrics().expect("expected execution metrics");
        let spill_count = metrics.spill_count().unwrap_or(0);
        let spilled_bytes = metrics.spilled_bytes().unwrap_or(0);
        assert!(
            spill_count > 0 && spilled_bytes > 0,
            "{label}: expected spill_count > 0 and spilled_bytes > 0, got count={spill_count}, bytes={spilled_bytes}"
        );
        drop(plan);
        assert_eq!(
            pool.reserved(),
            0,
            "{label}: memory pool must be fully released"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn morsel_window_top_n_sql_parity_and_edge_cases() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, true),
        Field::new("p2", DataType::Utf8, true),
        Field::new("o", DataType::Int32, true),
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Float64, true),
    ]));

    // Build 4 partitions of batches with NULL partition keys, NULL order keys,
    // and heavy ties crossing K across multiple partitions and workers.
    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    let mut next_id = 1i64;
    for b in 0..8 {
        let mut ps = Vec::new();
        let mut p2s = Vec::new();
        let mut os = Vec::new();
        let mut ids = Vec::new();
        let mut vs = Vec::new();
        for i in 0..80 {
            let g = (b * 80 + i) as i32;
            let p = match g % 7 {
                0 => None,
                k => Some(k),
            };
            let p2 = match g % 3 {
                0 => None,
                1 => Some("alpha"),
                _ => Some("beta"),
            };
            // Heavy ties on `o` (only 6 distinct values + NULL)
            let o = match (g * 31 + b as i32 * 17) % 7 {
                0 => None,
                k => Some((k * 10) - 20),
            };
            let v = if g % 11 == 0 {
                None
            } else {
                Some(((g * 13) % 97) as f64 / 3.0)
            };
            ps.push(p);
            p2s.push(p2);
            os.push(o);
            ids.push(next_id);
            vs.push(v);
            next_id += 1;
        }
        parts[b % 4].push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ps)),
                Arc::new(StringArray::from(p2s)),
                Arc::new(Int32Array::from(os)),
                Arc::new(Int64Array::from(ids)),
                Arc::new(Float64Array::from(vs)),
            ],
        )?);
    }

    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);
    let stock = stock_context(4, 64);
    let morsel = morsel_context(4, 64, MorselMode::Required);
    stock.register_table("t", Arc::clone(&table) as _)?;
    morsel.register_table("t", Arc::clone(&table) as _)?;

    // Queries that MUST fuse `top_n=...` into WindowSink:
    let top_n_queries: &[(&str, &str)] = &[
        // ROW_NUMBER <= K with total order (tie-broken by unique `id`)
        (
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC NULLS FIRST, id ASC) AS rn FROM t \
             ) s WHERE rn <= 5",
            "top_n=row_number(5)",
        ),
        // ROW_NUMBER < K with DESC NULLS LAST
        (
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o DESC NULLS LAST, id DESC) AS rn FROM t \
             ) s WHERE rn < 4",
            "top_n=row_number(3)",
        ),
        // ROW_NUMBER = 1 (multi-column PARTITION BY including NULLs)
        (
            "SELECT p, p2, o, id, rn FROM ( \
                SELECT p, p2, o, id, ROW_NUMBER() OVER (PARTITION BY p, p2 ORDER BY o ASC NULLS LAST, id ASC) AS rn FROM t \
             ) s WHERE rn = 1",
            "top_n=row_number(1)",
        ),
        // Reversed comparison: 3 >= rn
        (
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn FROM t \
             ) s WHERE 3 >= rn",
            "top_n=row_number(3)",
        ),
        // RANK <= K with heavy ties crossing K (no tie-breaker!)
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY o ASC NULLS FIRST) AS rk FROM t \
             ) s WHERE rk <= 3",
            "top_n=rank(3)",
        ),
        // RANK < K with DESC NULLS FIRST and heavy ties
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY o DESC NULLS FIRST) AS rk FROM t \
             ) s WHERE rk < 6",
            "top_n=rank(5)",
        ),
        // RANK = 1 (all tied leaders)
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY o ASC NULLS LAST) AS rk FROM t \
             ) s WHERE rk = 1",
            "top_n=rank(1)",
        ),
        // DENSE_RANK <= K with heavy ties
        (
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (PARTITION BY p ORDER BY o ASC NULLS FIRST) AS dr FROM t \
             ) s WHERE dr <= 3",
            "top_n=dense_rank(3)",
        ),
        // DENSE_RANK < K with DESC NULLS LAST
        (
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (PARTITION BY p ORDER BY o DESC NULLS LAST) AS dr FROM t \
             ) s WHERE dr < 3",
            "top_n=dense_rank(2)",
        ),
        // K = 0 variants (<= 0, < 1, = 0)
        (
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn FROM t \
             ) s WHERE rn <= 0",
            "top_n=row_number(0)",
        ),
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY o ASC) AS rk FROM t \
             ) s WHERE rk < 1",
            "top_n=rank(0)",
        ),
        (
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (PARTITION BY p ORDER BY o ASC) AS dr FROM t \
             ) s WHERE dr = 0",
            "top_n=dense_rank(0)",
        ),
        // AND combined with lower bound (OFFSET-like) + extra post-window predicate
        (
            "SELECT p, o, id, v, rn FROM ( \
                SELECT p, o, id, v, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn FROM t \
             ) s WHERE rn >= 3 AND rn <= 8 AND (v IS NULL OR v > 5.0)",
            "top_n=row_number(8)",
        ),
        // BETWEEN + extra predicate on RANK with ties
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY o ASC) AS rk FROM t \
             ) s WHERE rk BETWEEN 2 AND 10 AND p IS NOT NULL",
            "top_n=rank(10)",
        ),
        // IN list on DENSE_RANK
        (
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (PARTITION BY p ORDER BY o DESC) AS dr FROM t \
             ) s WHERE dr IN (1, 3)",
            "top_n=dense_rank(3)",
        ),
        // Unpartitioned OVER (ORDER BY ...) for ROW_NUMBER, RANK, DENSE_RANK
        (
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (ORDER BY o ASC NULLS FIRST, id ASC) AS rn FROM t \
             ) s WHERE rn <= 10",
            "top_n=row_number(10)",
        ),
        (
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (ORDER BY o ASC NULLS LAST) AS rk FROM t \
             ) s WHERE rk <= 15",
            "top_n=rank(15)",
        ),
        (
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (ORDER BY o DESC NULLS FIRST) AS dr FROM t \
             ) s WHERE dr <= 2",
            "top_n=dense_rank(2)",
        ),
        // Multiple ranking window functions + prefix-safe ROWS running sum
        (
            "SELECT p, o, id, rn, rk, rsum FROM ( \
                SELECT p, o, id, \
                       ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn, \
                       RANK() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rk, \
                       SUM(v) OVER (PARTITION BY p ORDER BY o ASC, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS rsum \
                FROM t \
             ) s WHERE rn <= 4",
            "top_n=row_number(4)",
        ),
        // RANK <= K alongside RANGE running sum (safe because RANK preserves all peer ties)
        (
            "SELECT p, o, id, rk, rsum FROM ( \
                SELECT p, o, id, \
                       RANK() OVER (PARTITION BY p ORDER BY o ASC) AS rk, \
                       SUM(id) OVER (PARTITION BY p ORDER BY o ASC) AS rsum \
                FROM t \
             ) s WHERE rk <= 5",
            "top_n=rank(5)",
        ),
    ];

    for (sql, expected_tag) in top_n_queries {
        let plan = physical(&morsel, sql).await?;
        let plan_str = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            plan_str.contains(expected_tag),
            "expected '{expected_tag}' in plan for:\n{sql}\ngot:\n{plan_str}"
        );
        assert_window_parity(&stock, &morsel, sql, false).await?;
    }

    // Queries that MUST NOT unsafely fuse Top-N (and must still match Stock 100%):
    let non_top_n_queries = [
        // OR predicate: rows with rn > 5 must survive if p = 1
        "SELECT p, o, id, rn FROM ( \
            SELECT p, o, id, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn FROM t \
         ) s WHERE rn <= 3 OR p = 1",
        // LEAD looks ahead past K
        "SELECT p, o, id, rn, nxt FROM ( \
            SELECT p, o, id, \
                   ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn, \
                   LEAD(id, 1) OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS nxt \
            FROM t \
         ) s WHERE rn <= 3",
        // PERCENT_RANK requires total partition row count
        "SELECT p, o, id, rk, pr FROM ( \
            SELECT p, o, id, \
                   RANK() OVER (PARTITION BY p ORDER BY o ASC) AS rk, \
                   PERCENT_RANK() OVER (PARTITION BY p ORDER BY o ASC) AS pr \
            FROM t \
         ) s WHERE rk <= 3",
        // ROW_NUMBER with default RANGE frame SUM (cutting ties would corrupt RANGE sum)
        "SELECT p, o, rn, rsum FROM ( \
            SELECT p, o, \
                   ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC) AS rn, \
                   SUM(o) OVER (PARTITION BY p ORDER BY o ASC) AS rsum \
            FROM t \
         ) s WHERE rn <= 3",
        // UNBOUNDED FOLLOWING frame requires all rows in partition
        "SELECT p, o, id, rn, tot FROM ( \
            SELECT p, o, id, \
                   ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn, \
                   SUM(v) OVER (PARTITION BY p ORDER BY o ASC, id ASC ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) AS tot \
            FROM t \
         ) s WHERE rn <= 3",
    ];

    for sql in non_top_n_queries {
        let plan = physical(&morsel, sql).await?;
        let plan_str = displayable(plan.as_ref()).indent(true).to_string();
        assert!(
            !plan_str.contains("top_n="),
            "did not expect top_n fusion for:\n{sql}\ngot:\n{plan_str}"
        );
        assert_window_parity(&stock, &morsel, sql, false).await?;
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn morsel_window_top_n_reduced_memory_and_tight_spill_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("p", DataType::Int32, false),
        Field::new("o", DataType::Int64, false),
        Field::new("id", DataType::Int64, false),
        Field::new("pad", DataType::Utf8, false),
    ]));

    // 10 partitions x 4,000 rows = 40,000 rows with 128-byte payload (~6 MiB total).
    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    let mut id = 0i64;
    for chunk in 0..40 {
        let mut ps = Vec::with_capacity(1_000);
        let mut os = Vec::with_capacity(1_000);
        let mut ids = Vec::with_capacity(1_000);
        let mut pads = Vec::with_capacity(1_000);
        for i in 0..1_000 {
            let idx = chunk * 1_000 + i;
            let p = (idx % 10) as i32;
            // Deterministic pseudo-random order key with controlled ties for RANK/DENSE_RANK
            let o = ((idx as i64 * 2654435761_i64) & 0x3FFF) - 8192;
            ps.push(p);
            os.push(o);
            ids.push(id);
            pads.push(format!("{id:0120}"));
            id += 1;
        }
        parts[chunk % 4].push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ps)),
                Arc::new(Int64Array::from(os)),
                Arc::new(Int64Array::from(ids)),
                Arc::new(StringArray::from(pads)),
            ],
        )?);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let top_n_sql = "SELECT p, o, id, pad, rn FROM ( \
                         SELECT p, o, id, pad, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn \
                         FROM t \
                     ) s WHERE rn <= 5";
    let full_sort_sql = "SELECT p, o, id, pad, rn FROM ( \
                             SELECT p, o, id, pad, ROW_NUMBER() OVER (PARTITION BY p ORDER BY o ASC, id ASC) AS rn \
                             FROM t \
                         ) s WHERE rn <= 5 OR id = -1";

    // Proof of reduced memory vs. full sort:
    // Under a 1.5 MiB GreedyMemoryPool with spilling DISABLED:
    // - Full sort (`OR id = -1` disables Top-N) buffers ~6 MiB and MUST OOM.
    // - Top-N (`rn <= 5`) pre-prunes to 50 rows total and SUCCEEDS with 100% Stock parity!
    let stock = stock_context(4, 1_024);
    stock.register_table("t", Arc::clone(&table) as _)?;
    let expected_top_n = to_rows(
        &collect(physical(&stock, top_n_sql).await?, stock.task_ctx()).await?,
        true,
    )?;
    assert_eq!(expected_top_n.len(), 50);

    let full_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1_536 * 1024));
    let morsel_full = morsel_context_with_runtime(
        4,
        1_024,
        Arc::clone(&full_pool),
        DiskManagerMode::Disabled,
    )?;
    morsel_full.register_table("t", Arc::clone(&table) as _)?;
    let full_plan = physical(&morsel_full, full_sort_sql).await?;
    let full_err = collect(full_plan, morsel_full.task_ctx())
        .await
        .expect_err("full-sort window without Top-N should exceed 1.5 MiB pool");
    assert!(
        matches!(full_err, DataFusionError::ResourcesExhausted(_)),
        "expected ResourcesExhausted, got: {full_err}"
    );
    assert_eq!(full_pool.reserved(), 0);

    let topn_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1_536 * 1024));
    let morsel_topn = morsel_context_with_runtime(
        4,
        1_024,
        Arc::clone(&topn_pool),
        DiskManagerMode::Disabled,
    )?;
    morsel_topn.register_table("t", Arc::clone(&table) as _)?;
    let topn_plan = physical(&morsel_topn, top_n_sql).await?;
    let actual_top_n = to_rows(
        &collect(Arc::clone(&topn_plan), morsel_topn.task_ctx()).await?,
        true,
    )?;
    assert_eq!(actual_top_n, expected_top_n);
    drop(topn_plan);
    assert_eq!(topn_pool.reserved(), 0);

    // Tight-memory spilling parity for:
    // 1. Partitioned ROW_NUMBER <= 5
    // 2. Partitioned RANK <= 5 (with ties!)
    // 3. Partitioned DENSE_RANK <= 3 (with ties!)
    // 4. Unpartitioned ROW_NUMBER <= 10 & RANK <= 10 (with heavy ties forcing spill!)
    for (label, sql) in [
        ("spill_part_rn", top_n_sql),
        (
            "spill_part_rank",
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (PARTITION BY p ORDER BY (o % 50) ASC) AS rk FROM t \
             ) s WHERE rk <= 5",
        ),
        (
            "spill_part_dense_rank",
            "SELECT p, o, id, dr FROM ( \
                SELECT p, o, id, DENSE_RANK() OVER (PARTITION BY p ORDER BY (o % 50) ASC) AS dr FROM t \
             ) s WHERE dr <= 3",
        ),
        (
            "spill_unpart_rn",
            "SELECT p, o, id, rn FROM ( \
                SELECT p, o, id, ROW_NUMBER() OVER (ORDER BY o ASC, id ASC) AS rn FROM t \
             ) s WHERE rn <= 10",
        ),
        (
            "spill_unpart_rank_heavy_ties",
            "SELECT p, o, id, rk FROM ( \
                SELECT p, o, id, RANK() OVER (ORDER BY (o % 5) ASC) AS rk FROM t \
             ) s WHERE rk <= 2",
        ),
    ] {
        let expected = to_rows(
            &collect(physical(&stock, sql).await?, stock.task_ctx()).await?,
            true,
        )?;
        let spill_pool: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(256 * 1024));
        let morsel_spill = morsel_context_with_runtime(
            4,
            256,
            Arc::clone(&spill_pool),
            DiskManagerMode::OsTmpDirectory,
        )?;
        morsel_spill.register_table("t", Arc::clone(&table) as _)?;
        let plan = physical(&morsel_spill, sql).await?;
        let actual = to_rows(
            &collect(Arc::clone(&plan), morsel_spill.task_ctx()).await?,
            true,
        )?;
        assert_eq!(
            actual, expected,
            "{label}: tight-memory spill parity mismatch"
        );
        drop(plan);
        assert_eq!(spill_pool.reserved(), 0, "{label}: reservation leak");
    }

    // Unpartitioned Top-N with K = 3,000 (~360 KiB output from ~5 MiB input)
    // under a tight 3 MiB FairSpillPool.
    let large_k_sql = "SELECT p, o, id, pad, rn FROM ( \
                           SELECT p, o, id, pad, ROW_NUMBER() OVER (ORDER BY o ASC, id ASC) AS rn \
                           FROM t \
                       ) s WHERE rn <= 3000";
    let expected_large_k = to_rows(
        &collect(physical(&stock, large_k_sql).await?, stock.task_ctx()).await?,
        true,
    )?;
    assert_eq!(expected_large_k.len(), 3_000);
    let fair_3mb: Arc<dyn MemoryPool> = Arc::new(FairSpillPool::new(3 * 1024 * 1024));
    let morsel_3mb = morsel_context_with_runtime(
        4,
        1_024,
        Arc::clone(&fair_3mb),
        DiskManagerMode::OsTmpDirectory,
    )?;
    morsel_3mb.register_table("t", Arc::clone(&table) as _)?;
    let plan_3mb = physical(&morsel_3mb, large_k_sql).await?;
    let actual_3mb = to_rows(
        &collect(Arc::clone(&plan_3mb), morsel_3mb.task_ctx()).await?,
        true,
    )?;
    assert_eq!(actual_3mb, expected_large_k);
    drop(plan_3mb);
    assert_eq!(fair_3mb.reserved(), 0);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn morsel_window_top_n_local_pruning_large_partitions_k_over_probe_parity()
-> Result<()> {
    // Regression for premature LocalWindowTopN bypass when `G * K > 1,024`:
    // 11 partitions x 6,000 rows = 66,000 rows (~10 MiB payload), RANK <= 100
    // (11 * 100 = 1,100 > LOCAL_TOPK_ADAPTIVE_MIN_ROWS = 1,024).
    // Under a 4 MiB GreedyMemoryPool with spilling disabled, local Top-K MUST
    // NOT bypass at 1,024 rows — it must stay active, prune to ~1,100 rows,
    // succeed without OOM, and match Stock DataFusion exactly.
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
        Field::new("pad", DataType::Utf8, false),
    ]));

    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for chunk in 0..33usize {
        let mut ks = Vec::with_capacity(2_000);
        let mut vs = Vec::with_capacity(2_000);
        let mut pads = Vec::with_capacity(2_000);
        for i in 0..2_000usize {
            let idx = chunk * 2_000 + i;
            ks.push((idx % 11) as i32);
            vs.push(((idx as i64 * 2654435761_i64) & 0x7FFF_FFFF) as i64);
            pads.push(format!("{idx:0120}"));
        }
        parts[chunk % 4].push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ks)),
                Arc::new(Int64Array::from(vs)),
                Arc::new(StringArray::from(pads)),
            ],
        )?);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let sql = "SELECT k, v, pad, rk FROM ( \
                   SELECT k, v, pad, RANK() OVER (PARTITION BY k ORDER BY v DESC) AS rk \
                   FROM t \
               ) s WHERE rk <= 100";

    let stock = stock_context(4, 2_048);
    stock.register_table("t", Arc::clone(&table) as _)?;
    let expected = to_rows(
        &collect(physical(&stock, sql).await?, stock.task_ctx()).await?,
        true,
    )?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let morsel = morsel_context_with_runtime(
        4,
        2_048,
        Arc::clone(&pool),
        DiskManagerMode::Disabled,
    )?;
    morsel.register_table("t", Arc::clone(&table) as _)?;
    let plan = physical(&morsel, sql).await?;
    let actual = to_rows(&collect(Arc::clone(&plan), morsel.task_ctx()).await?, true)?;
    assert_eq!(actual, expected);
    drop(plan);
    assert_eq!(pool.reserved(), 0);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn morsel_window_top_n_zero_column_input_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("x", DataType::Int32, false)]));

    // 4 partitions x 16 tiny batches (2 rows each -> 128 rows total) so that
    // projection pruning produces zero-column input batches into WindowSink and
    // exercises multi-batch local compaction/drain and finalize gather_coords.
    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for (p, part) in parts.iter_mut().enumerate() {
        for b in 0..16usize {
            let base = (p * 16 + b) as i32 * 2;
            part.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(vec![base, base + 1]))],
            )?);
        }
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let stock = stock_context(4, 8);
    stock.register_table("t", Arc::clone(&table) as _)?;

    let queries: &[(&str, &str)] = &[
        (
            "SELECT rn FROM (SELECT ROW_NUMBER() OVER () rn FROM t) WHERE rn <= 5",
            "top_n=row_number(5)",
        ),
        (
            "SELECT ROW_NUMBER() OVER () AS rn FROM t QUALIFY rn <= 3",
            "top_n=row_number(3)",
        ),
        (
            "SELECT COUNT(*) FROM (SELECT ROW_NUMBER() OVER () rn FROM t) WHERE rn <= 5",
            "top_n=row_number(5)",
        ),
        // Larger K crossing many batches across all 4 workers (triggers local
        // multi-batch drain + finalize multi-batch interleave/gather_coords).
        (
            "SELECT rn FROM (SELECT ROW_NUMBER() OVER () rn FROM t) WHERE rn <= 50",
            "top_n=row_number(50)",
        ),
        // Constant PARTITION BY with zero input columns after projection pruning.
        (
            "SELECT rn FROM (SELECT ROW_NUMBER() OVER (PARTITION BY 1) rn FROM t) WHERE rn <= 7",
            "top_n=row_number(7)",
        ),
        // K = 0 short-circuit with zero input columns.
        (
            "SELECT rn FROM (SELECT ROW_NUMBER() OVER () rn FROM t) WHERE rn <= 0",
            "top_n=row_number(0)",
        ),
    ];

    for mode in [MorselMode::Required, MorselMode::Prefer] {
        let morsel = morsel_context(4, 8, mode);
        morsel.register_table("t", Arc::clone(&table) as _)?;

        for (sql, expected_tag) in queries {
            let plan = physical(&morsel, sql).await?;
            let plan_str = displayable(plan.as_ref()).indent(true).to_string();
            assert!(
                plan_str.contains("MorselExec") && plan_str.contains(expected_tag),
                "expected '{expected_tag}' in {mode:?} plan for:\n{sql}\ngot:\n{plan_str}"
            );
            assert_window_parity(&stock, &morsel, sql, false).await?;
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn morsel_window_top_n_low_pruning_fallback_parity() -> Result<()> {
    // Exercises all finalize-time cost-guard fallback paths:
    // - High-cardinality tiny partitions (2 rows/key) with rn <= 5, RANK <= 5, rn = 1
    // - Partitioned large K exceeding partition size (rn <= 1000 on ~20-row partitions)
    // - Heavy ties where >= 75% of rows tie at rank 1
    // - Unpartitioned large K (K >= 12.5% of total_rows) using lexsort_to_indices(..., Some(K))
    let schema = Arc::new(Schema::new(vec![
        Field::new("p_many", DataType::Int32, false),
        Field::new("p_med", DataType::Int32, false),
        Field::new("o", DataType::Int32, true),
        Field::new("id", DataType::Int64, false),
    ]));

    let mut parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for (p, part) in parts.iter_mut().enumerate() {
        let mut p_manys = Vec::with_capacity(2_500);
        let mut p_meds = Vec::with_capacity(2_500);
        let mut os = Vec::with_capacity(2_500);
        let mut ids = Vec::with_capacity(2_500);
        for i in 0..2_500usize {
            let idx = p * 2_500 + i;
            p_manys.push((idx / 2) as i32); // 5,000 keys x 2 rows
            p_meds.push((idx % 500) as i32); // 500 keys x 20 rows
            os.push((idx % 23 != 0).then_some(((idx * 37) % 101) as i32));
            ids.push(idx as i64);
        }
        part.push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(p_manys)),
                Arc::new(Int32Array::from(p_meds)),
                Arc::new(Int32Array::from(os)),
                Arc::new(Int64Array::from(ids)),
            ],
        )?);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let stock = stock_context(4, 512);
    let morsel = morsel_context(4, 512, MorselMode::Required);
    stock.register_table("t", Arc::clone(&table) as _)?;
    morsel.register_table("t", Arc::clone(&table) as _)?;

    for sql in [
        "SELECT p_many, o, id, rn FROM ( \
            SELECT p_many, o, id, ROW_NUMBER() OVER (PARTITION BY p_many ORDER BY o ASC NULLS FIRST, id ASC) AS rn FROM t \
         ) s WHERE rn <= 5",
        "SELECT p_many, o, id, rk FROM ( \
            SELECT p_many, o, id, RANK() OVER (PARTITION BY p_many ORDER BY o ASC NULLS FIRST) AS rk FROM t \
         ) s WHERE rk <= 5",
        "SELECT p_many, o, id, rn FROM ( \
            SELECT p_many, o, id, ROW_NUMBER() OVER (PARTITION BY p_many ORDER BY o DESC NULLS LAST, id ASC) AS rn FROM t \
         ) s WHERE rn = 1",
        "SELECT p_med, o, id, rn FROM ( \
            SELECT p_med, o, id, ROW_NUMBER() OVER (PARTITION BY p_med ORDER BY o ASC, id ASC) AS rn FROM t \
         ) s WHERE rn <= 1000",
        "SELECT p_med, id, rk FROM ( \
            SELECT p_med, id, RANK() OVER (PARTITION BY p_med ORDER BY (id % 1) ASC) AS rk FROM t \
         ) s WHERE rk <= 5",
        "SELECT o, id, rn FROM ( \
            SELECT o, id, ROW_NUMBER() OVER (ORDER BY o DESC NULLS LAST, id ASC) AS rn FROM t \
         ) s WHERE rn <= 5000",
        "SELECT o, id, rn FROM ( \
            SELECT o, id, ROW_NUMBER() OVER (ORDER BY o ASC NULLS FIRST, id ASC) AS rn FROM t \
         ) s WHERE rn <= 9000",
        "SELECT o, id, rk FROM ( \
            SELECT o, id, RANK() OVER (ORDER BY o ASC NULLS FIRST) AS rk FROM t \
         ) s WHERE rk <= 5000",
        "SELECT id, rk FROM ( \
            SELECT id, RANK() OVER (ORDER BY (id * 0) ASC) AS rk FROM t \
         ) s WHERE rk <= 1",
        "SELECT id, dr FROM ( \
            SELECT id, DENSE_RANK() OVER (ORDER BY (id % 2) ASC) AS dr FROM t \
         ) s WHERE dr <= 2",
    ] {
        assert_window_parity(&stock, &morsel, sql, false).await?;
    }

    Ok(())
}
