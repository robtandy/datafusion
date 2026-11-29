// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(feature = "sql", feature = "parquet"))]

use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{Int32Array, Int64Array, RecordBatch, StringArray};
use arrow::datatypes::{DataType, Field, Schema, SchemaRef};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::config::MorselMode;
use datafusion::common::instant::Instant;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::morsel::{MorselMetrics, MorselQueryPlanner};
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

fn morsel_context(
    workers: usize,
    batch_size: usize,
    mode: MorselMode,
    pushdown: bool,
) -> SessionContext {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = mode;
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    config.options_mut().execution.parquet.reorder_filters = pushdown;
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(workers).unwrap(),
        )))
        .build();
    SessionContext::new_with_state(state)
}

fn morsel_context_with_pool_and_metrics(
    workers: usize,
    batch_size: usize,
    pool: Arc<dyn MemoryPool>,
    disk_manager_disabled: bool,
    metrics: Option<Arc<MorselMetrics>>,
    pushdown: bool,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(batch_size);
    config.options_mut().execution.morsel_mode = MorselMode::Required;
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    config.options_mut().execution.parquet.reorder_filters = pushdown;
    if let Some(m) = metrics {
        config = config.with_extension(m);
    }
    let mut rt_builder = RuntimeEnvBuilder::new().with_memory_pool(pool);
    if disk_manager_disabled {
        rt_builder = rt_builder.with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        );
    }
    let runtime = rt_builder.build_arc()?;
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

fn sorted_rows(batches: &[RecordBatch]) -> Result<Vec<OwnedRow>> {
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
        rows.extend(converted.iter().map(|row| row.owned()));
    }
    rows.sort();
    Ok(rows)
}

fn ordered_rows(batches: &[RecordBatch]) -> Result<Vec<OwnedRow>> {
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
        rows.extend(converted.iter().map(|row| row.owned()));
    }
    Ok(rows)
}

async fn assert_parity_unordered(
    stock: &SessionContext,
    morsel: &SessionContext,
    sql: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let stock_plan = physical(stock, sql).await?;
    let morsel_plan = physical(morsel, sql).await?;
    assert_eq!(
        morsel_plan.name(),
        "MorselExec",
        "expected MorselExec for `{sql}`, got:\n{}",
        displayable(morsel_plan.as_ref()).indent(true)
    );
    assert_eq!(
        morsel_plan.schema(),
        stock_plan.schema(),
        "schema mismatch for `{sql}`"
    );
    let stock_batches = collect(stock_plan, stock.task_ctx()).await?;
    let morsel_batches = collect(morsel_plan.clone(), morsel.task_ctx()).await?;
    for b in &morsel_batches {
        assert_eq!(
            b.schema(),
            morsel_plan.schema(),
            "batch schema mismatch for `{sql}`"
        );
    }
    assert_eq!(
        sorted_rows(&morsel_batches)?,
        sorted_rows(&stock_batches)?,
        "row mismatch for `{sql}`"
    );
    Ok(morsel_plan)
}

async fn assert_parity_ordered(
    stock: &SessionContext,
    morsel: &SessionContext,
    sql: &str,
) -> Result<Arc<dyn ExecutionPlan>> {
    let stock_plan = physical(stock, sql).await?;
    let morsel_plan = physical(morsel, sql).await?;
    assert_eq!(
        morsel_plan.name(),
        "MorselExec",
        "expected MorselExec for `{sql}`, got:\n{}",
        displayable(morsel_plan.as_ref()).indent(true)
    );
    assert_eq!(
        morsel_plan.schema(),
        stock_plan.schema(),
        "schema mismatch for `{sql}`"
    );
    let stock_batches = collect(stock_plan, stock.task_ctx()).await?;
    let morsel_batches = collect(morsel_plan.clone(), morsel.task_ctx()).await?;
    assert_eq!(
        ordered_rows(&morsel_batches)?,
        ordered_rows(&stock_batches)?,
        "ordered row mismatch for `{sql}`"
    );
    Ok(morsel_plan)
}

fn write_parquet(
    dir: &TempDir,
    name: &str,
    batches: &[RecordBatch],
    max_row_group_rows: usize,
) -> Result<String> {
    let path = dir.path().join(name);
    let file = File::create(&path)?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(max_row_group_rows))
        .build();
    let mut writer = ArrowWriter::try_new(file, batches[0].schema(), Some(props))?;
    for batch in batches {
        writer.write(batch)?;
    }
    writer.close()?;
    Ok(path.to_string_lossy().into_owned())
}

fn make_mem_table(schema: SchemaRef, batches: Vec<RecordBatch>) -> Result<Arc<MemTable>> {
    Ok(Arc::new(MemTable::try_new(schema, vec![batches])?))
}

#[tokio::test]
async fn union_all_two_way_and_n_way_and_nested_memtable() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required, true);

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("grp", DataType::Utf8, true),
        Field::new("val", DataType::Int64, true),
    ]));
    for (name, offset, count) in [
        ("t1", 0i32, 40i32),
        ("t2", 20, 40),
        ("t3", 50, 35),
        ("t4", 80, 25),
    ] {
        let ids: Vec<i32> = (offset..offset + count).collect();
        let grps: Vec<Option<String>> = ids
            .iter()
            .map(|i| {
                if i % 7 == 0 {
                    None
                } else {
                    Some(format!("g{}", i % 5))
                }
            })
            .collect();
        let vals: Vec<Option<i64>> = ids
            .iter()
            .map(|i| {
                if i % 11 == 0 {
                    None
                } else {
                    Some(*i as i64 * 10)
                }
            })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(grps)),
                Arc::new(Int64Array::from(vals)),
            ],
        )?;
        stock.register_table(
            name,
            make_mem_table(Arc::clone(&schema), vec![batch.clone()])?,
        )?;
        morsel.register_table(name, make_mem_table(Arc::clone(&schema), vec![batch])?)?;
    }

    // 2-way UNION ALL
    let plan = assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT id, grp, val FROM t1 UNION ALL SELECT id, grp, val FROM t2",
    )
    .await?;
    let explained = displayable(plan.as_ref()).indent(true).to_string();
    assert!(
        explained.contains("Union["),
        "expected Union in EXPLAIN, got:\n{explained}"
    );

    // 4-way N-way UNION ALL + Values branch + filtered branch
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT id, grp, val FROM t1 WHERE id < 25 \
         UNION ALL SELECT id, grp, val FROM t2 WHERE val IS NOT NULL \
         UNION ALL SELECT id, grp, val FROM t3 \
         UNION ALL SELECT id, grp, val FROM t4 \
         UNION ALL VALUES (999, 'lit', 9990)",
    )
    .await?;

    // Nested UNION ALL with outer filter & projection
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT id * 2 AS doubled, grp FROM ( \
            (SELECT id, grp, val FROM t1 UNION ALL SELECT id, grp, val FROM t2) \
            UNION ALL \
            SELECT id, grp, val FROM t3 \
         ) u WHERE id >= 30",
    )
    .await?;

    // Stock default mode (MorselMode::Off) still uses stock UnionExec
    let stock_plan =
        physical(&stock, "SELECT id FROM t1 UNION ALL SELECT id FROM t2").await?;
    assert_ne!(stock_plan.name(), "MorselExec");

    Ok(())
}

#[tokio::test]
async fn set_operations_union_distinct_intersect_except() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required, true);

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("s", DataType::Utf8, true),
    ]));
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(2),
                Some(3),
                None,
                None,
                Some(4),
            ])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                Some("b"),
                Some("c"),
                Some("n"),
                None,
                None,
            ])),
        ],
    )?;
    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![
                Some(2),
                Some(3),
                Some(3),
                Some(5),
                None,
                Some(4),
            ])),
            Arc::new(StringArray::from(vec![
                Some("b"),
                Some("c"),
                Some("x"),
                Some("e"),
                None,
                None,
            ])),
        ],
    )?;
    let b3 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(5), Some(6)])),
            Arc::new(StringArray::from(vec![Some("a"), Some("e"), Some("f")])),
        ],
    )?;

    for (name, b) in [("a", b1), ("b", b2), ("c", b3)] {
        stock.register_batch(name, b.clone())?;
        morsel.register_batch(name, b)?;
    }

    // UNION (dedup) 2-way & 3-way
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a UNION SELECT k, s FROM b",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a UNION SELECT k, s FROM b UNION SELECT k, s FROM c",
    )
    .await?;

    // UNION + LIMIT (LimitedDistinct early-stop over UnionSource!)
    let union_limit_sql =
        "SELECT k FROM a UNION SELECT k FROM b UNION SELECT k FROM c LIMIT 3";
    let plan = physical(&morsel, union_limit_sql).await?;
    assert_eq!(plan.name(), "MorselExec");
    let batches = collect(plan, morsel.task_ctx()).await?;
    let rows = sorted_rows(&batches)?;
    assert_eq!(rows.len(), 3);
    let mut deduped = rows.clone();
    deduped.dedup();
    assert_eq!(deduped.len(), 3, "UNION LIMIT must produce distinct rows");

    // INTERSECT & INTERSECT ALL
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a INTERSECT SELECT k, s FROM b",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a INTERSECT ALL SELECT k, s FROM b",
    )
    .await?;

    // EXCEPT & EXCEPT ALL
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a EXCEPT SELECT k, s FROM b",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k, s FROM a EXCEPT ALL SELECT k, s FROM b",
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn union_schema_nullability_widening_coercion_and_empty_branches() -> Result<()> {
    let stock = stock_context(4, 16);
    let morsel = morsel_context(4, 16, MorselMode::Required, true);

    // Non-nullable schema vs nullable schema with different column names & wider int type
    let non_null_schema = Arc::new(Schema::new(vec![
        Field::new("first_id", DataType::Int32, false),
        Field::new("first_tag", DataType::Utf8, false),
    ]));
    let nullable_schema = Arc::new(Schema::new(vec![
        Field::new("other_id", DataType::Int64, true),
        Field::new("other_tag", DataType::Utf8, true),
    ]));

    let b1 = RecordBatch::try_new(
        Arc::clone(&non_null_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3])),
            Arc::new(StringArray::from(vec!["x", "y", "z"])),
        ],
    )?;
    let b2 = RecordBatch::try_new(
        Arc::clone(&nullable_schema),
        vec![
            Arc::new(Int64Array::from(vec![Some(10), None, Some(30)])),
            Arc::new(StringArray::from(vec![Some("p"), Some("q"), None])),
        ],
    )?;
    let empty_batch = RecordBatch::new_empty(Arc::clone(&non_null_schema));

    for (name, schema, batch) in [
        ("nn", Arc::clone(&non_null_schema), b1),
        ("nu", Arc::clone(&nullable_schema), b2),
        ("em", Arc::clone(&non_null_schema), empty_batch),
    ] {
        stock.register_table(
            name,
            make_mem_table(Arc::clone(&schema), vec![batch.clone()])?,
        )?;
        morsel.register_table(name, make_mem_table(schema, vec![batch])?)?;
    }

    // Nullability widening + column name from first branch + Int32->Int64 coercion
    let plan = assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT first_id, first_tag FROM nn UNION ALL SELECT other_id, other_tag FROM nu",
    )
    .await?;
    assert_eq!(plan.schema().field(0).name(), "first_id");
    assert_eq!(plan.schema().field(0).data_type(), &DataType::Int64);
    assert!(plan.schema().field(0).is_nullable());
    assert_eq!(plan.schema().field(1).name(), "first_tag");
    assert!(plan.schema().field(1).is_nullable());

    // Reverse order: nullable first, non-nullable second
    let plan2 = assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT other_id, other_tag FROM nu UNION ALL SELECT first_id, first_tag FROM nn",
    )
    .await?;
    assert_eq!(plan2.schema().field(0).name(), "other_id");
    assert!(plan2.schema().field(0).is_nullable());

    // Empty branch + non-empty branch
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT first_id, first_tag FROM em UNION ALL SELECT first_id, first_tag FROM nn",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT first_id, first_tag FROM nn WHERE false UNION ALL SELECT first_id, first_tag FROM nn",
    )
    .await?;

    // All empty branches (plain + ungrouped aggregate + grouped aggregate)
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT first_id, first_tag FROM em UNION ALL SELECT first_id, first_tag FROM nn WHERE false",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT COUNT(*), SUM(first_id) FROM ( \
            SELECT first_id FROM em UNION ALL SELECT first_id FROM nn WHERE false \
         )",
    )
    .await?;
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT first_tag, COUNT(*) FROM ( \
            SELECT first_tag FROM em UNION ALL SELECT first_tag FROM nn WHERE false \
         ) GROUP BY first_tag",
    )
    .await?;

    Ok(())
}

#[tokio::test]
async fn union_feeding_aggregate_join_topn_sort_limit_and_parquet() -> Result<()> {
    let dir = TempDir::new()?;
    let stock = stock_context(4, 32);
    let morsel = morsel_context(4, 32, MorselMode::Required, true);

    let fact_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("cat", DataType::Utf8, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int32, false),
        Field::new("region", DataType::Utf8, false),
    ]));

    let mk_fact = |start: i32, len: i32, prefix: &str| -> Result<RecordBatch> {
        let ks: Vec<i32> = (start..start + len).collect();
        let cats: Vec<String> =
            ks.iter().map(|i| format!("{prefix}_{}", i % 6)).collect();
        let amts: Vec<i64> = ks.iter().map(|i| (*i as i64) * 3 + 1).collect();
        Ok(RecordBatch::try_new(
            Arc::clone(&fact_schema),
            vec![
                Arc::new(Int32Array::from(ks)),
                Arc::new(StringArray::from(cats)),
                Arc::new(Int64Array::from(amts)),
            ],
        )?)
    };

    let pq1_batches = vec![mk_fact(0, 200, "a")?, mk_fact(200, 200, "a")?];
    let pq2_batches = vec![mk_fact(100, 200, "b")?, mk_fact(300, 200, "b")?];
    let pq1 = write_parquet(&dir, "p1.parquet", &pq1_batches, 64)?;
    let pq2 = write_parquet(&dir, "p2.parquet", &pq2_batches, 64)?;

    let mem_batch = mk_fact(50, 100, "m")?;
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int32Array::from((0..500).step_by(5).collect::<Vec<_>>())),
            Arc::new(StringArray::from(
                (0..500)
                    .step_by(5)
                    .map(|i| format!("R{}", i % 4))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    for ctx in [&stock, &morsel] {
        ctx.register_parquet("p1", &pq1, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("p2", &pq2, ParquetReadOptions::default())
            .await?;
        ctx.register_batch("m1", mem_batch.clone())?;
        ctx.register_batch("dim", dim_batch.clone())?;
    }

    // Union over Parquet + Parquet + MemTable -> Grouped Aggregate -> TopN
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT cat, COUNT(*) AS cnt, SUM(amt) AS total FROM ( \
            SELECT k, cat, amt FROM p1 \
            UNION ALL SELECT k, cat, amt FROM p2 \
            UNION ALL SELECT k, cat, amt FROM m1 \
         ) u GROUP BY cat ORDER BY total DESC, cat ASC LIMIT 10",
    )
    .await?;

    // Union -> Ungrouped COUNT(*) and SUM
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT COUNT(*), SUM(amt) FROM ( \
            SELECT amt FROM p1 UNION ALL SELECT amt FROM p2 UNION ALL SELECT amt FROM m1 \
         )",
    )
    .await?;

    // Union of Aggregates -> Outer Aggregate -> TopN (TPC-DS q33/q56/q60/q66 pattern)
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT grp, SUM(s) AS total FROM ( \
            SELECT k % 10 AS grp, SUM(amt) AS s FROM p1 GROUP BY k % 10 \
            UNION ALL \
            SELECT k % 10 AS grp, SUM(amt) AS s FROM p2 GROUP BY k % 10 \
            UNION ALL \
            SELECT k % 10 AS grp, SUM(amt) AS s FROM m1 GROUP BY k % 10 \
         ) u GROUP BY grp ORDER BY total DESC, grp ASC LIMIT 5",
    )
    .await?;

    // Union -> HashJoin (Union as probe side, dim as build side)
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT d.region, COUNT(*) AS cnt, SUM(u.amt) AS total FROM ( \
            SELECT k, amt FROM p1 \
            UNION ALL SELECT k, amt FROM p2 \
         ) u JOIN dim d ON u.k = d.dk \
         GROUP BY d.region ORDER BY d.region",
    )
    .await?;

    // Union as HashJoin BUILD side (small union joined against larger Parquet table)
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT p1.k, u.tag FROM p1 JOIN ( \
            SELECT dk, 'small_a' AS tag FROM dim WHERE dk < 25 \
            UNION ALL \
            SELECT dk, 'small_b' AS tag FROM dim WHERE dk >= 475 \
         ) u ON p1.k = u.dk ORDER BY p1.k, u.tag",
    )
    .await?;

    // Union -> Sort (full sort without limit)
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT k, cat FROM ( \
            SELECT k, cat FROM p1 WHERE k < 15 \
            UNION ALL SELECT k, cat FROM m1 WHERE k < 65 \
         ) ORDER BY k ASC, cat ASC",
    )
    .await?;

    // Union -> TopN directly
    assert_parity_ordered(
        &stock,
        &morsel,
        "SELECT k, cat, amt FROM ( \
            SELECT k, cat, amt FROM p1 \
            UNION ALL SELECT k, cat, amt FROM p2 \
         ) ORDER BY amt DESC, k DESC, cat ASC LIMIT 12",
    )
    .await?;

    // Union -> Limit with OFFSET and LIMIT 0
    assert_parity_unordered(
        &stock,
        &morsel,
        "SELECT k FROM (SELECT k FROM p1 UNION ALL SELECT k FROM p2) LIMIT 0",
    )
    .await?;
    let limit_plan = physical(
        &morsel,
        "SELECT k FROM (SELECT k FROM p1 UNION ALL SELECT k FROM p2) LIMIT 7 OFFSET 3",
    )
    .await?;
    assert_eq!(limit_plan.name(), "MorselExec");
    let limit_batches = collect(limit_plan, morsel.task_ctx()).await?;
    let total_rows: usize = limit_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(total_rows, 7);

    Ok(())
}

#[tokio::test]
async fn union_dynamic_join_filter_pushdown_and_mixed_branches() -> Result<()> {
    let dir = TempDir::new()?;
    let stock = stock_context(4, 32);
    let morsel = morsel_context(4, 32, MorselMode::Required, true);

    let schema = Arc::new(Schema::new(vec![
        Field::new("sk", DataType::Int32, false),
        Field::new("payload", DataType::Int64, false),
    ]));
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int32, false),
        Field::new("keep", DataType::Int32, false),
    ]));

    // Write sorted Parquet files with many small row groups so dynamic min/max
    // filter pushdown prunes row groups in BOTH union branches.
    let mk_sorted = |base: i32, count: i32| -> Result<Vec<RecordBatch>> {
        let mut batches = Vec::new();
        for chunk in 0..(count / 100) {
            let lo = base + chunk * 100;
            let ks: Vec<i32> = (lo..lo + 100).collect();
            let ps: Vec<i64> = ks.iter().map(|k| *k as i64 * 7).collect();
            batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ks)),
                    Arc::new(Int64Array::from(ps)),
                ],
            )?);
        }
        Ok(batches)
    };

    let pq_a = write_parquet(&dir, "branch_a.parquet", &mk_sorted(0, 2000)?, 100)?;
    let pq_b = write_parquet(&dir, "branch_b.parquet", &mk_sorted(0, 2000)?, 100)?;
    let mem_c = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![500, 501, 502, 1500])),
            Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
        ],
    )?;
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int32Array::from((0..2000).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(
                (0..2000)
                    .map(|k| i32::from((500..=505).contains(&k)))
                    .collect::<Vec<_>>(),
            )),
        ],
    )?;

    for ctx in [&stock, &morsel] {
        ctx.register_parquet("pq_a", &pq_a, ParquetReadOptions::default())
            .await?;
        ctx.register_parquet("pq_b", &pq_b, ParquetReadOptions::default())
            .await?;
        ctx.register_batch("mem_c", mem_c.clone())?;
        ctx.register_batch("dim", dim_batch.clone())?;
    }

    // 1. Both branches Parquet with different column aliases -> both prune row groups!
    let sql_pq_pq = "SELECT u.join_k, u.payload FROM ( \
        SELECT sk AS join_k, payload FROM pq_a \
        UNION ALL \
        SELECT sk AS other_k, payload FROM pq_b \
     ) u JOIN dim d ON u.join_k = d.dk WHERE d.keep = 1";
    let plan = assert_parity_unordered(&stock, &morsel, sql_pq_pq).await?;
    let metrics = plan.metrics().expect("MorselExec metrics");
    let pushed = metrics
        .sum_by_name("join_dynamic_filters_pushed")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    let claimed = metrics
        .sum_by_name("parquet_morsels_claimed")
        .map(|v| v.as_usize())
        .unwrap_or(0);
    assert!(
        pushed >= 2,
        "expected dynamic join filter pushed into BOTH union branches (got {pushed}); plan:\n{}",
        displayable(plan.as_ref()).indent(true)
    );
    assert!(
        claimed <= 4,
        "expected dynamic join filter to prune >=36/40 row groups across both union branches (claimed={claimed})"
    );

    // 2. Mixed Parquet + MemTable + TopN branch -> Parquet prunes, MemTable & TopN lose 0 rows!
    let sql_mixed = "SELECT u.sk, u.payload FROM ( \
        SELECT sk, payload FROM pq_a \
        UNION ALL \
        SELECT sk, payload FROM mem_c \
        UNION ALL \
        (SELECT sk, payload FROM pq_b ORDER BY sk ASC LIMIT 600) \
     ) u JOIN dim d ON u.sk = d.dk WHERE d.keep = 1";
    assert_parity_unordered(&stock, &morsel, sql_mixed).await?;

    Ok(())
}

#[tokio::test]
async fn union_cse_and_metrics_compatibility() -> Result<()> {
    let stock = stock_context(4, 16);
    let collector = Arc::new(MorselMetrics::default());
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
    let morsel = morsel_context_with_pool_and_metrics(
        4,
        16,
        Arc::clone(&pool),
        false,
        Some(Arc::clone(&collector)),
        true,
    )?;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("yr", DataType::Int32, false),
        Field::new("amt", DataType::Int64, false),
    ]));
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((0..60).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(
                (0..60).map(|i| 2000 + (i % 3)).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (0..60).map(|i| i as i64 * 5).collect::<Vec<_>>(),
            )),
        ],
    )?;
    let b2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from((30..90).collect::<Vec<_>>())),
            Arc::new(Int32Array::from(
                (30..90).map(|i| 2000 + (i % 3)).collect::<Vec<_>>(),
            )),
            Arc::new(Int64Array::from(
                (30..90).map(|i| i as i64 * 7).collect::<Vec<_>>(),
            )),
        ],
    )?;
    for ctx in [&stock, &morsel] {
        ctx.register_batch("s1", b1.clone())?;
        ctx.register_batch("s2", b2.clone())?;
    }

    // 1. CSE over a CTE containing a UNION ALL (TPC-DS q02/q75 pattern)
    let sql_cte_over_union = "WITH combined AS ( \
        SELECT yr, SUM(amt) AS total FROM ( \
            SELECT yr, amt FROM s1 UNION ALL SELECT yr, amt FROM s2 \
        ) u GROUP BY yr \
     ) \
     SELECT a.yr, a.total, b.total AS next_total \
     FROM combined a JOIN combined b ON a.yr + 1 = b.yr \
     ORDER BY a.yr";
    let plan1 = assert_parity_ordered(&stock, &morsel, sql_cte_over_union).await?;
    let explained1 = displayable(plan1.as_ref()).indent(true).to_string();
    assert!(
        explained1.contains("StageSource["),
        "expected CSE StageSource for self-joined union CTE, got:\n{explained1}"
    );

    // 2. Shared CTE referenced inside BOTH branches of a UNION ALL (TPC-DS q23 pattern)
    let sql_shared_in_branches = "WITH hot AS ( \
        SELECT id, SUM(amt) AS total FROM s1 GROUP BY id HAVING SUM(amt) > 50 \
     ) \
     SELECT s1.id, s1.amt FROM s1 WHERE s1.id IN (SELECT id FROM hot) \
     UNION ALL \
     SELECT s2.id, s2.amt FROM s2 WHERE s2.id IN (SELECT id FROM hot)";
    let plan2 = assert_parity_unordered(&stock, &morsel, sql_shared_in_branches).await?;
    let explained2 = displayable(plan2.as_ref()).indent(true).to_string();
    assert!(
        explained2.contains("StageSource["),
        "expected CSE StageSource shared across union branches, got:\n{explained2}"
    );

    // Verify #138 per-pipeline metrics recorded for union branches and no memory leak
    let runs = collector.take_runs();
    assert_eq!(runs.len(), 2);
    let has_union_pipeline_metric = runs.iter().any(|run| {
        run.iter().any(|m| {
            m.labels()
                .iter()
                .any(|l| l.name() == "pipeline" && l.value().contains("union_0"))
        })
    });
    assert!(
        has_union_pipeline_metric,
        "expected #138 per-pipeline metrics labeled with union_0"
    );
    assert_eq!(
        pool.reserved(),
        0,
        "memory pool leaked after CSE union runs"
    );

    Ok(())
}

#[tokio::test]
async fn union_oom_error_and_drop_teardown_cleanup() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ]));
    let mk_batches = |offset: i32, count: i32| -> Result<Vec<RecordBatch>> {
        let mut out = Vec::new();
        for chunk in 0..(count / 1000) {
            let lo = offset + chunk * 1000;
            let ids: Vec<i32> = (lo..lo + 1000).collect();
            let tags: Vec<String> = ids
                .iter()
                .map(|i| format!("payload_value_for_key_{i:08}"))
                .collect();
            out.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(tags)),
                ],
            )?);
        }
        Ok(out)
    };
    let b1 = mk_batches(0, 10_000)?;
    let b2 = mk_batches(10_000, 10_000)?;

    // 1. OOM in Union -> Aggregate (disk manager disabled -> deterministic ResourcesExhausted)
    {
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let ctx = morsel_context_with_pool_and_metrics(
            4,
            1000,
            Arc::clone(&tight_pool),
            true,
            None,
            true,
        )?;
        ctx.register_table("a", make_mem_table(Arc::clone(&schema), b1.clone())?)?;
        ctx.register_table("b", make_mem_table(Arc::clone(&schema), b2.clone())?)?;

        let plan = physical(
            &ctx,
            "SELECT tag, COUNT(*) FROM ( \
                SELECT tag FROM a UNION ALL SELECT tag FROM b \
             ) GROUP BY tag",
        )
        .await?;
        let err = collect(plan, ctx.task_ctx())
            .await
            .expect_err("expected ResourcesExhausted OOM");
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got: {err:?}"
        );
        assert_eq!(
            tight_pool.reserved(),
            0,
            "tight memory pool leaked after Union->Aggregate OOM"
        );
    }

    // 2. OOM inside one of the Union's blocking branches
    {
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let ctx = morsel_context_with_pool_and_metrics(
            4,
            1000,
            Arc::clone(&tight_pool),
            true,
            None,
            true,
        )?;
        ctx.register_table("a", make_mem_table(Arc::clone(&schema), b1.clone())?)?;
        ctx.register_table("b", make_mem_table(Arc::clone(&schema), b2.clone())?)?;

        let plan = physical(
            &ctx,
            "SELECT tag, COUNT(*) FROM a GROUP BY tag \
             UNION ALL \
             SELECT tag, COUNT(*) FROM b GROUP BY tag",
        )
        .await?;
        let err = collect(plan, ctx.task_ctx())
            .await
            .expect_err("expected ResourcesExhausted OOM in union branch");
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got: {err:?}"
        );
        assert_eq!(
            tight_pool.reserved(),
            0,
            "tight memory pool leaked after branch OOM"
        );
    }

    // 3. Mid-run runtime error in one branch tears down sibling branch cleanly
    {
        let err_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let ctx = morsel_context_with_pool_and_metrics(
            4,
            1000,
            Arc::clone(&err_pool),
            true,
            None,
            true,
        )?;
        ctx.register_table("a", make_mem_table(Arc::clone(&schema), b1.clone())?)?;
        ctx.register_table("b", make_mem_table(Arc::clone(&schema), b2.clone())?)?;

        let plan = physical(
            &ctx,
            "SELECT id, tag FROM a \
             UNION ALL \
             SELECT CASE WHEN id = 15000 THEN 1 / (id - 15000) ELSE id END, tag FROM b",
        )
        .await?;
        let err = collect(plan, ctx.task_ctx())
            .await
            .expect_err("expected divide-by-zero error from branch 1");
        let msg = err.to_string().to_lowercase();
        assert!(
            msg.contains("divide by zero"),
            "expected divide by zero error, got: {err}"
        );
        assert_eq!(
            err_pool.reserved(),
            0,
            "memory pool leaked after mid-run branch error"
        );
    }

    // 4. Mid-run stream drop teardown releases all memory and stops all branches
    {
        let drop_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let ctx = morsel_context_with_pool_and_metrics(
            4,
            1000,
            Arc::clone(&drop_pool),
            true,
            None,
            true,
        )?;
        ctx.register_table("a", make_mem_table(Arc::clone(&schema), b1)?)?;
        ctx.register_table("b", make_mem_table(Arc::clone(&schema), b2)?)?;

        let plan = physical(
            &ctx,
            "SELECT id, tag FROM a UNION ALL SELECT id, tag FROM b",
        )
        .await?;
        let mut stream = plan.execute(0, ctx.task_ctx())?;
        let first = stream.next().await.transpose()?;
        assert!(first.is_some(), "expected at least one batch before drop");
        drop(stream);
        drop(plan);

        let deadline = Instant::now() + Duration::from_secs(5);
        while drop_pool.reserved() != 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(
            drop_pool.reserved(),
            0,
            "memory pool leaked after mid-run stream drop"
        );
    }

    Ok(())
}
