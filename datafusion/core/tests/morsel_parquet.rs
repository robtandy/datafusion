// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(feature = "parquet", feature = "sql"))]

use std::collections::HashSet;
use std::fs::File;
use std::sync::{Arc, Barrier};
use std::thread::ThreadId;
use std::time::Duration;

use arrow::array::{
    Array, BooleanArray, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StructArray,
};
use arrow::datatypes::{DataType, Field, Fields, Schema};
use datafusion::common::test_util::batches_to_sort_string;
use datafusion::datasource::physical_plan::parquet::{
    AdaptiveRowFilterConfig, AdaptiveRowFilterMode, ParquetSplitConfig,
};
use datafusion::error::Result;
use datafusion::execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::logical_expr::{
    ColumnarValue, ScalarUDF, ScalarUDFImpl, Signature, Volatility, create_udf,
};
use datafusion::morsel::MorselMetrics;
use datafusion::parquet::arrow::ArrowWriter;
use datafusion::parquet::file::properties::{EnabledStatistics, WriterProperties};
use datafusion::physical_plan::metrics::MetricValue;
use datafusion::physical_plan::{ExecutionPlan, collect, displayable, execute_stream};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use futures::StreamExt;
use parking_lot::Mutex;
use tempfile::TempDir;
use tokio::time::timeout;

fn fixture() -> Result<TempDir> {
    fixture_with_files(2)
}

fn fixture_with_files(num_files: i32) -> Result<TempDir> {
    let dir = TempDir::new()?;
    for file in 0..num_files {
        let batch = RecordBatch::try_from_iter([
            (
                "id",
                Arc::new(Int32Array::from_iter_values(file * 8..file * 8 + 8)) as _,
            ),
            (
                "gate",
                Arc::new(Int32Array::from(vec![
                    Some(12),
                    None,
                    Some(8),
                    Some(15),
                    Some(1),
                    Some(4),
                    Some(25),
                    Some(3),
                ])) as _,
            ),
            (
                "payload",
                Arc::new(StringArray::from(vec![
                    "a", "b", "c", "d", "e", "f", "g", "h",
                ])) as _,
            ),
        ])?;
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(2))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("{file}.parquet")))?,
            batch.schema(),
            Some(properties),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }
    Ok(dir)
}

async fn context(dir: &TempDir, mode: &str, pushdown: bool) -> Result<SessionContext> {
    let mut config = SessionConfig::new().with_target_partitions(4);
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    // Exercise pruning after the footer, not listing-time file statistics.
    config.options_mut().execution.collect_statistics = false;
    let ctx = SessionContext::new_with_config(config);
    ctx.register_parquet(
        "t",
        dir.path().to_str().unwrap(),
        ParquetReadOptions::default(),
    )
    .await?;
    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
        .await?;
    Ok(ctx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn parallel_parquet_scan_claims_each_row_group_once() -> Result<()> {
    let file_count = 24;
    let dir = fixture_with_files(file_count)?;
    let native = context(&dir, "required", false).await?;
    native
        .sql("SET datafusion.execution.target_partitions = 8")
        .await?;
    let plan = native
        .sql("SELECT id FROM t")
        .await?
        .create_physical_plan()
        .await?;
    let display = displayable(plan.as_ref()).indent(false).to_string();
    assert!(display.contains("workers=8, NativeParquet"), "{display}");
    let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
    let mut ids: Vec<_> = batches
        .iter()
        .flat_map(|batch| {
            batch
                .column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, (0..file_count * 8).collect::<Vec<_>>());
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 96);
    Ok(())
}

#[tokio::test]
async fn filtered_count_uses_native_parquet_and_count_sink() -> Result<()> {
    let dir = fixture()?;
    let stock = context(&dir, "off", false).await?;
    let native = context(&dir, "required", false).await?;
    let sql = "SELECT COUNT(*) AS n FROM t WHERE gate > 10";
    let plan = native.sql(sql).await?.create_physical_plan().await?;
    let display = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        display.contains("NativeParquet") && display.contains("CountSink"),
        "{display}"
    );
    let expected = stock.sql(sql).await?.collect().await?;
    assert_eq!(
        plan.schema().as_ref(),
        &Schema::new(vec![Field::new("n", DataType::Int64, false)])
    );
    let (actual, concurrent) = tokio::try_join!(
        collect(Arc::clone(&plan), native.task_ctx()),
        collect(Arc::clone(&plan), native.task_ctx()),
    )?;
    assert_eq!(actual, expected);
    assert_eq!(actual, concurrent);
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 12);
    assert_eq!(metric(plan.as_ref(), "count_finalizations"), 2);
    datafusion::assert_batches_eq!(
        ["+---+", "| n |", "+---+", "| 6 |", "+---+"],
        &actual
    );
    Ok(())
}

fn metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
    plan.metrics()
        .and_then(|m| m.sum_by_name(name))
        .map_or(0, |v| v.as_usize())
}

#[tokio::test]
async fn filtered_projection_matches_stock_with_or_without_row_pushdown() -> Result<()> {
    let dir = fixture()?;
    for pushdown in [false, true] {
        let stock = context(&dir, "off", pushdown).await?;
        let native = context(&dir, "required", pushdown).await?;
        let sql = "SELECT payload AS p, id FROM t WHERE gate > 10";
        let expected = stock.sql(sql).await?.create_physical_plan().await?;
        let actual = native.sql(sql).await?.create_physical_plan().await?;
        assert_eq!(actual.schema(), expected.schema());
        let expected = collect(expected, stock.task_ctx()).await?;
        let batches = collect(Arc::clone(&actual), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&batches),
            batches_to_sort_string(&expected)
        );
        assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 6);
        let metrics = actual.metrics().unwrap();
        let Some(MetricValue::PruningMetrics {
            pruning_metrics, ..
        }) = metrics.sum_by_name("row_groups_pruned_statistics")
        else {
            panic!("expected native row-group pruning metrics: {metrics:?}");
        };
        assert_eq!(pruning_metrics.pruned(), 2);
        assert_eq!(metric(actual.as_ref(), "parquet_morsels_claimed"), 6);
    }
    Ok(())
}

#[tokio::test]
async fn pushdown_filters_evaluates_parquet_row_filter_and_skips_unmatched_columns()
-> Result<()> {
    let dir = TempDir::new()?;
    let payload_text = "x".repeat(512);
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..64)) as _),
        ("gate", Arc::new(Int32Array::from_iter_values(0..64)) as _),
        (
            "payload",
            Arc::new(StringArray::from(vec![payload_text.as_str(); 64])) as _,
        ),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(16))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("0.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    // Modulo predicate cannot be pruned by row-group min/max statistics, so
    // every row group survives to RowFilter and matches zero rows.
    let sql = "SELECT id, payload FROM t WHERE gate % 100 = 99";
    let without = context(&dir, "required", false).await?;
    let with = context(&dir, "required", true).await?;

    let plan_without = without.sql(sql).await?.create_physical_plan().await?;
    let plan_with = with.sql(sql).await?.create_physical_plan().await?;

    let batches_without = collect(Arc::clone(&plan_without), without.task_ctx()).await?;
    let batches_with = collect(Arc::clone(&plan_with), with.task_ctx()).await?;
    assert_eq!(
        batches_without
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );
    assert_eq!(
        batches_with
            .iter()
            .map(RecordBatch::num_rows)
            .sum::<usize>(),
        0
    );

    let display_with = displayable(plan_with.as_ref()).indent(false).to_string();
    assert!(
        display_with.contains("NativeParquet[t, predicate=")
            && !display_with.contains("Filter["),
        "expected pushed predicate in NativeParquet display: {display_with}"
    );
    assert_eq!(metric(plan_without.as_ref(), "pushdown_rows_pruned"), 0);
    assert_eq!(metric(plan_with.as_ref(), "pushdown_rows_pruned"), 64);
    assert!(
        metric(plan_with.as_ref(), "bytes_scanned")
            < metric(plan_without.as_ref(), "bytes_scanned"),
        "expected RowFilter to skip fetching non-predicate columns for unmatched row groups: with={} without={}",
        metric(plan_with.as_ref(), "bytes_scanned"),
        metric(plan_without.as_ref(), "bytes_scanned"),
    );
    Ok(())
}

#[tokio::test]
async fn parquet_filter_coalesces_across_row_groups() -> Result<()> {
    let dir = fixture()?;
    for pushdown in [false, true] {
        let native = context(&dir, "required", pushdown).await?;
        native
            .sql("SET datafusion.execution.target_partitions = 1")
            .await?;
        native
            .sql("SET datafusion.execution.batch_size = 4")
            .await?;
        let sql = "SELECT payload AS p, id FROM t WHERE gate > 10";
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        assert_eq!(plan.name(), "MorselExec");
        let display = displayable(plan.as_ref()).indent(false).to_string();
        if pushdown {
            assert!(
                display.contains("NativeParquet[t, predicate=gate@1 > 10]")
                    && !display.contains("Filter["),
                "{display}"
            );
        } else {
            assert!(display.contains("NativeParquet[t] -> Filter["), "{display}");
        }
        let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 6);
        assert_eq!(
            batches
                .iter()
                .map(RecordBatch::num_rows)
                .collect::<Vec<_>>(),
            [4, 2],
            "pushdown={pushdown}"
        );
    }
    Ok(())
}

#[tokio::test]
async fn pruned_empty_and_zero_width_scans_preserve_row_counts() -> Result<()> {
    let dir = fixture()?;
    let native = context(&dir, "required", false).await?;
    let stock = context(&dir, "off", false).await?;
    let plan = native
        .sql("SELECT 7 AS x FROM t")
        .await?
        .create_physical_plan()
        .await?;
    let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
    assert_eq!(batches.iter().map(RecordBatch::num_rows).sum::<usize>(), 16);
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 8);

    let empty = TempDir::new()?;
    let schema = Schema::new(vec![Field::new("gate", DataType::Int32, true)]);
    for ctx in [&stock, &native] {
        ctx.register_parquet(
            "empty",
            empty.path().to_str().unwrap(),
            ParquetReadOptions::default().schema(&schema),
        )
        .await?;
    }
    for sql in [
        "SELECT COUNT(*) AS n FROM t WHERE gate > 100",
        "SELECT COUNT(*) AS n FROM empty WHERE gate > 10",
    ] {
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(batches, stock.sql(sql).await?.collect().await?);
        datafusion::assert_batches_eq!(
            ["+---+", "| n |", "+---+", "| 0 |", "+---+"],
            &batches
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 0);
        assert_eq!(metric(plan.as_ref(), "count_finalizations"), 1);
    }

    let sql = "SELECT COUNT(*) AS n FROM t WHERE gate % 100 = 99";
    let plan = native.sql(sql).await?.create_physical_plan().await?;
    let batches = collect(Arc::clone(&plan), native.task_ctx()).await?;
    assert_eq!(batches, stock.sql(sql).await?.collect().await?);
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 8);
    assert_eq!(metric(plan.as_ref(), "count_finalizations"), 1);
    Ok(())
}

#[tokio::test]
async fn parquet_projection_adapts_to_the_declared_table_schema() -> Result<()> {
    let dir = fixture()?;
    let native = context(&dir, "required", false).await?;
    let stock = context(&dir, "off", false).await?;
    let schema = Schema::new(vec![
        Field::new("gate", DataType::Int32, true),
        Field::new("missing", DataType::Utf8, true),
        Field::new("id", DataType::Int64, false),
    ]);
    for ctx in [&native, &stock] {
        ctx.register_parquet(
            "adapted",
            dir.path().to_str().unwrap(),
            ParquetReadOptions::default().schema(&schema),
        )
        .await?;
    }
    let sql = "SELECT missing, id FROM adapted WHERE gate > 10";
    let expected = stock.sql(sql).await?.create_physical_plan().await?;
    let actual = native.sql(sql).await?.create_physical_plan().await?;
    assert_eq!(actual.schema(), expected.schema());
    let expected = collect(expected, stock.task_ctx()).await?;
    let actual = collect(actual, native.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    Ok(())
}

#[tokio::test]
async fn unsupported_parquet_queries_delegate_only_in_prefer_mode() -> Result<()> {
    let dir = fixture()?;
    let stock = context(&dir, "off", false).await?;
    let prefer = context(&dir, "prefer", false).await?;
    let required = context(&dir, "required", false).await?;
    let partitioned = TempDir::new()?;
    std::fs::create_dir(partitioned.path().join("year=2026"))?;
    std::fs::copy(
        dir.path().join("0.parquet"),
        partitioned.path().join("year=2026/input.parquet"),
    )?;
    for ctx in [&stock, &prefer, &required] {
        ctx.register_parquet(
            "partitioned",
            partitioned.path().to_str().unwrap(),
            ParquetReadOptions::default()
                .table_partition_cols(vec![("year".into(), DataType::Int32)]),
        )
        .await?;
    }
    for (sql, reason) in [
        ("SELECT MEDIAN(id) FROM t", "median"),
        ("SELECT id, year FROM partitioned", "partition columns"),
        ("SELECT input_file_name() FROM t", "projection expression"),
    ] {
        let err = required
            .sql(sql)
            .await?
            .create_physical_plan()
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("morsel_mode=required")
                && err.to_lowercase().contains(&reason.to_lowercase()),
            "{sql}: {err}"
        );
        let plan = prefer.sql(sql).await?.create_physical_plan().await?;
        assert!(
            !displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec")
        );
        let actual = collect(plan, prefer.task_ctx()).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        if reason == "OFFSET" {
            // The particular omitted row is unspecified without ORDER BY.
            assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 15);
        } else if reason == "LIMIT" {
            // The particular returned rows are unspecified without ORDER BY.
            assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 3);
        } else {
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected)
            );
        }
    }
    Ok(())
}

#[tokio::test]
async fn pushdown_filters_parity_across_selectivities_nulls_and_count() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("row_id", DataType::Int64, false),
        Field::new("score", DataType::Int32, true),
        Field::new("delta", DataType::Int32, true),
        Field::new("payload", DataType::Int64, true),
    ]));

    // Write 2 files, each with 4 distinct row groups exercising:
    // - RG 0: fully matched for `score > 100` (all non-null values in 200..216)
    // - RG 1: partially matched with NULLs in both `score` and `delta`
    // - RG 2: all-pruned by stats for `score > 100` (values in 0..16)
    // - RG 3: straddles stats bounds, selectively filtered by modulo / NULL checks
    for file in 0..2i64 {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(16))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("{file}.parquet")))?,
            Arc::clone(&schema),
            Some(properties),
        )?;
        let base = file * 64;
        type ScoreDeltaGroup = (Vec<Option<i32>>, Vec<Option<i32>>);
        let groups: Vec<ScoreDeltaGroup> = vec![
            (
                (0..16).map(|i| Some(200 + i)).collect(),
                (0..16).map(|i| Some(10 + i)).collect(),
            ),
            (
                (0..16)
                    .map(|i| if i % 4 == 0 { None } else { Some(i * 15) })
                    .collect(),
                (0..16)
                    .map(|i| if i % 3 == 0 { None } else { Some(i * 7) })
                    .collect(),
            ),
            (
                (0..16).map(Some).collect(),
                (0..16).map(|i| Some(i * 5)).collect(),
            ),
            (
                (0..16).map(|i| Some(50 + i * 10)).collect(),
                (0..16)
                    .map(|i| if i == 5 { None } else { Some(i * 13) })
                    .collect(),
            ),
        ];
        for (rg_idx, (scores, deltas)) in groups.into_iter().enumerate() {
            let start = base + (rg_idx as i64) * 16;
            let row_ids: Vec<i64> = (start..start + 16).collect();
            let payloads: Vec<Option<i64>> = row_ids
                .iter()
                .map(|&id| if id % 5 == 0 { None } else { Some(id * 11) })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(row_ids)),
                    Arc::new(Int32Array::from(scores)),
                    Arc::new(Int32Array::from(deltas)),
                    Arc::new(Int64Array::from(payloads)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    let queries = [
        // Low selectivity multi-column arithmetic predicate
        "SELECT row_id, payload + delta AS projected FROM t WHERE (score + 3 * delta) % 1000 < 50",
        // High selectivity multi-column arithmetic predicate
        "SELECT row_id, payload + delta AS projected FROM t WHERE (score + 3 * delta) % 1000 < 650",
        // Mix of fully-matched, partially-matched (with NULLs), and stats-pruned RGs
        "SELECT row_id, payload FROM t WHERE score > 100",
        // Multi-conjunct predicate
        "SELECT row_id, payload FROM t WHERE score > 50 AND delta < 100",
        // Nullable predicates
        "SELECT row_id FROM t WHERE score IS NULL",
        "SELECT row_id, score FROM t WHERE score IS NOT NULL AND delta IS NULL",
        "SELECT row_id FROM t WHERE COALESCE(score, 0) > 100",
        // Filtered COUNT(*) across low, high, and all-filtered predicates
        "SELECT COUNT(*) AS n FROM t WHERE (score + 3 * delta) % 1000 < 50",
        "SELECT COUNT(*) AS n FROM t WHERE (score + 3 * delta) % 1000 < 650",
        "SELECT COUNT(*) AS n FROM t WHERE score > 100",
        "SELECT COUNT(*) AS n FROM t WHERE score % 1000 = 999",
    ];

    for pushdown in [false, true] {
        for reorder in [false, true] {
            let stock = context(&dir, "off", pushdown).await?;
            let native = context(&dir, "required", pushdown).await?;
            for ctx in [&stock, &native] {
                ctx.sql(&format!(
                    "SET datafusion.execution.parquet.reorder_filters = {reorder}"
                ))
                .await?;
            }
            for sql in queries {
                let expected_plan = stock.sql(sql).await?.create_physical_plan().await?;
                let actual_plan = native.sql(sql).await?.create_physical_plan().await?;
                assert_eq!(actual_plan.schema(), expected_plan.schema(), "{sql}");
                let expected = collect(expected_plan, stock.task_ctx()).await?;
                let actual = collect(Arc::clone(&actual_plan), native.task_ctx()).await?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "parity mismatch (pushdown={pushdown}, reorder={reorder}): {sql}"
                );
                if pushdown && sql == "SELECT row_id, payload FROM t WHERE score > 100" {
                    assert!(
                        metric(actual_plan.as_ref(), "row_filter_skipped_fully_matched")
                            >= 2,
                        "expected fully-matched RGs to skip RowFilter"
                    );
                    assert!(
                        metric(actual_plan.as_ref(), "pushdown_rows_pruned") > 0,
                        "expected non-fully-matched RGs to run RowFilter"
                    );
                }
                if pushdown
                    && sql
                        == "SELECT COUNT(*) AS n FROM t WHERE (score + 3 * delta) % 1000 < 50"
                {
                    let display =
                        displayable(actual_plan.as_ref()).indent(false).to_string();
                    assert!(
                        display.contains("NativeParquet[t, predicate=")
                            && display.contains("CountSink")
                            && !display.contains("Filter["),
                        "{display}"
                    );
                    assert!(
                        metric(actual_plan.as_ref(), "pushdown_rows_pruned") > 0
                            || metric(
                                actual_plan.as_ref(),
                                "adaptive_fast_path_bulk_rgs"
                            ) > 0,
                        "expected RowFilter pruning or adaptive fast-path BulkDecode on COUNT(*)"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn pushdown_filters_keeps_residual_predicates_and_adapts_schema() -> Result<()> {
    let dir = TempDir::new()?;
    let person_fields = Fields::from(vec![Field::new("name", DataType::Utf8, true)]);
    let names = Arc::new(StringArray::from(vec![
        Some("a"),
        Some("b"),
        None,
        Some("d"),
        Some("e"),
        Some("f"),
        Some("g"),
        Some("h"),
    ]));
    let person = StructArray::try_new(
        person_fields.clone(),
        vec![names],
        Some(vec![true, false, true, true, true, false, true, true].into()),
    )?;
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..8)) as _),
        (
            "gate",
            Arc::new(Int32Array::from(vec![
                Some(12),
                Some(15),
                None,
                Some(20),
                Some(3),
                Some(18),
                Some(25),
                Some(2),
            ])) as _,
        ),
        ("person", Arc::new(person) as _),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("0.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    for pushdown in [false, true] {
        let stock = context(&dir, "off", pushdown).await?;
        let native = context(&dir, "required", pushdown).await?;

        // Partially pushable: `gate > 10` pushes to RowFilter, whole-struct
        // `person IS NOT NULL` stays as a residual native Filter operator.
        for sql in [
            "SELECT id, person FROM t WHERE gate > 10 AND person IS NOT NULL",
            "SELECT COUNT(*) AS n FROM t WHERE gate > 10 AND person IS NOT NULL",
            "SELECT id FROM t WHERE person IS NOT NULL",
            "SELECT id FROM t WHERE gate > 10 AND random() >= 0.0",
        ] {
            let expected_plan = stock.sql(sql).await?.create_physical_plan().await?;
            let actual_plan = native.sql(sql).await?.create_physical_plan().await?;
            assert_eq!(actual_plan.schema(), expected_plan.schema(), "{sql}");
            let expected = collect(expected_plan, stock.task_ctx()).await?;
            let actual = collect(Arc::clone(&actual_plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "pushdown={pushdown}: {sql}"
            );
            let display = displayable(actual_plan.as_ref()).indent(false).to_string();
            assert!(
                display.contains("Filter["),
                "expected residual Filter operator for {sql}: {display}"
            );
            if pushdown && sql.contains("gate > 10") {
                assert!(
                    metric(actual_plan.as_ref(), "pushdown_rows_pruned") > 0,
                    "expected pushable conjunct to execute in RowFilter for {sql}"
                );
            }
        }
    }

    // Schema adaptation (missing column + Int32->Int64 widening) under pushdown_filters=true.
    let adapted_schema = Schema::new(vec![
        Field::new("gate", DataType::Int32, true),
        Field::new("missing", DataType::Utf8, true),
        Field::new("id", DataType::Int64, false),
    ]);
    let stock = context(&dir, "off", true).await?;
    let native = context(&dir, "required", true).await?;
    for ctx in [&stock, &native] {
        ctx.register_parquet(
            "adapted",
            dir.path().to_str().unwrap(),
            ParquetReadOptions::default().schema(&adapted_schema),
        )
        .await?;
    }
    for sql in [
        "SELECT missing, id FROM adapted WHERE gate > 10",
        "SELECT id FROM adapted WHERE missing IS NULL",
        "SELECT id FROM adapted WHERE missing = 'never'",
        "SELECT id FROM adapted WHERE id > 3",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;
        let actual = native.sql(sql).await?.collect().await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "{sql}"
        );
    }
    Ok(())
}

#[derive(Debug)]
struct BarrierGateUdf {
    signature: Signature,
    barrier: Arc<Barrier>,
    threads: Arc<Mutex<HashSet<ThreadId>>>,
}

impl PartialEq for BarrierGateUdf {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.barrier, &other.barrier)
    }
}

impl Eq for BarrierGateUdf {}

impl std::hash::Hash for BarrierGateUdf {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        Arc::as_ptr(&self.barrier).hash(state);
    }
}

impl ScalarUDFImpl for BarrierGateUdf {
    fn name(&self) -> &str {
        "barrier_gate"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Boolean)
    }

    fn invoke_with_args(
        &self,
        args: datafusion::logical_expr::ScalarFunctionArgs,
    ) -> Result<ColumnarValue> {
        self.threads.lock().insert(std::thread::current().id());
        // Synchronize all 4 row groups concurrently. A single-file scan has
        // only 1 producer lane, so this barrier can only complete if RowFilter
        // executes concurrently on the 4 pipeline workers.
        self.barrier.wait();
        let arr = args.args[0].clone().into_array(args.number_rows)?;
        let ints = arr.as_any().downcast_ref::<Int32Array>().unwrap();
        let mask: BooleanArray = ints.iter().map(|v| v.map(|x| x > 10)).collect();
        Ok(ColumnarValue::Array(Arc::new(mask)))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pushdown_filters_runs_row_filter_concurrently_on_workers_not_producer()
-> Result<()> {
    let dir = TempDir::new()?;
    // One file with 4 row groups: producer spawns min(workers, files) = 1 lane.
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..16)) as _),
        (
            "gate",
            Arc::new(Int32Array::from_iter_values([
                1, 15, 2, 20, 3, 25, 4, 30, 5, 35, 6, 40, 7, 45, 8, 50,
            ])) as _,
        ),
        (
            "payload",
            Arc::new(StringArray::from(vec!["payload"; 16])) as _,
        ),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("single.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let threads = Arc::new(Mutex::new(HashSet::new()));
    let udf = ScalarUDF::from(BarrierGateUdf {
        signature: Signature::exact(vec![DataType::Int32], Volatility::Immutable),
        barrier: Arc::new(Barrier::new(4)),
        threads: Arc::clone(&threads),
    });

    let native = context(&dir, "required", true).await?;
    native.register_udf(udf);
    let sql = "SELECT id, payload FROM t WHERE barrier_gate(gate)";
    let plan = native.sql(sql).await?.create_physical_plan().await?;
    let display = displayable(plan.as_ref()).indent(false).to_string();
    assert!(
        display.contains("workers=4, NativeParquet[t, predicate=")
            && !display.contains("Filter["),
        "expected UDF predicate pushed into NativeParquet RowFilter: {display}"
    );

    let batches = timeout(
        Duration::from_secs(10),
        collect(Arc::clone(&plan), native.task_ctx()),
    )
    .await
    .expect("RowFilter deadlocked: must run concurrently across workers, not on 1 producer lane")?;

    let mut ids: Vec<i32> = batches
        .iter()
        .flat_map(|b| {
            b.column(0)
                .as_any()
                .downcast_ref::<Int32Array>()
                .unwrap()
                .values()
                .iter()
                .copied()
        })
        .collect();
    ids.sort_unstable();
    assert_eq!(ids, vec![1, 3, 5, 7, 9, 11, 13, 15]);
    assert_eq!(metric(plan.as_ref(), "pushdown_rows_pruned"), 8);
    assert_eq!(metric(plan.as_ref(), "pushdown_rows_matched"), 8);
    assert_eq!(
        threads.lock().len(),
        4,
        "expected RowFilter to execute concurrently across 4 distinct worker threads"
    );
    Ok(())
}

#[tokio::test]
async fn pushdown_filters_skips_unmatched_pages_with_page_index() -> Result<()> {
    let dir = TempDir::new()?;
    let rows = 1024;
    // Put 0 and 1000 in every 32-row page so page min/max stats cannot prune
    // any page for `gate = 777`, leaving only RowFilter to narrow the selection
    // to page 0 and skip fetching pages 1..31 of `payload` via offset indexes.
    let gates: Vec<i32> = (0..rows)
        .map(|i| match i % 32 {
            0 => 0,
            1 => 1000,
            2 if i == 2 => 777,
            _ => 10,
        })
        .collect();
    let payloads: Vec<String> = (0..rows)
        .map(|i| format!("{i:08}-{}", "p".repeat(248)))
        .collect();
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..rows)) as _),
        ("gate", Arc::new(Int32Array::from(gates)) as _),
        ("payload", Arc::new(StringArray::from(payloads)) as _),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows as usize))
        .set_write_batch_size(16)
        .set_data_page_row_count_limit(32)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("pages.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let sql = "SELECT id, payload FROM t WHERE gate = 777";
    let stock_push = context(&dir, "off", true).await?;
    let native_no_push = context(&dir, "required", false).await?;
    let native_push = context(&dir, "required", true).await?;
    for ctx in [&stock_push, &native_no_push, &native_push] {
        ctx.sql("SET datafusion.execution.parquet.enable_page_index = true")
            .await?;
    }

    let stock_plan = stock_push.sql(sql).await?.create_physical_plan().await?;
    let no_push_plan = native_no_push
        .sql(sql)
        .await?
        .create_physical_plan()
        .await?;
    let push_plan = native_push.sql(sql).await?.create_physical_plan().await?;

    let expected = collect(Arc::clone(&stock_plan), stock_push.task_ctx()).await?;
    let without = collect(Arc::clone(&no_push_plan), native_no_push.task_ctx()).await?;
    let with = collect(Arc::clone(&push_plan), native_push.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&with),
        batches_to_sort_string(&expected)
    );
    assert_eq!(
        batches_to_sort_string(&without),
        batches_to_sort_string(&expected)
    );
    assert_eq!(with.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(metric(push_plan.as_ref(), "pushdown_rows_pruned"), 1023);
    assert_eq!(metric(push_plan.as_ref(), "pushdown_rows_matched"), 1);

    let bytes_no_push = metric(no_push_plan.as_ref(), "bytes_scanned");
    let bytes_push = metric(push_plan.as_ref(), "bytes_scanned");
    let bytes_stock_push = metric(stock_plan.as_ref(), "bytes_scanned");
    assert!(
        bytes_push < bytes_no_push / 2,
        "expected RowFilter + offset index to skip unmatched payload pages: push={bytes_push} no_push={bytes_no_push}"
    );
    assert_eq!(
        bytes_push, bytes_stock_push,
        "expected native pushdown bytes_scanned to match stock pushdown"
    );
    Ok(())
}

#[tokio::test]
async fn pushdown_filters_handles_worker_errors_and_early_cancellation() -> Result<()> {
    let dir = TempDir::new()?;
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..16)) as _),
        (
            "gate",
            Arc::new(Int32Array::from_iter_values([
                5, 5, 5, 5, 5, 0, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
            ])) as _,
        ),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("0.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let native = context(&dir, "required", true).await?;
    // Division by zero inside pushed-down RowFilter must propagate cleanly without finalizing COUNT(*).
    let err_plan = native
        .sql("SELECT COUNT(*) AS n FROM t WHERE 100 / gate > 1")
        .await?
        .create_physical_plan()
        .await?;
    let err = collect(Arc::clone(&err_plan), native.task_ctx())
        .await
        .unwrap_err()
        .to_string();
    assert!(
        err.to_lowercase().contains("divide by zero"),
        "expected divide-by-zero error from RowFilter, got: {err}"
    );
    assert_eq!(metric(err_plan.as_ref(), "count_finalizations"), 0);

    // Early stream cancellation on a multi-row-group pushdown scan.
    let multi = fixture_with_files(8)?;
    let native = context(&multi, "required", true).await?;
    let plan = native
        .sql("SELECT id, payload FROM t WHERE gate > 10")
        .await?
        .create_physical_plan()
        .await?;
    let mut stream = execute_stream(Arc::clone(&plan), native.task_ctx())?;
    let first = stream.next().await.expect("at least one batch")?;
    assert!(first.num_rows() > 0);
    drop(stream);
    Ok(())
}

#[tokio::test]
async fn parquet_count_star_null_predicates_and_edge_row_groups() -> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("gate", DataType::Int32, true),
        Field::new("delta", DataType::Int32, true),
    ]));

    // Write 2 files with 4 distinct row groups each:
    // RG 0: all NULL `gate`
    // RG 1: mixed NULL, matching (>10), and non-matching
    // RG 2: all non-matching (values in 0..4, stats-prunable for gate > 10)
    // RG 3: all matching (values in 20..24)
    for file in 0..2 {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(4))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("{file}.parquet")))?,
            Arc::clone(&schema),
            Some(properties),
        )?;
        let groups: [Vec<Option<i32>>; 4] = [
            vec![None, None, None, None],
            vec![Some(15), None, Some(5), Some(25)],
            vec![Some(0), Some(1), Some(2), Some(3)],
            vec![Some(20), Some(21), Some(22), Some(23)],
        ];
        for (rg, gates) in groups.into_iter().enumerate() {
            let base = file * 16 + (rg as i32) * 4;
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from_iter_values(base..base + 4)),
                    Arc::new(Int32Array::from(gates)),
                    Arc::new(Int32Array::from(vec![Some(1), None, Some(2), Some(3)])),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    let empty = TempDir::new()?;
    let queries = [
        "SELECT COUNT(*) AS n FROM t WHERE gate > 10",
        "SELECT COUNT(*) AS n FROM t WHERE NOT (gate > 10)",
        "SELECT COUNT(*) AS n FROM t WHERE gate IS NULL",
        "SELECT COUNT(*) AS n FROM t WHERE gate IS NOT NULL",
        "SELECT COUNT(*) AS n FROM t WHERE gate = gate",
        "SELECT COUNT(*) AS n FROM t WHERE NULLIF(gate, gate) > 0",
        "SELECT COUNT(*) AS n FROM t WHERE COALESCE(gate, 0) > 10",
        "SELECT COUNT(*) AS n FROM t WHERE gate > 10 AND delta IS NULL",
        "SELECT COUNT(*) AS n FROM t WHERE gate % 100 = 99",
        "SELECT COUNT(*) + 5 AS n FROM t WHERE gate > 10",
        "SELECT COUNT(*) AS n FROM empty WHERE gate > 10",
    ];

    for pushdown in [false, true] {
        for partitions in [1, 4] {
            let stock = context(&dir, "off", pushdown).await?;
            let native = context(&dir, "required", pushdown).await?;
            for ctx in [&stock, &native] {
                ctx.sql(&format!(
                    "SET datafusion.execution.target_partitions = {partitions}"
                ))
                .await?;
                ctx.register_parquet(
                    "empty",
                    empty.path().to_str().unwrap(),
                    ParquetReadOptions::default().schema(schema.as_ref()),
                )
                .await?;
            }
            for sql in queries {
                let expected = stock.sql(sql).await?.collect().await?;
                let plan = native.sql(sql).await?.create_physical_plan().await?;
                let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
                assert_eq!(
                    actual, expected,
                    "parity mismatch (pushdown={pushdown}, partitions={partitions}): {sql}"
                );
                assert_eq!(metric(plan.as_ref(), "count_finalizations"), 1);
            }
        }
    }
    Ok(())
}

#[tokio::test]
async fn parquet_count_star_pushed_residual_errors_and_cancellation() -> Result<()> {
    let dir = TempDir::new()?;
    let person_fields = Fields::from(vec![Field::new("name", DataType::Utf8, true)]);
    let names = Arc::new(StringArray::from(vec![
        Some("a"),
        Some("b"),
        None,
        Some("d"),
        Some("e"),
        Some("f"),
        Some("g"),
        Some("h"),
    ]));
    let person = StructArray::try_new(
        person_fields,
        vec![names],
        Some(vec![true, false, true, true, true, false, true, true].into()),
    )?;
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from_iter_values(0..8)) as _),
        (
            "gate",
            Arc::new(Int32Array::from(vec![
                Some(12),
                Some(15),
                None,
                Some(0),
                Some(20),
                Some(18),
                Some(25),
                Some(2),
            ])) as _,
        ),
        ("person", Arc::new(person) as _),
    ])?;
    let properties = WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("0.parquet"))?,
        batch.schema(),
        Some(properties),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let fail_on_twenty = create_udf(
        "fail_on_twenty",
        vec![DataType::Int32],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(|args| {
            let arr = args[0].clone().into_array(1)?;
            let ints = arr.as_any().downcast_ref::<Int32Array>().unwrap();
            if ints.iter().any(|v| v == Some(20)) {
                return datafusion::common::exec_err!("volatile residual failure");
            }
            let mask: BooleanArray = ints.iter().map(|v| v.map(|x| x > 10)).collect();
            Ok(ColumnarValue::Array(Arc::new(mask)))
        }),
    );

    for pushdown in [false, true] {
        let stock = context(&dir, "off", pushdown).await?;
        let native = context(&dir, "required", pushdown).await?;
        native.register_udf(fail_on_twenty.clone());

        for sql in [
            "SELECT COUNT(*) AS n FROM t WHERE gate > 10",
            "SELECT COUNT(*) AS n FROM t WHERE gate > 10 AND person IS NOT NULL",
            "SELECT COUNT(*) AS n FROM t WHERE gate > 10 AND random() >= 0.0",
        ] {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(actual, expected, "pushdown={pushdown}: {sql}");
            assert_eq!(metric(plan.as_ref(), "count_finalizations"), 1);
        }

        // Division by zero inside direct-mask COUNT(*) (pushdown=false) or RowFilter (pushdown=true).
        let div_plan = native
            .sql("SELECT COUNT(*) AS n FROM t WHERE 100 / gate > 1")
            .await?
            .create_physical_plan()
            .await?;
        let err = collect(Arc::clone(&div_plan), native.task_ctx())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.to_lowercase().contains("divide by zero"),
            "pushdown={pushdown}: {err}"
        );
        assert_eq!(metric(div_plan.as_ref(), "count_finalizations"), 0);

        // Volatile residual UDF failure on direct-mask COUNT(*) (stays residual under pushdown=true).
        let res_plan = native
            .sql("SELECT COUNT(*) AS n FROM t WHERE gate > 10 AND fail_on_twenty(gate)")
            .await?
            .create_physical_plan()
            .await?;
        let display = displayable(res_plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("Filter["),
            "pushdown={pushdown}: {display}"
        );
        let err = collect(Arc::clone(&res_plan), native.task_ctx())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("volatile residual failure"),
            "pushdown={pushdown}: {err}"
        );
        assert_eq!(metric(res_plan.as_ref(), "count_finalizations"), 0);
    }

    // Early stream drop on multi-file Parquet COUNT(*) tears down cleanly.
    let multi = fixture_with_files(8)?;
    for pushdown in [false, true] {
        let native = context(&multi, "required", pushdown).await?;
        let plan = native
            .sql("SELECT COUNT(*) AS n FROM t WHERE gate > 10")
            .await?
            .create_physical_plan()
            .await?;
        let stream = execute_stream(Arc::clone(&plan), native.task_ctx())?;
        drop(stream);
    }
    Ok(())
}

#[tokio::test]
async fn parquet_filter_projection_prunes_filter_only_columns() -> Result<()> {
    let dir = fixture()?;
    for pushdown in [false, true] {
        for partitions in [1, 4] {
            let stock = context(&dir, "off", pushdown).await?;
            let native = context(&dir, "required", pushdown).await?;
            for ctx in [&stock, &native] {
                ctx.sql(&format!(
                    "SET datafusion.execution.target_partitions = {partitions}"
                ))
                .await?;
            }
            for (sql, expected_filter_proj) in [
                ("SELECT payload AS p, id FROM t WHERE gate > 10", "[0, 2]"),
                ("SELECT 42 AS c FROM t WHERE gate > 10", "[]"),
            ] {
                let expected = stock.sql(sql).await?.collect().await?;
                let plan = native.sql(sql).await?.create_physical_plan().await?;
                let display = displayable(plan.as_ref()).indent(false).to_string();
                if !pushdown {
                    assert!(
                        display
                            .contains(&format!(", projection={expected_filter_proj}]")),
                        "expected filter column pruning for {sql}: {display}"
                    );
                } else {
                    assert!(
                        !display.contains("Filter["),
                        "expected pushed predicate for {sql}: {display}"
                    );
                }
                let actual = collect(plan, native.task_ctx()).await?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "pushdown={pushdown}, partitions={partitions}: {sql}"
                );
            }
        }
    }
    Ok(())
}

fn split_fixture(
    files: usize,
    rgs_per_file: usize,
    rows_per_rg: usize,
    write_page_index: bool,
) -> Result<TempDir> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Int32, true),
        Field::new("delta", DataType::Int32, true),
        Field::new("payload", DataType::Int64, true),
        Field::new("unused", DataType::Int64, false),
    ]));
    let stats = if write_page_index {
        EnabledStatistics::Page
    } else {
        EnabledStatistics::Chunk
    };
    let mut row_start = 0i64;
    for file in 0..files {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .set_write_batch_size(35)
            .set_data_page_row_count_limit(70)
            .set_data_page_size_limit(256)
            .set_dictionary_page_size_limit(256)
            .set_dictionary_enabled(true)
            .set_statistics_enabled(stats)
            .set_offset_index_disabled(!write_page_index)
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("part-{file:03}.parquet")))?,
            Arc::clone(&schema),
            Some(props),
        )?;
        for _ in 0..rgs_per_file {
            let ids: Vec<i64> = (row_start..row_start + rows_per_rg as i64).collect();
            let scores: Vec<Option<i32>> = ids
                .iter()
                .map(|&id| (id % 19 != 0).then_some(((id * 17) % 100) as i32))
                .collect();
            // Low cardinality so delta uses dictionary encoding with multiple pages.
            let deltas: Vec<Option<i32>> = ids
                .iter()
                .map(|&id| (id % 23 != 0).then_some((id % 7) as i32))
                .collect();
            let payloads: Vec<Option<i64>> = ids
                .iter()
                .map(|&id| (id % 11 != 0).then_some(id * 31 + 7))
                .collect();
            let unused: Vec<i64> = ids.iter().map(|&id| id * 101).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int32Array::from(scores)),
                    Arc::new(Int32Array::from(deltas)),
                    Arc::new(Int64Array::from(payloads)),
                    Arc::new(Int64Array::from(unused)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
            row_start += rows_per_rg as i64;
        }
        writer.close()?;
    }
    Ok(dir)
}

#[expect(clippy::too_many_arguments)]
async fn split_context(
    dir: &TempDir,
    mode: &str,
    workers: usize,
    pushdown: bool,
    enable_page_index: bool,
    split_config: Option<ParquetSplitConfig>,
    metrics: Option<Arc<MorselMetrics>>,
    pool: Option<Arc<dyn MemoryPool>>,
) -> Result<SessionContext> {
    let mut config = SessionConfig::new()
        .with_target_partitions(workers)
        .with_batch_size(128);
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    config.options_mut().execution.parquet.enable_page_index = enable_page_index;
    config.options_mut().execution.collect_statistics = false;
    if let Some(split_cfg) = split_config {
        config.set_extension(Arc::new(split_cfg));
    }
    if let Some(m) = metrics {
        config.set_extension(m);
    }
    let ctx = if let Some(pool) = pool {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .build_arc()?;
        SessionContext::new_with_config_rt(config, runtime)
    } else {
        SessionContext::new_with_config(config)
    };
    ctx.register_parquet(
        "t",
        dir.path().to_str().unwrap(),
        ParquetReadOptions::default(),
    )
    .await?;
    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
        .await?;
    Ok(ctx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_parity_across_boundaries_filters_nulls_and_pushdown()
-> Result<()> {
    // 2 files x 2 large RGs x 2400 rows = 9600 rows; 300 rows/slice -> 32 slices.
    let dir = split_fixture(2, 2, 2400, true)?;
    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };

    for pushdown in [false, true] {
        let stock =
            split_context(&dir, "off", 8, pushdown, true, None, None, None).await?;
        let metrics = Arc::new(MorselMetrics::default());
        let native = split_context(
            &dir,
            "required",
            8,
            pushdown,
            true,
            Some(split_cfg.clone()),
            Some(Arc::clone(&metrics)),
            None,
        )
        .await?;

        // 1. Full projection across split boundaries with NULLs and dictionary column
        for sql in [
            "SELECT id, score, delta, payload FROM t",
            "SELECT id, payload + delta AS p FROM t WHERE (score + 3 * delta) % 10 < 3",
            "SELECT COUNT(*) AS n FROM t WHERE (score + 3 * delta) % 10 < 3",
            "SELECT id, score FROM t WHERE score > 50 AND random() >= 0.0",
        ] {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "pushdown={pushdown}: {sql}"
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_morsels_claimed"),
                32,
                "pushdown={pushdown}: {sql}"
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_split_row_groups"),
                4,
                "pushdown={pushdown}: {sql}"
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_split_slices"),
                32,
                "pushdown={pushdown}: {sql}"
            );
            assert!(
                metric(plan.as_ref(), "parquet_split_reused_bytes") > 0,
                "expected page/dictionary reuse for pushdown={pushdown}: {sql}"
            );
            let runs = metrics.take_runs();
            assert_eq!(runs.len(), 1);
            assert_eq!(
                runs[0].sum_by_name("morsels_claimed").unwrap().as_usize(),
                32
            );
            assert_eq!(
                runs[0].sum_by_name("morsels_completed").unwrap().as_usize(),
                32
            );
        }

        // 2. Page-index-pruned sub-ranges (only a subset of slices survive!)
        for sql in [
            "SELECT id, score FROM t WHERE id >= 2000 AND id < 2100",
            "SELECT COUNT(*) AS n FROM t WHERE id >= 2000 AND id < 2100",
            "SELECT id, score FROM t WHERE (id >= 100 AND id < 200) OR (id >= 1800 AND id < 2200)",
            "SELECT COUNT(*) AS n FROM t WHERE id < 0",
        ] {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "pruned pushdown={pushdown}: {sql}"
            );
            let runs = metrics.take_runs();
            assert_eq!(runs.len(), 1);
            assert_eq!(
                runs[0].sum_by_name("morsels_claimed").unwrap().as_usize(),
                runs[0].sum_by_name("morsels_completed").unwrap().as_usize()
            );
        }

        // 3. Metadata-only (0 projected columns) scan skips splitting
        let sql = "SELECT 42 AS c FROM t";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 0);
        let _ = metrics.take_runs();
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_enables_all_8_workers_on_4_large_row_groups() -> Result<()> {
    // 2 files x 2 large RGs = 4 row groups total across 8 workers.
    let dir = split_fixture(2, 2, 2400, true)?;

    // Control: default ParquetSplitConfig is opt-in (enabled == false), so
    // even with thresholds below the RG size at most 4 workers claim the 4 RGs.
    assert!(!ParquetSplitConfig::default().enabled);
    let disabled_metrics = Arc::new(MorselMetrics::default());
    let disabled_ctx = split_context(
        &dir,
        "required",
        8,
        false,
        true,
        Some(ParquetSplitConfig {
            min_row_group_rows: 800,
            target_slice_rows: 300,
            ..Default::default()
        }),
        Some(Arc::clone(&disabled_metrics)),
        None,
    )
    .await?;
    let disabled_plan = disabled_ctx
        .sql("SELECT COUNT(*) AS n FROM t WHERE score > 10")
        .await?
        .create_physical_plan()
        .await?;
    let expected = collect(Arc::clone(&disabled_plan), disabled_ctx.task_ctx()).await?;
    assert_eq!(metric(disabled_plan.as_ref(), "parquet_morsels_claimed"), 4);
    let disabled_runs = disabled_metrics.take_runs();
    let disabled_active_workers = disabled_runs[0]
        .iter()
        .filter(|m| m.value().name() == "morsels_claimed" && m.value().as_usize() > 0)
        .count();
    assert!(
        disabled_active_workers <= 4,
        "expected <= 4 active workers without splitting, got {disabled_active_workers}"
    );

    // Enabled: barrier inside a scalar UDF requires all 8 workers to claim and
    // run slices concurrently on the exact same 4-row-group table!
    let split_metrics = Arc::new(MorselMetrics::default());
    let split_ctx = split_context(
        &dir,
        "required",
        8,
        false,
        true,
        Some(ParquetSplitConfig {
            enabled: true,
            min_row_group_rows: 800,
            target_slice_rows: 300, // 32 slices across 8 workers
            ..Default::default()
        }),
        Some(Arc::clone(&split_metrics)),
        None,
    )
    .await?;
    let seen_threads = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
    let barrier = Arc::new(Barrier::new(8));
    let seen_threads_udf = Arc::clone(&seen_threads);
    let barrier_udf = Arc::clone(&barrier);
    let gate_udf = create_udf(
        "sync_eight_workers",
        vec![DataType::Int32],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let first_for_thread =
                seen_threads_udf.lock().insert(std::thread::current().id());
            if first_for_thread {
                barrier_udf.wait();
            }
            let arr = args[0].clone().into_array(1)?;
            let ints = arr.as_any().downcast_ref::<Int32Array>().unwrap();
            let mask: BooleanArray = ints.iter().map(|v| v.map(|x| x > 10)).collect();
            Ok(ColumnarValue::Array(Arc::new(mask)))
        }),
    );
    split_ctx.register_udf(gate_udf);

    let split_plan = split_ctx
        .sql("SELECT COUNT(*) AS n FROM t WHERE sync_eight_workers(score)")
        .await?
        .create_physical_plan()
        .await?;
    let actual = timeout(
        Duration::from_secs(15),
        collect(Arc::clone(&split_plan), split_ctx.task_ctx()),
    )
    .await
    .expect("timed out waiting for all 8 workers to claim split slices")?;
    assert_eq!(actual, expected);
    assert_eq!(metric(split_plan.as_ref(), "parquet_morsels_claimed"), 32);
    assert_eq!(metric(split_plan.as_ref(), "parquet_split_row_groups"), 4);

    let split_runs = split_metrics.take_runs();
    assert_eq!(split_runs.len(), 1);
    let active_workers = split_runs[0]
        .iter()
        .filter(|m| m.value().name() == "morsels_claimed" && m.value().as_usize() > 0)
        .count();
    assert_eq!(active_workers, 8, "all 8 workers must claim split slices");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn intra_rg_splitting_fallbacks_and_mixed_split_unsplit_rgs() -> Result<()> {
    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };

    // 1. Missing Page/Offset Index -> clean unsplit fallback with exact parity
    let no_index_dir = split_fixture(2, 2, 2400, false)?;
    for pushdown in [false, true] {
        let stock =
            split_context(&no_index_dir, "off", 4, pushdown, true, None, None, None)
                .await?;
        let native = split_context(
            &no_index_dir,
            "required",
            4,
            pushdown,
            true,
            Some(split_cfg.clone()),
            None,
            None,
        )
        .await?;
        let sql = "SELECT id, score FROM t WHERE score > 50";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 4);
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 0);
    }

    // 2. Indexed file with enable_page_index=false -> clean unsplit fallback
    let indexed_dir = split_fixture(2, 2, 2400, true)?;
    let native_pi_off = split_context(
        &indexed_dir,
        "required",
        4,
        false,
        false,
        Some(split_cfg.clone()),
        None,
        None,
    )
    .await?;
    let plan = native_pi_off
        .sql("SELECT id, score FROM t")
        .await?
        .create_physical_plan()
        .await?;
    let batches = collect(Arc::clone(&plan), native_pi_off.task_ctx()).await?;
    assert_eq!(
        batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
        9600
    );
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 4);
    assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 0);

    // 3. Mixed file: 1 large RG (2400 rows -> 8 slices) + 1 small RG (200 rows -> 1 unsplit)
    //    AND includes a Utf8 + Struct column to verify unsupported-type fallback vs
    //    fixed-width-only projection splitting on the exact same file!
    let mixed_dir = TempDir::new()?;
    let mixed_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("score", DataType::Int32, true),
        Field::new("label", DataType::Utf8, true),
        Field::new(
            "nested",
            DataType::Struct(Fields::from(vec![Field::new("x", DataType::Int32, false)])),
            false,
        ),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2400))
        .set_write_batch_size(35)
        .set_data_page_row_count_limit(70)
        .set_data_page_size_limit(256)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(mixed_dir.path().join("mixed.parquet"))?,
        Arc::clone(&mixed_schema),
        Some(props),
    )?;
    for (start, len) in [(0i64, 2400usize), (2400i64, 200usize)] {
        let ids: Vec<i64> = (start..start + len as i64).collect();
        let scores: Vec<Option<i32>> = ids
            .iter()
            .map(|&i| (i % 7 != 0).then_some((i % 100) as i32))
            .collect();
        let labels: Vec<Option<String>> = ids
            .iter()
            .map(|&i| (i % 5 != 0).then_some(format!("v{i}")))
            .collect();
        let x_arr = Arc::new(Int32Array::from_iter_values(ids.iter().map(|&i| i as i32)));
        let nested = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("x", DataType::Int32, false)),
            x_arr as _,
        )]));
        let batch = RecordBatch::try_new(
            Arc::clone(&mixed_schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int32Array::from(scores)),
                Arc::new(StringArray::from(labels)),
                nested,
            ],
        )?;
        writer.write(&batch)?;
        writer.flush()?;
    }
    writer.close()?;

    for pushdown in [false, true] {
        let stock =
            split_context(&mixed_dir, "off", 4, pushdown, true, None, None, None).await?;
        let native = split_context(
            &mixed_dir,
            "required",
            4,
            pushdown,
            true,
            Some(split_cfg.clone()),
            None,
            None,
        )
        .await?;

        // Flat fixed-width projection -> RG 0 splits (8 slices) + RG 1 unsplit (1) = 9 morsels!
        let sql_flat = "SELECT id, score FROM t WHERE score > 20";
        let expected = stock.sql(sql_flat).await?.collect().await?;
        let plan = native.sql(sql_flat).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 9);
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
        assert_eq!(metric(plan.as_ref(), "parquet_split_slices"), 8);

        // Flat Utf8 column now splits cleanly with exact stock parity (9 morsels)
        let sql_string = "SELECT id, label FROM t WHERE score > 20";
        let expected = stock.sql(sql_string).await?.collect().await?;
        let plan = native.sql(sql_string).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 9);
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
        assert_eq!(metric(plan.as_ref(), "parquet_split_slices"), 8);

        // Unsupported nested struct column -> clean unsplit fallback (2 morsels)
        let sql_unsupported = "SELECT id, nested FROM t WHERE score > 20";
        let expected = stock.sql(sql_unsupported).await?.collect().await?;
        let plan = native
            .sql(sql_unsupported)
            .await?
            .create_physical_plan()
            .await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 2);
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 0);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_cancellation_and_mid_rg_error_cleanup() -> Result<()> {
    let dir = split_fixture(2, 2, 2400, true)?;
    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };

    // 1. Early stream drop mid-RG releases all memory pool reservations and reports partial metrics
    for pushdown in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 << 20));
        let metrics = Arc::new(MorselMetrics::default());
        let native = split_context(
            &dir,
            "required",
            8,
            pushdown,
            true,
            Some(split_cfg.clone()),
            Some(Arc::clone(&metrics)),
            Some(Arc::clone(&pool)),
        )
        .await?;
        let plan = native
            .sql("SELECT id, score, delta FROM t WHERE score > 10")
            .await?
            .create_physical_plan()
            .await?;
        let mut stream = execute_stream(Arc::clone(&plan), native.task_ctx())?;
        let first = timeout(Duration::from_secs(10), stream.next())
            .await
            .expect("timed out reading first batch")
            .expect("expected at least one batch")?;
        assert!(first.num_rows() > 0);
        drop(stream);

        // Wait briefly for aborted tasks to drop their reservations and publish partial report.
        timeout(Duration::from_secs(5), async {
            loop {
                if pool.reserved() == 0 && !metrics.take_runs().is_empty() {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("timed out waiting for cancelled split scan to release reservations");
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Mid-RG UDF error propagates cleanly and releases all reservations
    let fail_mid_rg = create_udf(
        "fail_mid_rg",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(|args| {
            let arr = args[0].clone().into_array(1)?;
            let ids = arr.as_any().downcast_ref::<Int64Array>().unwrap();
            // id=1502 has score=(1502*17)%100=34 > 10 and 1502%19 != 0.
            if ids.iter().any(|v| v == Some(1502)) {
                return datafusion::common::exec_err!("injected mid-rg filter failure");
            }
            let mask: BooleanArray = ids.iter().map(|v| v.map(|x| x >= 0)).collect();
            Ok(ColumnarValue::Array(Arc::new(mask)))
        }),
    );

    for pushdown in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 << 20));
        let native = split_context(
            &dir,
            "required",
            8,
            pushdown,
            true,
            Some(split_cfg.clone()),
            None,
            Some(Arc::clone(&pool)),
        )
        .await?;
        native.register_udf(fail_mid_rg.clone());
        let plan = native
            .sql("SELECT COUNT(*) AS n FROM t WHERE score > 10 AND fail_mid_rg(id)")
            .await?
            .create_physical_plan()
            .await?;
        let err = timeout(
            Duration::from_secs(10),
            collect(Arc::clone(&plan), native.task_ctx()),
        )
        .await
        .expect("timed out on mid-RG error")
        .unwrap_err()
        .to_string();
        assert!(err.contains("injected mid-rg filter failure"), "{err}");
        assert_eq!(metric(plan.as_ref(), "count_finalizations"), 0);
        timeout(Duration::from_secs(5), async {
            while pool.reserved() != 0 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("reservations must return to zero after mid-RG error");
    }

    Ok(())
}

fn wide_six_col_split_fixture(
    files: usize,
    rgs_per_file: usize,
    rows_per_rg: usize,
) -> Result<TempDir> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int64, true),
        Field::new("c", DataType::Int64, false),
        Field::new("d", DataType::Int32, true),
        Field::new("e", DataType::Int64, true),
    ]));
    let mut row_start = 0i64;
    for file in 0..files {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .set_write_batch_size(40)
            .set_data_page_row_count_limit(80)
            .set_data_page_size_limit(512)
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("part-{file:03}.parquet")))?,
            Arc::clone(&schema),
            Some(props),
        )?;
        for _ in 0..rgs_per_file {
            let ids: Vec<i64> = (row_start..row_start + rows_per_rg as i64).collect();
            let a: Vec<Option<i32>> = ids
                .iter()
                .map(|&i| (i % 19 != 0).then_some(((i * 37) % 1000) as i32))
                .collect();
            let b: Vec<Option<i64>> = ids
                .iter()
                .map(|&i| (i % 17 != 0).then_some(i * 13 + 5))
                .collect();
            let c: Vec<i64> = ids.iter().map(|&i| i * 29 - 11).collect();
            let d: Vec<Option<i32>> = ids
                .iter()
                .map(|&i| (i % 23 != 0).then_some((i % 5) as i32))
                .collect();
            let e: Vec<Option<i64>> = ids
                .iter()
                .map(|&i| (i % 11 != 0).then_some(i * 41 + 3))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int32Array::from(a)),
                    Arc::new(Int64Array::from(b)),
                    Arc::new(Int64Array::from(c)),
                    Arc::new(Int32Array::from(d)),
                    Arc::new(Int64Array::from(e)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
            row_start += rows_per_rg as i64;
        }
        writer.close()?;
    }
    Ok(dir)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_bounded_memory_pool_both_pushdown_modes() -> Result<()> {
    // 2 files x 2 RGs x 4800 rows, 6 fixed-width columns, 8 workers.
    let dir = wide_six_col_split_fixture(2, 2, 4800)?;
    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };
    let queries = [
        "SELECT * FROM t WHERE a > 100",
        "SELECT COUNT(*) AS n FROM t WHERE a > 500 AND d = 1",
    ];

    for pushdown in [false, true] {
        let stock =
            split_context(&dir, "off", 8, pushdown, true, None, None, None).await?;
        for sql in queries {
            let expected = stock.sql(sql).await?.collect().await?;

            // 1. Bounded pool smaller than all in-flight slice estimates combined
            //    (only ~2-3 slices fit at once across 8 workers) must pace cleanly
            //    via backpressure, split all 4 RGs, and match stock.
            for round in 0..3 {
                let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(48 << 10));
                let native = split_context(
                    &dir,
                    "required",
                    8,
                    pushdown,
                    true,
                    Some(split_cfg.clone()),
                    None,
                    Some(Arc::clone(&pool)),
                )
                .await?;
                let plan = native.sql(sql).await?.create_physical_plan().await?;
                let actual = timeout(
                    Duration::from_secs(15),
                    collect(Arc::clone(&plan), native.task_ctx()),
                )
                .await
                .expect("timed out under bounded memory pool")?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "bounded pool pushdown={pushdown} round={round}: {sql}"
                );
                assert_eq!(
                    metric(plan.as_ref(), "parquet_split_row_groups"),
                    4,
                    "expected all 4 RGs to split under 48 KiB pool (pushdown={pushdown}): {sql}"
                );
                assert_eq!(pool.reserved(), 0);
            }

            // 2. Pool smaller than even a single slice must fall back cleanly to
            //    the unsplit reader before publishing slice 0 instead of erroring.
            let tiny_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024));
            let native = split_context(
                &dir,
                "required",
                8,
                pushdown,
                true,
                Some(split_cfg.clone()),
                None,
                Some(Arc::clone(&tiny_pool)),
            )
            .await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = timeout(
                Duration::from_secs(15),
                collect(Arc::clone(&plan), native.task_ctx()),
            )
            .await
            .expect("timed out on tiny-pool fallback")?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "tiny pool fallback pushdown={pushdown}: {sql}"
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_split_row_groups"),
                0,
                "expected clean unsplit fallback under 1 KiB pool (pushdown={pushdown}): {sql}"
            );
            assert_eq!(tiny_pool.reserved(), 0);
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_tight_buffer_cap_both_pushdown_modes() -> Result<()> {
    // 2 files x 2 RGs x 4800 rows, 6 fixed-width columns, 8 workers.
    // Tight split_buffer_cap_bytes forces frontier serialization across file
    // lanes AND slice-by-slice cap backpressure across ready/worker/last-slice
    // transitions for both plain and multi-conjunct pushed filter paths.
    let dir = wide_six_col_split_fixture(2, 2, 4800)?;
    let queries = [
        ("SELECT * FROM t WHERE a > 100", 48 << 10),
        (
            "SELECT COUNT(*) AS n FROM t WHERE a > 500 AND d = 1",
            16 << 10,
        ),
    ];

    for pushdown in [false, true] {
        let stock =
            split_context(&dir, "off", 8, pushdown, true, None, None, None).await?;
        for (sql, tight_cap) in queries {
            let expected = stock.sql(sql).await?.collect().await?;
            let split_cfg = ParquetSplitConfig {
                enabled: true,
                min_row_group_rows: 800,
                target_slice_rows: 300,
                split_buffer_cap_bytes: tight_cap,
                ..Default::default()
            };
            for round in 0..5 {
                let pool: Arc<dyn MemoryPool> =
                    Arc::new(GreedyMemoryPool::new(128 << 10));
                let native = split_context(
                    &dir,
                    "required",
                    8,
                    pushdown,
                    true,
                    Some(split_cfg.clone()),
                    None,
                    Some(Arc::clone(&pool)),
                )
                .await?;
                let plan = native.sql(sql).await?.create_physical_plan().await?;
                let actual = timeout(
                    Duration::from_secs(15),
                    collect(Arc::clone(&plan), native.task_ctx()),
                )
                .await
                .expect("timed out under tight split_buffer_cap_bytes")?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "tight cap={tight_cap} pushdown={pushdown} round={round}: {sql}"
                );
                assert_eq!(
                    metric(plan.as_ref(), "parquet_split_row_groups"),
                    4,
                    "expected all 4 RGs to split under tight cap={tight_cap} (pushdown={pushdown}, round={round}): {sql}"
                );
                assert_eq!(pool.reserved(), 0);
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn intra_rg_splitting_small_pool_sweep_both_pushdown_modes() -> Result<()> {
    // 8 files x 1 RG x 4800 rows, id (Int64) + dictionary-encoded a, b, d with
    // 70-row pages, batch_size=1000, 8 workers: reproduces pool-unaware
    // multi-lane admission failures in the 6-24 KiB transition band where slice 0
    // fits individually but pinned dictionaries + later slices exceed the pool.
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("a", DataType::Int32, true),
        Field::new("b", DataType::Int32, true),
        Field::new("d", DataType::Int32, true),
    ]));
    let rows_per_rg = 4800usize;
    let mut row_start = 0i64;
    for file in 0..8usize {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .set_write_batch_size(35)
            .set_data_page_row_count_limit(70)
            .set_data_page_size_limit(256)
            .set_dictionary_page_size_limit(256)
            .set_dictionary_enabled(true)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("part-{file:03}.parquet")))?,
            Arc::clone(&schema),
            Some(props),
        )?;
        let ids: Vec<i64> = (row_start..row_start + rows_per_rg as i64).collect();
        let a: Vec<Option<i32>> = ids
            .iter()
            .map(|&i| (i % 19 != 0).then_some(((i % 10) * 10) as i32))
            .collect();
        let b: Vec<Option<i32>> = ids
            .iter()
            .map(|&i| (i % 17 != 0).then_some((i % 11) as i32))
            .collect();
        let d: Vec<Option<i32>> = ids
            .iter()
            .map(|&i| (i % 23 != 0).then_some((i % 5) as i32))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int32Array::from(a)),
                Arc::new(Int32Array::from(b)),
                Arc::new(Int32Array::from(d)),
            ],
        )?;
        writer.write(&batch)?;
        writer.close()?;
        row_start += rows_per_rg as i64;
    }

    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };

    // Sweep two workloads across 1..=64 KiB in 1 KiB steps:
    // 1) batch_size=1000, COUNT(*) WHERE a > 50 AND d = 1 (reproduces the exact
    //    multi-lane 6-8 KiB dictionary-pinning failure on pushdown=false).
    // 2) batch_size=128, SELECT id, b WHERE a > 50 AND d = 1 (exercises the full
    //    fallback -> single-lane -> multi-lane transition band for BOTH pushdown
    //    modes, including Phase-1 + Phase-2 admission).
    let cases = [
        (
            1000usize,
            "SELECT COUNT(*) AS n FROM t WHERE a > 50 AND d = 1",
            false,
        ),
        (128usize, "SELECT id, b FROM t WHERE a > 50 AND d = 1", true),
    ];

    for (batch_size, sql, require_split_both_modes) in cases {
        for pushdown in [false, true] {
            let mut stock_cfg = SessionConfig::new()
                .with_target_partitions(8)
                .with_batch_size(batch_size);
            stock_cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            stock_cfg.options_mut().execution.parquet.enable_page_index = true;
            stock_cfg.options_mut().execution.collect_statistics = false;
            let stock = SessionContext::new_with_config(stock_cfg);
            stock
                .register_parquet(
                    "t",
                    dir.path().to_str().unwrap(),
                    ParquetReadOptions::default(),
                )
                .await?;
            let expected = stock.sql(sql).await?.collect().await?;
            let table = stock.table_provider("t").await?;

            let mut saw_unsplit = false;
            let mut saw_split = false;

            for pool_kib in 1usize..=64 {
                let repeats = if (6..=24).contains(&pool_kib) { 2 } else { 1 };
                for round in 0..repeats {
                    let pool: Arc<dyn MemoryPool> =
                        Arc::new(GreedyMemoryPool::new(pool_kib << 10));
                    let mut config = SessionConfig::new()
                        .with_target_partitions(8)
                        .with_batch_size(batch_size);
                    config.options_mut().execution.parquet.pushdown_filters = pushdown;
                    config.options_mut().execution.parquet.enable_page_index = true;
                    config.options_mut().execution.collect_statistics = false;
                    config.set_extension(Arc::new(split_cfg.clone()));
                    let runtime = RuntimeEnvBuilder::new()
                        .with_memory_pool(Arc::clone(&pool))
                        .build_arc()?;
                    let native = SessionContext::new_with_config_rt(config, runtime);
                    native.register_table("t", Arc::clone(&table))?;
                    native
                        .sql("SET datafusion.execution.morsel_mode = 'required'")
                        .await?;
                    let plan = native.sql(sql).await?.create_physical_plan().await?;
                    let actual = timeout(
                        Duration::from_secs(15),
                        collect(Arc::clone(&plan), native.task_ctx()),
                    )
                    .await
                    .unwrap_or_else(|_| {
                        panic!(
                            "timed out at pool={pool_kib}KiB batch={batch_size} pushdown={pushdown} round={round}: {sql}"
                        )
                    })
                    .unwrap_or_else(|err| {
                        panic!(
                            "failed at pool={pool_kib}KiB batch={batch_size} pushdown={pushdown} round={round}: {sql}: {err}"
                        )
                    });
                    assert_eq!(
                        batches_to_sort_string(&actual),
                        batches_to_sort_string(&expected),
                        "row mismatch at pool={pool_kib}KiB batch={batch_size} pushdown={pushdown} round={round}: {sql}"
                    );
                    let split_rgs = metric(plan.as_ref(), "parquet_split_row_groups");
                    if split_rgs == 0 {
                        saw_unsplit = true;
                    } else {
                        saw_split = true;
                    }
                    assert_eq!(pool.reserved(), 0);
                }
            }
            if !pushdown || require_split_both_modes {
                assert!(
                    saw_unsplit && saw_split,
                    "expected sweep to cover both fallback and split regimes (batch={batch_size}, pushdown={pushdown}, saw_unsplit={saw_unsplit}, saw_split={saw_split})"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parquet_group_count_parity_across_pushdown_nulls_empty_and_schema_adaptation()
-> Result<()> {
    let dir = TempDir::new()?;
    let person_fields = Fields::from(vec![Field::new("name", DataType::Utf8, true)]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("gate", DataType::Int32, true),
        Field::new("person", DataType::Struct(person_fields.clone()), true),
    ]));
    for file in 0..2i32 {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(4))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("{file}.parquet")))?,
            Arc::clone(&schema),
            Some(properties),
        )?;
        let base = file * 12;
        let ids: Vec<i32> = (base..base + 12).collect();
        let gates: Vec<Option<i32>> = vec![
            None,
            Some(12),
            Some(12),
            Some(5),
            None,
            Some(20),
            Some(12),
            Some(20),
            Some(5),
            None,
            Some(30),
            Some(5),
        ];
        let names = Arc::new(StringArray::from(vec![
            Some("a"),
            Some("b"),
            None,
            Some("d"),
            Some("e"),
            Some("f"),
            Some("g"),
            Some("h"),
            Some("i"),
            Some("j"),
            Some("k"),
            Some("l"),
        ]));
        let person = StructArray::try_new(
            person_fields.clone(),
            vec![names],
            Some(
                vec![
                    true, true, false, true, true, true, false, true, true, false, true,
                    true,
                ]
                .into(),
            ),
        )?;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(gates)),
                Arc::new(person),
            ],
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let empty = TempDir::new()?;
    let queries = [
        "SELECT gate, COUNT(*) AS n FROM t GROUP BY gate",
        "SELECT gate, COUNT(*) AS n FROM t WHERE id >= 4 GROUP BY gate",
        "SELECT gate, COUNT(*) AS n FROM t WHERE gate > 10 GROUP BY gate",
        "SELECT COUNT(*) + 1 AS n, gate FROM t WHERE gate > 10 AND person IS NOT NULL GROUP BY gate",
        "SELECT gate, COUNT(*) AS n FROM t WHERE gate > 10 AND random() >= 0.0 GROUP BY gate",
        "SELECT gate, COUNT(*) AS n FROM t WHERE gate > 100 GROUP BY gate",
        "SELECT gate, COUNT(*) AS n FROM empty GROUP BY gate",
    ];

    for pushdown in [false, true] {
        for workers in [1, 4] {
            let stock = context(&dir, "off", pushdown).await?;
            let native = context(&dir, "required", pushdown).await?;
            for ctx in [&stock, &native] {
                ctx.sql(&format!(
                    "SET datafusion.execution.target_partitions = {workers}"
                ))
                .await?;
                ctx.sql("SET datafusion.execution.batch_size = 2").await?;
                ctx.register_parquet(
                    "empty",
                    empty.path().to_str().unwrap(),
                    ParquetReadOptions::default().schema(schema.as_ref()),
                )
                .await?;
            }
            for sql in queries {
                let expected_plan = stock.sql(sql).await?.create_physical_plan().await?;
                let actual_plan = native.sql(sql).await?.create_physical_plan().await?;
                let display = displayable(actual_plan.as_ref()).indent(false).to_string();
                assert!(
                    display.contains("NativeParquet")
                        && display.contains("GroupCountSink")
                        && display.contains("FinalizedGroupCountSource"),
                    "pushdown={pushdown}, workers={workers}, {sql}: {display}"
                );
                assert_eq!(actual_plan.schema(), expected_plan.schema(), "{sql}");
                let expected = collect(expected_plan, stock.task_ctx()).await?;
                let actual = collect(Arc::clone(&actual_plan), native.task_ctx()).await?;
                assert!(actual.iter().all(|b| b.num_rows() <= 2), "{sql}");
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "pushdown={pushdown}, workers={workers}: {sql}"
                );
                assert_eq!(
                    metric(actual_plan.as_ref(), "group_count_finalizations"),
                    1,
                    "{sql}"
                );
                if sql.contains("empty") || sql.contains("gate > 100") {
                    assert_eq!(
                        actual.iter().map(RecordBatch::num_rows).sum::<usize>(),
                        0
                    );
                }
            }
        }
    }

    // Schema adaptation (Int32 -> Int64 widening on GROUP BY key)
    let adapted_schema = Schema::new(vec![
        Field::new("gate", DataType::Int64, true),
        Field::new("id", DataType::Int32, false),
    ]);
    for pushdown in [false, true] {
        let stock = context(&dir, "off", pushdown).await?;
        let native = context(&dir, "required", pushdown).await?;
        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "adapted",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default().schema(&adapted_schema),
            )
            .await?;
        }
        let sql = "SELECT gate, COUNT(*) AS n FROM adapted WHERE id >= 3 GROUP BY gate";
        let expected_plan = stock.sql(sql).await?.create_physical_plan().await?;
        let actual_plan = native.sql(sql).await?.create_physical_plan().await?;
        assert_eq!(actual_plan.schema(), expected_plan.schema());
        let expected = collect(expected_plan, stock.task_ctx()).await?;
        let actual = collect(actual_plan, native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parquet_group_count_high_cardinality_concurrent_oom_error_and_cancellation()
-> Result<()> {
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("gate", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    for file in 0..8i64 {
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(500))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("{file}.parquet")))?,
            Arc::clone(&schema),
            Some(properties),
        )?;
        let base = file * 2_000;
        let keys: Vec<Option<i64>> = (base..base + 2_000)
            .map(|i| if i % 503 == 0 { None } else { Some(i) })
            .collect();
        let gates: Vec<i32> = (base..base + 2_000)
            .map(|i| if i == 4_321 { 0 } else { (i % 7) as i32 + 1 })
            .collect();
        let payloads: Vec<&str> = vec!["p"; 2_000];
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(keys)),
                Arc::new(Int32Array::from(gates)),
                Arc::new(StringArray::from(payloads)),
            ],
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let sql = "SELECT k, COUNT(*) AS n FROM t WHERE gate > 2 GROUP BY k";
    let stock = context(&dir, "off", true).await?;
    let expected = stock.sql(sql).await?.collect().await?;

    // 1. Concurrent multi-worker execution with bounded output batches & pool cleanup.
    for pushdown in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let native = split_context(
            &dir,
            "required",
            4,
            pushdown,
            false,
            None,
            None,
            Some(Arc::clone(&pool)),
        )
        .await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let (a, b) = tokio::try_join!(
            collect(Arc::clone(&plan), native.task_ctx()),
            collect(Arc::clone(&plan), native.task_ctx()),
        )?;
        for batches in [&a, &b] {
            assert!(batches.len() > 1);
            assert!(batches.iter().all(|batch| batch.num_rows() <= 128));
            assert_eq!(
                batches_to_sort_string(batches),
                batches_to_sort_string(&expected),
                "pushdown={pushdown}"
            );
        }
        assert_eq!(metric(plan.as_ref(), "group_count_finalizations"), 2);
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Tight memory pool fails cleanly with ResourcesExhausted and releases all memory.
    for pushdown in [false, true] {
        let tight_pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let native = split_context(
            &dir,
            "required",
            4,
            pushdown,
            false,
            None,
            None,
            Some(Arc::clone(&tight_pool)),
        )
        .await?;
        let plan = native
            .sql("SELECT k, COUNT(*) AS n FROM t GROUP BY k")
            .await?
            .create_physical_plan()
            .await?;
        let err = collect(Arc::clone(&plan), native.task_ctx())
            .await
            .unwrap_err();
        assert!(
            matches!(
                err,
                datafusion::error::DataFusionError::ResourcesExhausted(_)
            ),
            "pushdown={pushdown}: expected ResourcesExhausted, got: {err}"
        );
        assert_eq!(metric(plan.as_ref(), "group_count_finalizations"), 0);
        assert_eq!(tight_pool.reserved(), 0);
    }

    // 3. Worker error during Parquet filter skips finalization and cleans up reservations.
    for pushdown in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let native = split_context(
            &dir,
            "required",
            4,
            pushdown,
            false,
            None,
            None,
            Some(Arc::clone(&pool)),
        )
        .await?;
        let plan = native
            .sql("SELECT k, COUNT(*) AS n FROM t WHERE 100 / gate > 1 GROUP BY k")
            .await?
            .create_physical_plan()
            .await?;
        let err = collect(Arc::clone(&plan), native.task_ctx())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.to_lowercase().contains("divide by zero"),
            "pushdown={pushdown}: {err}"
        );
        assert_eq!(metric(plan.as_ref(), "group_count_finalizations"), 0);
        assert_eq!(pool.reserved(), 0);
    }

    // 4. Early stream cancellation frees all memory reservations.
    for pushdown in [false, true] {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let native = split_context(
            &dir,
            "required",
            4,
            pushdown,
            false,
            None,
            None,
            Some(Arc::clone(&pool)),
        )
        .await?;
        let plan = native
            .sql("SELECT k, COUNT(*) AS n FROM t GROUP BY k")
            .await?
            .create_physical_plan()
            .await?;
        let mut stream = execute_stream(Arc::clone(&plan), native.task_ctx())?;
        let first = stream.next().await.expect("first batch")?;
        assert_eq!(first.num_rows(), 128);
        drop(stream);
        timeout(Duration::from_secs(5), async {
            while pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("pool reservation leaked after early cancellation");
    }

    // 5. Unsupported Parquet GROUP BY rejects in required mode and falls back in prefer mode.
    let prefer = context(&dir, "prefer", false).await?;
    let required = context(&dir, "required", false).await?;
    for bad_sql in [
        "SELECT k, COUNT(DISTINCT gate), SUM(DISTINCT gate) FROM t GROUP BY k",
        "SELECT k, COUNT(*) FILTER (WHERE gate > 0) FROM t GROUP BY k",
        "SELECT k, MEDIAN(gate) FROM t GROUP BY k",
    ] {
        let err = required
            .sql(bad_sql)
            .await?
            .create_physical_plan()
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("morsel_mode=required"), "{bad_sql}: {err}");
        let fallback = prefer.sql(bad_sql).await?.create_physical_plan().await?;
        assert!(
            !displayable(fallback.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec"),
            "{bad_sql}"
        );
        let actual = collect(fallback, prefer.task_ctx()).await?;
        let expected = stock.sql(bad_sql).await?.collect().await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "{bad_sql}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_column_row_filter_conjuncts_decode_once() -> Result<()> {
    let dir = TempDir::new()?;
    let n: i64 = 10_000;
    let batch = RecordBatch::try_from_iter([
        ("x", Arc::new(Int64Array::from_iter_values(0..n)) as _),
        (
            "y",
            Arc::new(Int64Array::from_iter_values((0..n).map(|i| i % 100))) as _,
        ),
        (
            "z",
            Arc::new(Int64Array::from_iter(
                (0..n).map(|i| if i % 17 == 0 { None } else { Some(i % 50) }),
            )) as _,
        ),
        (
            "payload",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| format!("row-{i:06}")),
            )) as _,
        ),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(n as usize))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("data.parquet"))?,
        batch.schema(),
        Some(props),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let make_ctx = |mode: &str, reorder: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new().with_target_partitions(2);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = reorder;
            config.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    // Single-column range + inequality (3 conjuncts on `x`): with grouping,
    // `x` must be decoded once (10,000 inner records), not 3x (~27,001).
    let sql_single_col =
        "SELECT COUNT(*) FROM t WHERE x >= 1000 AND x <= 9000 AND x <> 5000";
    for reorder in [false, true] {
        let stock = make_ctx("off", reorder).await?;
        let native = make_ctx("required", reorder).await?;
        let expected = stock.sql(sql_single_col).await?.collect().await?;
        let plan = native
            .sql(sql_single_col)
            .await?
            .create_physical_plan()
            .await?;
        assert!(
            displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec")
        );
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        // Single-column range + inequality (3 conjuncts on `x`) must be grouped
        // into 1 ArrowPredicate so `x` is decoded once instead of 3x.
        assert_eq!(
            metric(plan.as_ref(), "row_filter_predicates"),
            1,
            "reorder={reorder}: expected 3 same-column conjuncts on `x` to group into 1 ArrowPredicate"
        );
    }

    // Multi-column Q6-like range predicates with NULLs: 6 conjuncts across 3 columns
    // (`x` 2x, `y` 2x, `z` 2x) must group into 3 ArrowPredicates (1 per column).
    let sql_multi_col = "SELECT x, payload FROM t \
        WHERE x >= 1000 AND x < 9000 AND y >= 10 AND y <= 60 AND z >= 5 AND z < 40";
    for reorder in [false, true] {
        let stock = make_ctx("off", reorder).await?;
        let native = make_ctx("required", reorder).await?;
        let expected = stock.sql(sql_multi_col).await?.collect().await?;
        let plan = native
            .sql(sql_multi_col)
            .await?
            .create_physical_plan()
            .await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(
            metric(plan.as_ref(), "row_filter_predicates"),
            3,
            "reorder={reorder}: expected 6 conjuncts across 3 columns to group into 3 ArrowPredicates"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_column_row_filter_preserves_guarded_filters_and_respects_pruning_setting()
-> Result<()> {
    let dir = TempDir::new()?;
    let n = 2_000usize;
    let s_values: Vec<Option<String>> = (0..n)
        .map(|i| match i % 7 {
            0 => Some(String::new()),
            1 => None,
            2 => Some("3".to_owned()),
            3 => Some("6".to_owned()),
            4 => Some("42".to_owned()),
            5 => Some("-10".to_owned()),
            _ => Some((i % 20).to_string()),
        })
        .collect();
    let x_values: Vec<Option<i32>> = (0..n)
        .map(|i| match i % 6 {
            0 => Some(0),
            1 => None,
            2 => Some(-5),
            3 => Some(10),
            4 => Some(25),
            _ => Some(50),
        })
        .collect();
    let non_null_values: Vec<i64> = (10..10 + n as i64).collect();
    let batch = RecordBatch::try_from_iter([
        ("s", Arc::new(StringArray::from(s_values)) as _),
        ("x", Arc::new(Int32Array::from(x_values)) as _),
        ("k", Arc::new(Int64Array::from(non_null_values)) as _),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(500))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("guarded.parquet"))?,
        batch.schema(),
        Some(props),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let make_ctx = |mode: &str, reorder: bool, pruning: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new().with_target_partitions(2);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = reorder;
            config.options_mut().execution.parquet.pruning = pruning;
            config.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    // 1. Guarded CAST and guarded division must never evaluate the fallible
    // conjunct on rows rejected by the earlier guard, while still grouping
    // same-column conjuncts into 1 ArrowPredicate so the column decodes once.
    let guarded_queries = [
        "SELECT COUNT(*) FROM t WHERE s <> '' AND CAST(s AS INT) > 5",
        "SELECT COUNT(*) FROM t WHERE x <> 0 AND 100 / x > 3",
        "SELECT k FROM t WHERE s <> '' AND CAST(s AS INT) > 5 AND x <> 0 AND 100 / x > 3",
    ];
    for reorder in [false, true] {
        let stock = make_ctx("off", reorder, true).await?;
        let native = make_ctx("required", reorder, true).await?;
        for sql in guarded_queries {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            assert!(
                displayable(plan.as_ref())
                    .indent(false)
                    .to_string()
                    .contains("MorselExec")
            );
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "reorder={reorder}: {sql}"
            );
            let expected_preds = if sql.contains("AND x") { 2 } else { 1 };
            assert_eq!(
                metric(plan.as_ref(), "row_filter_predicates"),
                expected_preds,
                "reorder={reorder}: {sql}"
            );
        }
    }

    // 2. Always-true conjunct elision MUST respect `execution.parquet.pruning=false`:
    // `k >= 0` is strictly contained in every RG's stats (min=10, 0 nulls), so with
    // `pruning=true` it is elided (only `x > 5` remains -> 1 predicate), whereas
    // with `pruning=false` row-group stats are NOT consulted (`k >= 0` and `x > 5`
    // both remain -> 2 predicates).
    let sql_elision = "SELECT COUNT(*) FROM t WHERE k >= 0 AND x > 5";
    let native_pruning_off = make_ctx("required", false, false).await?;
    let plan_off = native_pruning_off
        .sql(sql_elision)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&plan_off), native_pruning_off.task_ctx()).await?;
    assert_eq!(
        metric(plan_off.as_ref(), "row_filter_predicates"),
        2,
        "pruning=false must NOT elide conjuncts using row-group statistics"
    );

    let native_pruning_on = make_ctx("required", false, true).await?;
    let plan_on = native_pruning_on
        .sql(sql_elision)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&plan_on), native_pruning_on.task_ctx()).await?;
    assert_eq!(
        metric(plan_on.as_ref(), "row_filter_predicates"),
        1,
        "pruning=true should elide always-true `k >= 0` using row-group statistics"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn row_filter_elision_preserves_float_nan_and_cross_column_guards() -> Result<()> {
    // 1. Float NaN regression: Parquet min/max stats omit NaN, so `f <= 10.0`
    // MUST NOT be elided when `f` is Float64 (NaN every 10th row, 0..4 otherwise).
    let nan_dir = TempDir::new()?;
    let f_vals: Vec<f64> = (0..1000)
        .map(|i| {
            if i % 10 == 0 {
                f64::NAN
            } else {
                (i % 5) as f64
            }
        })
        .collect();
    let g_vals: Vec<i64> = (0..1000).collect();
    let nan_batch = RecordBatch::try_from_iter([
        ("f", Arc::new(Float64Array::from(f_vals)) as _),
        ("g", Arc::new(Int64Array::from(g_vals)) as _),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(250))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(nan_dir.path().join("float_nan.parquet"))?,
        nan_batch.schema(),
        Some(props),
    )?;
    writer.write(&nan_batch)?;
    writer.close()?;

    for reorder in [false, true] {
        let mut stock_cfg = SessionConfig::new().with_target_partitions(2);
        stock_cfg.options_mut().execution.parquet.pushdown_filters = true;
        stock_cfg.options_mut().execution.parquet.reorder_filters = reorder;
        stock_cfg.options_mut().execution.parquet.pruning = true;
        stock_cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(stock_cfg.clone());
        let native = SessionContext::new_with_config(stock_cfg);
        for (ctx, mode) in [(&stock, "off"), (&native, "required")] {
            ctx.register_parquet(
                "t",
                nan_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
        }
        let sql = "SELECT COUNT(*) FROM t WHERE f <= 10.0 AND g % 3 = 0";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        assert!(
            displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec")
        );
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "reorder={reorder}: float NaN filter must match stock (expected 300)"
        );
    }

    // 2. Cross-column guard regression: `s <> '' AND kind = 'num' AND CAST(s AS INT) > 5`
    // must never move the fallible `CAST(s AS INT) > 5` ahead of `kind = 'num'`.
    // Also test a wide `kind` column so `required_bytes(s) < required_bytes(kind)` under
    // `reorder_filters = true`.
    let guard_dir = TempDir::new()?;
    let n = 1000usize;
    let s_vals: Vec<String> = (0..n)
        .map(|i| match i % 4 {
            0 => String::new(),
            1 => format!("abc{i}"),
            2 => "3".to_owned(),
            _ => format!("{}", 6 + (i % 50)),
        })
        .collect();
    let kind_vals: Vec<&str> = (0..n)
        .map(|i| if i % 4 == 1 { "txt" } else { "num" })
        .collect();
    let wide_kind_vals: Vec<String> = (0..n)
        .map(|i| {
            if i % 4 == 1 {
                format!("txt-wide-unique-padding-{i:08}")
            } else {
                "num".to_owned()
            }
        })
        .collect();
    let guard_batch = RecordBatch::try_from_iter([
        ("s", Arc::new(StringArray::from(s_vals)) as _),
        ("kind", Arc::new(StringArray::from(kind_vals)) as _),
        (
            "wide_kind",
            Arc::new(StringArray::from(wide_kind_vals)) as _,
        ),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(250))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(guard_dir.path().join("cross_guard.parquet"))?,
        guard_batch.schema(),
        Some(props),
    )?;
    writer.write(&guard_batch)?;
    writer.close()?;

    for reorder in [false, true] {
        let mut cfg = SessionConfig::new().with_target_partitions(2);
        cfg.options_mut().execution.parquet.pushdown_filters = true;
        cfg.options_mut().execution.parquet.reorder_filters = reorder;
        cfg.options_mut().execution.parquet.pruning = true;
        cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = SessionContext::new_with_config(cfg);
        for (ctx, mode) in [(&stock, "off"), (&native, "required")] {
            ctx.register_parquet(
                "t",
                guard_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
        }
        let sql = "SELECT COUNT(*) FROM t WHERE s <> '' AND kind = 'num' AND CAST(s AS INT) > 5";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "reorder={reorder}: {sql}"
        );

        // Even when the guard column (`wide_kind`) is wider than `s`, morsel
        // keeps infallible guards ahead of the fallible `CAST` under `reorder=true`.
        let sql_wide = "SELECT COUNT(*) FROM t WHERE s <> '' AND wide_kind = 'num' AND CAST(s AS INT) > 5";
        let plan_wide = native.sql(sql_wide).await?.create_physical_plan().await?;
        let actual_wide = collect(Arc::clone(&plan_wide), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual_wide),
            batches_to_sort_string(&expected),
            "reorder={reorder}: {sql_wide}"
        );
    }

    Ok(())
}

async fn adaptive_context(
    dir: &TempDir,
    table_name: &str,
    morsel_mode: &str,
    pushdown: bool,
    adaptive_cfg: Option<AdaptiveRowFilterConfig>,
) -> Result<SessionContext> {
    let mut cfg = SessionConfig::new().with_target_partitions(4);
    cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
    cfg.options_mut().execution.collect_statistics = false;
    if let Some(adaptive) = adaptive_cfg {
        cfg = cfg.with_extension(Arc::new(adaptive));
    }
    let ctx = SessionContext::new_with_config(cfg);
    ctx.register_parquet(
        table_name,
        dir.path().to_str().unwrap(),
        ParquetReadOptions::default(),
    )
    .await?;
    ctx.sql(&format!(
        "SET datafusion.execution.morsel_mode = '{morsel_mode}'"
    ))
    .await?;
    Ok(ctx)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_row_filter_alternating_mode_parity_nulls_residual_count_and_joins()
-> Result<()> {
    let fact_dir = TempDir::new()?;
    let dim_dir = TempDir::new()?;

    // Multi-RG fact table with NULLs, an all-filtered RG (rg 0: k=0..99, gate=-10),
    // a fully-matched RG (rg 1: gate=500..599), mixed RGs with NULLs, and a zero-value
    // column `x` for guarded division `x <> 0 AND 100 / x > 3`.
    let rg_rows = 200usize;
    let num_rgs = 12usize;
    let total = rg_rows * num_rgs;
    let mut ids = Vec::with_capacity(total);
    let mut keys = Vec::with_capacity(total);
    let mut gates = Vec::with_capacity(total);
    let mut xs = Vec::with_capacity(total);
    let mut payloads = Vec::with_capacity(total);
    for rg in 0..num_rgs {
        for r in 0..rg_rows {
            let i = rg * rg_rows + r;
            ids.push(i as i32);
            keys.push((i % 50) as i32);
            let gate = match rg {
                0 => Some(-10),              // all filtered for gate > 10
                1 => Some(500 + (r as i32)), // fully matched for gate > 10
                _ if r % 11 == 0 => None,    // NULLs
                _ => Some((i % 30) as i32),  // mixed
            };
            gates.push(gate);
            xs.push(if r % 5 == 0 { 0 } else { (r % 40) as i32 });
            payloads.push(if r % 13 == 0 {
                None
            } else {
                Some(format!("val-{i:05}"))
            });
        }
    }
    let fact_batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(ids)) as _),
        ("k", Arc::new(Int32Array::from(keys)) as _),
        ("gate", Arc::new(Int32Array::from(gates)) as _),
        ("x", Arc::new(Int32Array::from(xs)) as _),
        ("payload", Arc::new(StringArray::from(payloads)) as _),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rg_rows))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(fact_dir.path().join("fact.parquet"))?,
        fact_batch.schema(),
        Some(props),
    )?;
    writer.write(&fact_batch)?;
    writer.close()?;

    let dim_batch = RecordBatch::try_from_iter([
        ("dk", Arc::new(Int32Array::from(vec![3, 7, 19, 41])) as _),
        (
            "dtag",
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])) as _,
        ),
    ])?;
    let mut dwriter = ArrowWriter::try_new(
        File::create(dim_dir.path().join("dim.parquet"))?,
        dim_batch.schema(),
        None,
    )?;
    dwriter.write(&dim_batch)?;
    dwriter.close()?;

    // Volatile UDF forces a residual Operator::Filter above the pushed Parquet predicate.
    let volatile_keep = create_udf(
        "volatile_keep_even",
        vec![DataType::Int32],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(|args: &[ColumnarValue]| match &args[0] {
            ColumnarValue::Array(arr) => {
                let ints = arr.as_any().downcast_ref::<Int32Array>().unwrap();
                let mask: BooleanArray =
                    ints.iter().map(|v| v.map(|n| n % 2 == 0)).collect();
                Ok(ColumnarValue::Array(Arc::new(mask)))
            }
            ColumnarValue::Scalar(_) => unreachable!(),
        }),
    );

    let queries = [
        // Basic projection + NULLs + all-filtered + fully-matched RGs
        "SELECT id, payload FROM fact WHERE gate > 10 AND k < 25",
        // Narrowed output (predicate column `gate` dropped from output)
        "SELECT id, payload FROM fact WHERE gate > 10",
        // COUNT(*) (0 output columns)
        "SELECT COUNT(*) FROM fact WHERE gate > 10 AND k < 25",
        // GROUP BY aggregate
        "SELECT k, COUNT(*), SUM(id) FROM fact WHERE gate > 10 GROUP BY k",
        // Residual non-pushable volatile predicate alongside pushed predicate
        "SELECT id, payload FROM fact WHERE gate > 10 AND volatile_keep_even(id)",
        // Guarded fallible division (`x <> 0 AND 100 / x > 3`)
        "SELECT COUNT(*), SUM(id) FROM fact WHERE x <> 0 AND 100 / x > 3",
        // Dynamic join filter (inner join)
        "SELECT f.id, f.payload, d.dtag FROM fact f JOIN dim d ON f.k = d.dk WHERE f.gate > 10",
        // Dynamic join filter with empty build side short-circuit
        "SELECT f.id, f.payload FROM fact f JOIN dim d ON f.k = d.dk WHERE d.dk > 1000",
    ];

    let stock = adaptive_context(&fact_dir, "fact", "off", true, None).await?;
    stock
        .register_parquet(
            "dim",
            dim_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    stock.register_udf(volatile_keep.clone());

    let modes = [
        AdaptiveRowFilterMode::ForceRowFilter,
        AdaptiveRowFilterMode::ForceBulk,
        AdaptiveRowFilterMode::AlternateForTest,
        AdaptiveRowFilterMode::Adaptive,
    ];

    for mode in modes {
        let cfg = AdaptiveRowFilterConfig {
            mode,
            probe_rgs_per_mode: 2,
            reprobe_interval: 4,
            ..Default::default()
        };
        let native =
            adaptive_context(&fact_dir, "fact", "required", true, Some(cfg)).await?;
        native
            .register_parquet(
                "dim",
                dim_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        native.register_udf(volatile_keep.clone());

        for sql in queries {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            assert!(
                displayable(plan.as_ref())
                    .indent(false)
                    .to_string()
                    .contains("MorselExec"),
                "mode={mode:?}: {sql}"
            );
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "parity mismatch for mode={mode:?}, sql={sql}"
            );
            if mode == AdaptiveRowFilterMode::AlternateForTest
                && sql == "SELECT id, payload FROM fact WHERE gate > 10 AND k < 25"
            {
                assert!(
                    metric(plan.as_ref(), "adaptive_row_filter_rgs") > 0
                        && metric(plan.as_ref(), "adaptive_bulk_decode_rgs") > 0,
                    "AlternateForTest must exercise both RowFilter and BulkDecode"
                );
            }
        }
    }

    // Verify pushdown_filters = false strictly uses BulkDecode (no RowFilter / adaptive controller).
    let no_pd = adaptive_context(&fact_dir, "fact", "required", false, None).await?;
    let plan = no_pd
        .sql("SELECT id, payload FROM fact WHERE gate > 10 AND k < 25")
        .await?
        .create_physical_plan()
        .await?;
    let expected = stock
        .sql("SELECT id, payload FROM fact WHERE gate > 10 AND k < 25")
        .await?
        .collect()
        .await?;
    let actual = collect(Arc::clone(&plan), no_pd.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    assert_eq!(metric(plan.as_ref(), "pushdown_rows_pruned"), 0);
    assert_eq!(metric(plan.as_ref(), "adaptive_row_filter_rgs"), 0);

    // Verify stream drop (early LIMIT cancellation) and error cancellation across alternating modes.
    let alt_cfg = AdaptiveRowFilterConfig {
        mode: AdaptiveRowFilterMode::AlternateForTest,
        ..Default::default()
    };
    let native_alt =
        adaptive_context(&fact_dir, "fact", "required", true, Some(alt_cfg)).await?;
    let limit_plan = native_alt
        .sql("SELECT id, payload FROM fact WHERE gate > 10 LIMIT 5")
        .await?
        .create_physical_plan()
        .await?;
    let mut stream = execute_stream(limit_plan, native_alt.task_ctx())?;
    let first = stream.next().await.transpose()?;
    assert!(first.is_some());
    drop(stream);

    // Mid-scan error (unguarded division by zero when x = 0 survives `gate > 10`).
    let err_plan = native_alt
        .sql("SELECT id, 100 / x FROM fact WHERE gate > 10")
        .await?
        .create_physical_plan()
        .await?;
    let err = collect(err_plan, native_alt.task_ctx()).await;
    assert!(
        err.is_err(),
        "expected division-by-zero error to propagate cleanly"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_row_filter_fast_path_gate_zero_payload_columns() -> Result<()> {
    let dir = TempDir::new()?;
    let rg_rows = 256usize;
    let total = rg_rows * 8;
    let batch = RecordBatch::try_from_iter([
        (
            "a",
            Arc::new(Int32Array::from_iter_values(0..total as i32)) as _,
        ),
        (
            "b",
            Arc::new(Int32Array::from_iter_values(
                (0..total as i32).map(|v| v % 17),
            )) as _,
        ),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rg_rows))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("narrow.parquet"))?,
        batch.schema(),
        Some(props),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let native = adaptive_context(&dir, "t", "required", true, None).await?;
    let stock = adaptive_context(&dir, "t", "off", true, None).await?;

    // Single predicate column `b`, zero non-predicate output columns (`SELECT b` and `COUNT(*)`).
    for sql in [
        "SELECT b FROM t WHERE b % 17 = 3",
        "SELECT COUNT(*) FROM t WHERE b % 17 = 3",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(
            metric(plan.as_ref(), "adaptive_row_filter_rgs"),
            0,
            "fast-path gate must skip RowFilter when zero columns can be skipped: {sql}"
        );
        assert_eq!(
            metric(plan.as_ref(), "adaptive_fast_path_bulk_rgs"),
            8,
            "all 8 RGs must hit the fast-path metadata gate: {sql}"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_row_filter_converges_to_bulk_on_narrow_q6_and_row_filter_on_wide_selective()
-> Result<()> {
    // 1. Wide + highly selective scan (both static predicate and dynamic join filter):
    // 6 wide string payload columns + 0.25% selectivity -> RowFilter skips 99.75% of
    // payload decoding and bytes, so controller MUST converge to RowFilter.
    let wide_dir = TempDir::new()?;
    let dim_dir = TempDir::new()?;
    let wide_rg_rows = 4096usize;
    let wide_rgs = 20usize;
    let wide_total = wide_rg_rows * wide_rgs;
    let keys: Vec<i32> = (0..wide_total).map(|i| (i % 400) as i32).collect();
    let pad = "p".repeat(96);
    let make_str_col = |tag: &str| {
        Arc::new(StringArray::from_iter_values(
            (0..wide_total).map(|i| format!("{tag}-{i:07}-{pad}")),
        )) as _
    };
    let wide_batch = RecordBatch::try_from_iter([
        ("k", Arc::new(Int32Array::from(keys)) as _),
        ("p1", make_str_col("a")),
        ("p2", make_str_col("b")),
        ("p3", make_str_col("c")),
        ("p4", make_str_col("d")),
        ("p5", make_str_col("e")),
        ("p6", make_str_col("f")),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(wide_rg_rows))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(wide_dir.path().join("wide.parquet"))?,
        wide_batch.schema(),
        Some(props),
    )?;
    writer.write(&wide_batch)?;
    writer.close()?;

    let dim_batch = RecordBatch::try_from_iter([
        ("dk", Arc::new(Int32Array::from(vec![77i32])) as _),
        ("dlabel", Arc::new(StringArray::from(vec!["match"])) as _),
    ])?;
    let mut dwriter = ArrowWriter::try_new(
        File::create(dim_dir.path().join("dim.parquet"))?,
        dim_batch.schema(),
        None,
    )?;
    dwriter.write(&dim_batch)?;
    dwriter.close()?;

    // Use deterministic per-row mode costs so convergence assertions never
    // depend on wall-clock jitter under heavy parallel test/CPU load, while
    // also verifying default wall-clock Adaptive mode exact parity.
    let wide_det_cfg = AdaptiveRowFilterConfig {
        mode: AdaptiveRowFilterMode::Adaptive,
        probe_rgs_per_mode: 2,
        reprobe_interval: 0,
        test_mode_costs_ns_per_row: Some((10, 100)),
    };
    let wide_ctx =
        adaptive_context(&wide_dir, "wide", "required", true, Some(wide_det_cfg)).await?;
    wide_ctx
        .register_parquet(
            "dim",
            dim_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let wide_default_ctx =
        adaptive_context(&wide_dir, "wide", "required", true, None).await?;
    wide_default_ctx
        .register_parquet(
            "dim",
            dim_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let wide_stock = adaptive_context(&wide_dir, "wide", "off", true, None).await?;
    wide_stock
        .register_parquet(
            "dim",
            dim_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;

    // Static selective scan on wide table
    let wide_sql = "SELECT k, p1, p2, p3, p4, p5, p6 FROM wide WHERE k = 77";
    let expected = wide_stock.sql(wide_sql).await?.collect().await?;
    let plan = wide_ctx.sql(wide_sql).await?.create_physical_plan().await?;
    let actual = collect(Arc::clone(&plan), wide_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    let rf_rgs = metric(plan.as_ref(), "adaptive_row_filter_rgs");
    let bulk_rgs = metric(plan.as_ref(), "adaptive_bulk_decode_rgs");
    assert!(
        rf_rgs > bulk_rgs,
        "expected convergence to RowFilter on wide/selective scan (rf={rf_rgs}, bulk={bulk_rgs})"
    );
    assert!(metric(plan.as_ref(), "adaptive_mode_switches") >= 1);
    let actual_default = wide_default_ctx.sql(wide_sql).await?.collect().await?;
    assert_eq!(
        batches_to_sort_string(&actual_default),
        batches_to_sort_string(&expected)
    );

    // Dynamic join selective scan on wide table
    let join_sql = "SELECT w.k, w.p1, w.p2, w.p3, w.p4, w.p5, w.p6, d.dlabel FROM wide w JOIN dim d ON w.k = d.dk";
    let expected_join = wide_stock.sql(join_sql).await?.collect().await?;
    let join_plan = wide_ctx.sql(join_sql).await?.create_physical_plan().await?;
    let actual_join = collect(Arc::clone(&join_plan), wide_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_join),
        batches_to_sort_string(&expected_join)
    );
    let join_rf = metric(join_plan.as_ref(), "adaptive_row_filter_rgs");
    let join_bulk = metric(join_plan.as_ref(), "adaptive_bulk_decode_rgs");
    assert!(
        join_rf > join_bulk,
        "expected convergence to RowFilter on wide/selective dynamic join (rf={join_rf}, bulk={join_bulk})"
    );
    let actual_join_default = wide_default_ctx.sql(join_sql).await?.collect().await?;
    assert_eq!(
        batches_to_sort_string(&actual_join_default),
        batches_to_sort_string(&expected_join)
    );

    // 2. Narrow Q6-like scan: 3 predicate columns + 1 numeric payload column,
    // moderate uniform selectivity across every page -> single-phase BulkDecode +
    // BatchView beats 3-phase RowFilter, so controller converges to BulkDecode.
    let q6_dir = TempDir::new()?;
    let q6_rg_rows = 8192usize;
    let q6_rgs = 24usize;
    let q6_total = q6_rg_rows * q6_rgs;
    let mut shipdate = Vec::with_capacity(q6_total);
    let mut discount = Vec::with_capacity(q6_total);
    let mut quantity = Vec::with_capacity(q6_total);
    let mut price = Vec::with_capacity(q6_total);
    for i in 0..q6_total {
        shipdate.push(((i * 37) % 100) as i32);
        discount.push(((i * 19) % 10) as i32);
        quantity.push(((i * 13) % 50) as i32);
        price.push((1000 + (i % 5000)) as i64);
    }
    let q6_batch = RecordBatch::try_from_iter([
        ("shipdate", Arc::new(Int32Array::from(shipdate)) as _),
        ("discount", Arc::new(Int32Array::from(discount)) as _),
        ("quantity", Arc::new(Int32Array::from(quantity)) as _),
        ("price", Arc::new(Int64Array::from(price)) as _),
    ])?;
    let q6_props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(q6_rg_rows))
        .build();
    let mut q6_writer = ArrowWriter::try_new(
        File::create(q6_dir.path().join("q6.parquet"))?,
        q6_batch.schema(),
        Some(q6_props),
    )?;
    q6_writer.write(&q6_batch)?;
    q6_writer.close()?;

    let q6_det_cfg = AdaptiveRowFilterConfig {
        mode: AdaptiveRowFilterMode::Adaptive,
        probe_rgs_per_mode: 2,
        reprobe_interval: 0,
        test_mode_costs_ns_per_row: Some((100, 10)),
    };
    let q6_ctx =
        adaptive_context(&q6_dir, "q6", "required", true, Some(q6_det_cfg)).await?;
    let q6_default_ctx = adaptive_context(&q6_dir, "q6", "required", true, None).await?;
    let q6_stock = adaptive_context(&q6_dir, "q6", "off", true, None).await?;
    let q6_sql = "SELECT SUM(price * CAST(discount AS BIGINT)) \
                  FROM q6 \
                  WHERE shipdate >= 20 AND shipdate < 60 \
                    AND discount >= 3 AND discount <= 7 \
                    AND quantity < 25";
    let expected_q6 = q6_stock.sql(q6_sql).await?.collect().await?;
    let q6_plan = q6_ctx.sql(q6_sql).await?.create_physical_plan().await?;
    let actual_q6 = collect(Arc::clone(&q6_plan), q6_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_q6),
        batches_to_sort_string(&expected_q6)
    );
    let q6_rf = metric(q6_plan.as_ref(), "adaptive_row_filter_rgs");
    let q6_bulk = metric(q6_plan.as_ref(), "adaptive_bulk_decode_rgs");
    assert!(
        q6_bulk > q6_rf,
        "expected convergence to BulkDecode on narrow Q6-like scan (rf={q6_rf}, bulk={q6_bulk})"
    );
    assert!(metric(q6_plan.as_ref(), "adaptive_mode_switches") >= 1);
    let actual_q6_default = q6_default_ctx.sql(q6_sql).await?.collect().await?;
    assert_eq!(
        batches_to_sort_string(&actual_q6_default),
        batches_to_sort_string(&expected_q6)
    );

    Ok(())
}

#[tokio::test]
async fn adaptive_row_filter_per_file_fallible_stats_elision_preserves_guard_order()
-> Result<()> {
    // Regression test: per-file stats elision / constant folding can leave
    // two files with the SAME surviving candidate count (2), where file A has
    // 2 infallible candidates (`flag = 'yes'`, `k = 7`) and file B has a
    // guarded fallible candidate (`flag = 'yes'`, `100 / x > 3`). The per-RG
    // RowFilter ordering bandit must check infallibility per file and never
    // reuse file A's permutation on file B.
    let dir = TempDir::new()?;
    let n = 500usize;

    // File a.parquet: x is always 5 (so `100 / x > 3` is always true and elided),
    // k is mixed (half 7, half 8), flag is mixed.
    let a_batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values(0..n as i32)) as _,
        ),
        (
            "flag",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if i % 2 == 0 { "yes" } else { "no" }),
            )) as _,
        ),
        ("x", Arc::new(Int32Array::from(vec![5i32; n])) as _),
        (
            "k",
            Arc::new(Int32Array::from_iter_values(
                (0..n).map(|i| if i % 4 == 0 { 7 } else { 8 }),
            )) as _,
        ),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(250))
        .build();
    let mut writer_a = ArrowWriter::try_new(
        File::create(dir.path().join("a.parquet"))?,
        a_batch.schema(),
        Some(props.clone()),
    )?;
    writer_a.write(&a_batch)?;
    writer_a.close()?;

    // File b.parquet: k is always 7 (elided by RG stats), and x = 0 ONLY where
    // flag = 'no' (so running `100 / x > 3` before `flag = 'yes'` divides by zero).
    let b_batch = RecordBatch::try_from_iter([
        (
            "id",
            Arc::new(Int32Array::from_iter_values((n as i32)..(2 * n as i32))) as _,
        ),
        (
            "flag",
            Arc::new(StringArray::from_iter_values(
                (0..n).map(|i| if i % 2 == 0 { "yes" } else { "no" }),
            )) as _,
        ),
        (
            "x",
            Arc::new(Int32Array::from_iter_values(
                (0..n).map(|i| if i % 2 == 0 { 5 } else { 0 }),
            )) as _,
        ),
        ("k", Arc::new(Int32Array::from(vec![7i32; n])) as _),
    ])?;
    let mut writer_b = ArrowWriter::try_new(
        File::create(dir.path().join("b.parquet"))?,
        b_batch.schema(),
        Some(props),
    )?;
    writer_b.write(&b_batch)?;
    writer_b.close()?;

    let sql =
        "SELECT COUNT(*), SUM(id) FROM t WHERE flag = 'yes' AND 100 / x > 3 AND k = 7";

    let mut stock_cfg = SessionConfig::new().with_target_partitions(1);
    stock_cfg.options_mut().execution.parquet.pushdown_filters = true;
    stock_cfg.options_mut().execution.parquet.pruning = true;
    stock_cfg.options_mut().execution.collect_statistics = false;
    let stock = SessionContext::new_with_config(stock_cfg);
    stock
        .register_parquet(
            "t",
            dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    stock
        .sql("SET datafusion.execution.morsel_mode = 'off'")
        .await?;
    let expected = stock.sql(sql).await?.collect().await?;

    for mode in [
        AdaptiveRowFilterMode::Adaptive,
        AdaptiveRowFilterMode::ForceRowFilter,
        AdaptiveRowFilterMode::ForceBulk,
        AdaptiveRowFilterMode::AlternateForTest,
    ] {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(1)
            .with_extension(Arc::new(AdaptiveRowFilterConfig {
                mode,
                ..Default::default()
            }));
        cfg.options_mut().execution.parquet.pushdown_filters = true;
        cfg.options_mut().execution.parquet.pruning = true;
        cfg.options_mut().execution.collect_statistics = false;
        let native = SessionContext::new_with_config(cfg);
        native
            .register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        assert!(
            displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec")
        );
        let actual = collect(plan, native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "mode={mode:?}: per-file fallible stats elision must never divide by zero"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn radix_probe_compacted_sparse_batch_view_parity() -> Result<()> {
    // Regression test for `RadixProbeCursor` handling `Selection::All` after
    // `BatchView::into_reserved_for_retention` compacts a sparse `Selection::Mask`
    // (1% selectivity on a wide-payload fact table joined against a 20,000-row
    // radix-partitioned build table). Reachable under both `pushdown_filters=false`
    // and `pushdown_filters=true` (Mode B `BulkDecode`).
    let fact_dir = TempDir::new()?;
    let big_dir = TempDir::new()?;

    let rows_per_file = 16_384usize;
    let payload_pad = "x".repeat(110);
    for file_idx in 0..3usize {
        let base = (file_idx * rows_per_file) as i32;
        let ks: Vec<i32> = (0..rows_per_file as i32)
            .map(|i| (base + i) % 20_000)
            .collect();
        let gates: Vec<i32> = (0..rows_per_file as i32)
            .map(|i| (base + i) % 100)
            .collect();
        let payloads: Vec<String> = (0..rows_per_file as i32)
            .map(|i| format!("row-{:07}-{payload_pad}", base + i))
            .collect();
        let batch = RecordBatch::try_from_iter([
            ("k", Arc::new(Int32Array::from(ks)) as _),
            ("gate", Arc::new(Int32Array::from(gates)) as _),
            ("payload", Arc::new(StringArray::from(payloads)) as _),
        ])?;
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(8_192))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(fact_dir.path().join(format!("fact_{file_idx}.parquet")))?,
            batch.schema(),
            Some(props),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let big_rows = 20_000i32;
    let big_batch = RecordBatch::try_from_iter([
        (
            "bk",
            Arc::new(Int32Array::from_iter_values(0..big_rows)) as _,
        ),
        (
            "bval",
            Arc::new(Int32Array::from_iter_values((0..big_rows).map(|v| v * 7))) as _,
        ),
    ])?;
    let mut big_writer = ArrowWriter::try_new(
        File::create(big_dir.path().join("big.parquet"))?,
        big_batch.schema(),
        None,
    )?;
    big_writer.write(&big_batch)?;
    big_writer.close()?;

    let sql =
        "SELECT f.payload, b.bval FROM fact f JOIN big b ON f.k = b.bk WHERE f.gate = 3";

    let stock = adaptive_context(&fact_dir, "fact", "off", false, None).await?;
    stock
        .register_parquet(
            "big",
            big_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    let expected = stock.sql(sql).await?.collect().await?;

    for (pushdown, adaptive_cfg) in [
        (false, None),
        (
            true,
            Some(AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::ForceBulk,
                ..Default::default()
            }),
        ),
        (true, None),
    ] {
        let native =
            adaptive_context(&fact_dir, "fact", "required", pushdown, adaptive_cfg)
                .await?;
        native
            .register_parquet(
                "big",
                big_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        assert!(
            displayable(plan.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec")
        );
        let actual = collect(plan, native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "radix probe parity mismatch for pushdown={pushdown}"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_row_filter_fallible_trailing_guard_parity_across_all_modes()
-> Result<()> {
    // Regression test: when an infallible conjunct (`a < 10`) appears *after*
    // a fallible conjunct (`100 / b > 3`) and shares a column with an earlier
    // conjunct (`a > 1`), RowFilter grouping must NOT move `a < 10` ahead of
    // `100 / b > 3`. Confining the `b = 0` rows (where `a >= 10`) to a single
    // row group *after* the probe window verifies that ForceRowFilter,
    // ForceBulk, AlternateForTest, and Adaptive (committing either RowFilter
    // or BulkDecode) all agree deterministically on the exact same outcome.
    let dir = TempDir::new()?;
    let rg_rows = 200usize;
    let num_rgs = 16usize;
    let total = rg_rows * num_rgs;
    let mut ids = Vec::with_capacity(total);
    let mut a_vals = Vec::with_capacity(total);
    let mut b_vals = Vec::with_capacity(total);
    let mut p_vals = Vec::with_capacity(total);
    for rg in 0..num_rgs {
        for r in 0..rg_rows {
            let i = rg * rg_rows + r;
            ids.push(i as i32);
            let is_zero_row = rg == num_rgs - 1 && r < 20;
            let a = if is_zero_row {
                12
            } else {
                // Include a <= 1 (0 and 1) so row-group stats cannot elide `a > 1`.
                (r % 9) as i32
            };
            let b = if is_zero_row { 0 } else { 5 };
            a_vals.push(a);
            b_vals.push(b);
            p_vals.push(format!("payload-{i:06}"));
        }
    }
    let batch = RecordBatch::try_from_iter([
        ("id", Arc::new(Int32Array::from(ids)) as _),
        ("a", Arc::new(Int32Array::from(a_vals)) as _),
        ("b", Arc::new(Int32Array::from(b_vals)) as _),
        ("p", Arc::new(StringArray::from(p_vals)) as _),
    ])?;
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rg_rows))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("trailing_guard.parquet"))?,
        batch.schema(),
        Some(props),
    )?;
    writer.write(&batch)?;
    writer.close()?;

    let sql = "SELECT id, p FROM t WHERE a > 1 AND 100 / b > 3 AND a < 10";

    let configs = [
        (
            "ForceRowFilter",
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::ForceRowFilter,
                ..Default::default()
            },
        ),
        (
            "ForceBulk",
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::ForceBulk,
                ..Default::default()
            },
        ),
        (
            "AlternateForTest",
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::AlternateForTest,
                ..Default::default()
            },
        ),
        (
            "Adaptive(prefer RowFilter)",
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::Adaptive,
                probe_rgs_per_mode: 2,
                reprobe_interval: 0,
                test_mode_costs_ns_per_row: Some((10, 100)),
            },
        ),
        (
            "Adaptive(prefer BulkDecode)",
            AdaptiveRowFilterConfig {
                mode: AdaptiveRowFilterMode::Adaptive,
                probe_rgs_per_mode: 2,
                reprobe_interval: 0,
                test_mode_costs_ns_per_row: Some((100, 10)),
            },
        ),
        ("Adaptive(default)", AdaptiveRowFilterConfig::default()),
    ];

    let mut baseline_outcome: Option<std::result::Result<String, String>> = None;
    for (label, cfg) in configs {
        let ctx = adaptive_context(&dir, "t", "required", true, Some(cfg)).await?;
        let plan = ctx.sql(sql).await?.create_physical_plan().await?;
        let outcome = match collect(plan, ctx.task_ctx()).await {
            Ok(batches) => Ok(batches_to_sort_string(&batches)),
            Err(err) => Err(err.to_string()),
        };
        // Every mode must fail consistently with division by zero because
        // `a < 10` comes after `100 / b > 3` and is not moved ahead of it.
        assert!(
            matches!(&outcome, Err(msg) if msg.contains("Divide by zero")),
            "{label}: expected Divide by zero, got {outcome:?}"
        );
        match &baseline_outcome {
            None => baseline_outcome = Some(outcome),
            Some(expected) => assert_eq!(
                outcome.is_ok(),
                expected.is_ok(),
                "{label}: outcome kind diverged from baseline"
            ),
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn intra_rg_splitting_with_force_bulk_does_not_hang_and_matches_stock() -> Result<()>
{
    // Regression test: when intra-row-group splitting is enabled, split slices
    // install a RowFilter and hand Phase-2 I/O to `ready.submit_phase2` even
    // when `AdaptiveRowFilterMode::ForceBulk` is active (either user-configured
    // or chosen by the narrow-static-payload heuristic under default Adaptive
    // mode). `ParquetScan::start` must still spawn Phase-2 I/O lanes so split
    // scans never deadlock.
    let dir = split_fixture(1, 2, 2400, true)?;
    let split_cfg = ParquetSplitConfig {
        enabled: true,
        min_row_group_rows: 800,
        target_slice_rows: 300,
        ..Default::default()
    };
    let stock = split_context(&dir, "off", 4, true, true, None, None, None).await?;

    // 1. User-configured ForceBulk with intra-RG splitting and pushdown on.
    let sql_user_force_bulk = "SELECT id, payload FROM t WHERE score > 50";
    let expected_user = collect(
        stock
            .sql(sql_user_force_bulk)
            .await?
            .create_physical_plan()
            .await?,
        stock.task_ctx(),
    )
    .await?;
    let mut cfg_force = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(128);
    cfg_force.options_mut().execution.parquet.pushdown_filters = true;
    cfg_force.options_mut().execution.parquet.enable_page_index = true;
    cfg_force.options_mut().execution.collect_statistics = false;
    cfg_force.set_extension(Arc::new(split_cfg.clone()));
    cfg_force.set_extension(Arc::new(AdaptiveRowFilterConfig {
        mode: AdaptiveRowFilterMode::ForceBulk,
        ..Default::default()
    }));
    let native_force = SessionContext::new_with_config(cfg_force);
    native_force
        .register_parquet(
            "t",
            dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    native_force
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    let force_plan = native_force
        .sql(sql_user_force_bulk)
        .await?
        .create_physical_plan()
        .await?;
    assert!(
        displayable(force_plan.as_ref())
            .indent(false)
            .to_string()
            .contains("MorselExec")
    );
    let actual_user = timeout(
        Duration::from_secs(10),
        collect(force_plan, native_force.task_ctx()),
    )
    .await
    .expect("user ForceBulk + intra-RG split scan timed out")?;
    assert_eq!(
        batches_to_sort_string(&actual_user),
        batches_to_sort_string(&expected_user),
        "user ForceBulk + intra-RG split parity mismatch"
    );

    // 2. Default Adaptive mode where narrow-static-payload heuristic selects
    //    ForceBulk (`id` 8B + `payload` 8B in predicates vs `score` 4B payload).
    let sql_narrow_adaptive =
        "SELECT id, score, payload FROM t WHERE id > 100 AND payload > 500";
    let expected_narrow = collect(
        stock
            .sql(sql_narrow_adaptive)
            .await?
            .create_physical_plan()
            .await?,
        stock.task_ctx(),
    )
    .await?;
    let native_adaptive =
        split_context(&dir, "required", 4, true, true, Some(split_cfg), None, None)
            .await?;
    let narrow_plan = native_adaptive
        .sql(sql_narrow_adaptive)
        .await?
        .create_physical_plan()
        .await?;
    assert!(
        displayable(narrow_plan.as_ref())
            .indent(false)
            .to_string()
            .contains("MorselExec")
    );
    let actual_narrow = timeout(
        Duration::from_secs(10),
        collect(narrow_plan, native_adaptive.task_ctx()),
    )
    .await
    .expect("Adaptive narrow-static-payload + intra-RG split scan timed out")?;
    assert_eq!(
        batches_to_sort_string(&actual_narrow),
        batches_to_sort_string(&expected_narrow),
        "Adaptive narrow-static-payload + intra-RG split parity mismatch"
    );

    Ok(())
}

fn sum_metric_tree(plan: &dyn ExecutionPlan, name: &str) -> usize {
    let self_val = metric(plan, name);
    let children_val: usize = plan
        .children()
        .into_iter()
        .map(|child| sum_metric_tree(child.as_ref(), name))
        .sum();
    self_val + children_val
}

fn write_wide_like_dataset(
    dir: &TempDir,
    num_files: usize,
    rgs_per_file: usize,
    rows_per_rg: usize,
    num_payload_cols: usize,
    write_page_index: bool,
    match_every_rg: bool,
) -> Result<()> {
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::EnabledStatistics;

    let mut fields = Vec::with_capacity(num_payload_cols + 1);
    fields.push(Field::new("url", DataType::Utf8, false));
    for c in 0..num_payload_cols {
        fields.push(Field::new(format!("p{c}"), DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(fields));

    let mut builder = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false);
    if write_page_index {
        let page_rows = (rows_per_rg / 16).max(1);
        builder = builder
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_write_batch_size(page_rows)
            .set_data_page_row_count_limit(page_rows);
    } else {
        builder = builder.set_statistics_enabled(EnabledStatistics::Chunk);
    }
    let props = builder.build();

    for file_idx in 0..num_files {
        let total_rows = rgs_per_file * rows_per_rg;
        let mut urls = Vec::with_capacity(total_rows);
        for rg_idx in 0..rgs_per_file {
            let global_rg = file_idx * rgs_per_file + rg_idx;
            let rg_matches = match_every_rg || global_rg == 0 || global_rg == 13;
            for r in 0..rows_per_rg {
                if rg_matches && r == 3 {
                    urls.push(format!("https://www.google.com/search?q={global_rg}_{r}"));
                } else {
                    urls.push(format!("https://example.org/page/{global_rg}/{r}"));
                }
            }
        }
        let mut arrays: Vec<Arc<dyn Array>> = Vec::with_capacity(num_payload_cols + 1);
        arrays.push(Arc::new(StringArray::from(urls)));
        for c in 0..num_payload_cols {
            let vals: Vec<String> = (0..total_rows)
                .map(|i| format!("payload_col_{c:02}_f{file_idx:02}_r{i:06}_padding_0123456789abcdef"))
                .collect();
            arrays.push(Arc::new(StringArray::from(vals)));
        }
        let batch = RecordBatch::try_new(Arc::clone(&schema), arrays)?;
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("wide_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wide_projection_selective_row_filter_skips_bulk_probe_and_matches_stock_bytes()
-> Result<()> {
    // 32 columns (1 predicate `url` + 31 wide payload columns), 4 files × 6 RGs = 24 RGs
    // (> MIN_RGS_FOR_ADAPTIVE_PROBE = 12), without page indexes (matching ClickBench hits).
    // Only 2 of 24 RGs have a matching row for `url LIKE '%google%'`.
    let dir = TempDir::new()?;
    write_wide_like_dataset(&dir, 4, 6, 512, 31, false, false)?;

    let make_ctx = |mode: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config.options_mut().execution.parquet.enable_page_index = true;
            config.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("wide", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let sql = "SELECT * FROM wide WHERE url LIKE '%google%'";
    let stock_ctx = make_ctx("off").await?;
    let morsel_ctx = make_ctx("required").await?;

    let stock_plan = stock_ctx.sql(sql).await?.create_physical_plan().await?;
    let morsel_plan = morsel_ctx.sql(sql).await?.create_physical_plan().await?;
    assert!(
        displayable(morsel_plan.as_ref())
            .indent(false)
            .to_string()
            .contains("MorselExec")
    );

    let expected = collect(Arc::clone(&stock_plan), stock_ctx.task_ctx()).await?;
    let actual = collect(Arc::clone(&morsel_plan), morsel_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 2);

    let bulk_rgs = metric(morsel_plan.as_ref(), "adaptive_bulk_decode_rgs");
    let rf_rgs = metric(morsel_plan.as_ref(), "adaptive_row_filter_rgs");
    assert_eq!(
        bulk_rgs, 0,
        "wide 32-column selective scan must bypass BulkDecode probing (rf={rf_rgs}, bulk={bulk_rgs})"
    );
    assert_eq!(rf_rgs, 24);

    let stock_bytes = sum_metric_tree(stock_plan.as_ref(), "bytes_scanned");
    let morsel_bytes = sum_metric_tree(morsel_plan.as_ref(), "bytes_scanned");
    assert_eq!(
        morsel_bytes, stock_bytes,
        "expected morsel wide RowFilter bytes_scanned ({morsel_bytes}) to match stock ({stock_bytes})"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wide_non_pred_byte_ratio_skips_bulk_probe() -> Result<()> {
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::EnabledStatistics;

    // 5 columns: 1 narrow Int32 predicate column `k` + 4 large uncompressed String payload
    // columns (>90% of projected footer bytes), 4 files × 5 RGs = 20 RGs.
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("p0", DataType::Utf8, false),
        Field::new("p1", DataType::Utf8, false),
        Field::new("p2", DataType::Utf8, false),
        Field::new("p3", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(512))
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let pad = "a".repeat(120);
    for file_idx in 0..4usize {
        let total = 5 * 512;
        let ks: Vec<i32> = (0..total)
            .map(|i| {
                // Only RG 0 row 10 satisfies k % 1000 == 7.
                if file_idx == 0 && i == 10 {
                    7
                } else {
                    (i * 10) % 1000
                }
            })
            .collect();
        let make_col = |c: usize| -> Arc<dyn Array> {
            Arc::new(StringArray::from(
                (0..total)
                    .map(|i| format!("c{c}_{file_idx}_{i:05}_{pad}"))
                    .collect::<Vec<_>>(),
            ))
        };
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(ks)),
                make_col(0),
                make_col(1),
                make_col(2),
                make_col(3),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("ratio_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let sql = "SELECT k, p0, p1, p2, p3 FROM wide_ratio WHERE k % 1000 = 7";
    let make_ctx = |mode: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("wide_ratio", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock_ctx = make_ctx("off").await?;
    let morsel_ctx = make_ctx("required").await?;
    let stock_plan = stock_ctx.sql(sql).await?.create_physical_plan().await?;
    let morsel_plan = morsel_ctx.sql(sql).await?.create_physical_plan().await?;
    let expected = collect(Arc::clone(&stock_plan), stock_ctx.task_ctx()).await?;
    let actual = collect(Arc::clone(&morsel_plan), morsel_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    assert_eq!(actual.iter().map(RecordBatch::num_rows).sum::<usize>(), 1);
    assert_eq!(
        metric(morsel_plan.as_ref(), "adaptive_bulk_decode_rgs"),
        0,
        "high non-predicate byte ratio (>90%) across >=4 non-predicate cols must skip BulkDecode probe"
    );
    assert_eq!(
        sum_metric_tree(morsel_plan.as_ref(), "bytes_scanned"),
        sum_metric_tree(stock_plan.as_ref(), "bytes_scanned")
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn buffered_row_filter_loads_offset_index_for_like_page_skipping() -> Result<()> {
    // 32 columns, 2 files × 2 RGs × 1024 rows/RG (16 pages of 64 rows per RG), WITH page indexes.
    // Every RG has 1 matching row in page 0 (`url LIKE '%google%'`), so without offset indexes
    // Phase 2 must fetch all 16 pages of all 31 payload columns; with offset indexes loaded,
    // Phase 2 skips 15/16 of every payload column chunk.
    let dir = TempDir::new()?;
    write_wide_like_dataset(&dir, 2, 2, 1024, 31, true, true)?;

    let run = |mode: &str, enable_page_index: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config.options_mut().execution.parquet.enable_page_index = enable_page_index;
            config.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(config);
            ctx.sql("SET datafusion.runtime.metadata_cache_limit = '0'")
                .await?;
            ctx.register_parquet("wide_pi", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx
                .sql("SELECT * FROM wide_pi WHERE url LIKE '%google%'")
                .await?
                .create_physical_plan()
                .await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let bulk = metric(plan.as_ref(), "adaptive_bulk_decode_rgs");
            Ok::<_, datafusion::error::DataFusionError>((batches, bytes, bulk))
        }
    };

    let (expected, stock_bytes, _) = run("off", true).await?;
    let (actual_no_pi, bytes_no_pi, bulk_no_pi) = run("required", false).await?;
    let (actual_pi, bytes_pi, bulk_pi) = run("required", true).await?;

    assert_eq!(
        batches_to_sort_string(&actual_no_pi),
        batches_to_sort_string(&expected)
    );
    assert_eq!(
        batches_to_sort_string(&actual_pi),
        batches_to_sort_string(&expected)
    );
    assert_eq!(
        actual_pi.iter().map(RecordBatch::num_rows).sum::<usize>(),
        4
    );
    assert_eq!(bulk_no_pi, 0);
    assert_eq!(bulk_pi, 0);
    assert!(
        bytes_pi < bytes_no_pi / 2,
        "expected offset-index loading for buffered LIKE RowFilter to skip unmatched payload pages: with_pi={bytes_pi}, without_pi={bytes_no_pi}, stock={stock_bytes}"
    );
    assert!(
        bytes_pi <= stock_bytes,
        "expected morsel with offset index ({bytes_pi}) <= stock ({stock_bytes})"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn topn_dynamic_threshold_prunes_parquet_row_groups_and_reduces_bytes() -> Result<()>
{
    // 16 row groups in a single Parquet file with disjoint `ts` ranges and a wide
    // `payload` column. With dynamic TopN threshold pushdown enabled vs disabled,
    // enabling dynamic pushdown must prune most row groups and dramatically reduce
    // `bytes_scanned` while matching stock DataFusion.
    let dir = TempDir::new()?;
    let rows_per_rg = 256usize;
    let num_rgs = 16usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("topn_rgs.parquet"))?,
        Arc::clone(&schema),
        Some(props),
    )?;
    // Write row groups in shuffled order so row-group reordering + dynamic pruning
    // both get exercised deterministically.
    let rg_order = [10, 4, 15, 0, 8, 2, 13, 6, 1, 11, 7, 14, 3, 9, 5, 12];
    for rg in rg_order {
        let base_ts = (rg as i64) * 10_000;
        let ts: Vec<i64> = (0..rows_per_rg)
            .map(|r| base_ts + (r as i64) * 10)
            .collect();
        let ids: Vec<i32> = (0..rows_per_rg)
            .map(|r| (rg * rows_per_rg + r) as i32)
            .collect();
        let payloads: Vec<String> = (0..rows_per_rg)
            .map(|r| format!("rg{rg:02}_row{r:04}_{}", "x".repeat(256)))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ts)),
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(payloads)),
            ],
        )?;
        writer.write(&batch)?;
        writer.flush()?;
    }
    writer.close()?;
    assert_eq!(rg_order.len(), num_rgs);

    let run = |mode: &str, enable_topk_dyn: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(256)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config
                .options_mut()
                .optimizer
                .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx
                .sql("SELECT ts, id, payload FROM t ORDER BY ts ASC LIMIT 5")
                .await?
                .create_physical_plan()
                .await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let dyn_pruned =
                sum_metric_tree(plan.as_ref(), "row_groups_pruned_dynamic_filter");
            Ok::<_, datafusion::error::DataFusionError>((batches, bytes, dyn_pruned))
        }
    };

    let (expected, _stock_bytes, _) = run("off", true).await?;
    let (actual_disabled, bytes_disabled, dyn_pruned_disabled) =
        run("required", false).await?;
    let (actual_enabled, bytes_enabled, dyn_pruned_enabled) =
        run("required", true).await?;

    assert_eq!(
        batches_to_sort_string(&actual_disabled),
        batches_to_sort_string(&expected)
    );
    assert_eq!(
        batches_to_sort_string(&actual_enabled),
        batches_to_sort_string(&expected)
    );
    assert_eq!(dyn_pruned_disabled, 0);
    assert!(
        dyn_pruned_enabled >= 10,
        "expected dynamic TopN pushdown to prune >= 10/16 row groups, got {dyn_pruned_enabled}"
    );
    assert!(
        bytes_enabled * 2 < bytes_disabled,
        "expected dynamic TopN pushdown to cut bytes_scanned by >2x: enabled={bytes_enabled}, disabled={bytes_disabled}"
    );

    // Also verify pruning-only mode (`pushdown_filters = false`, PlainBufferedReaders)
    // and DESC direction prune row groups dynamically and cut bytes_scanned.
    let run_plain = |mode: &str, enable_topk_dyn: bool, sql: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        let sql = sql.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(2)
                .with_batch_size(256)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = false;
            config
                .options_mut()
                .optimizer
                .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let dyn_pruned =
                sum_metric_tree(plan.as_ref(), "row_groups_pruned_dynamic_filter");
            Ok::<_, datafusion::error::DataFusionError>((batches, bytes, dyn_pruned))
        }
    };

    let desc_sql = "SELECT ts, id, payload FROM t ORDER BY ts DESC LIMIT 5";
    let (expected_desc, _, _) = run_plain("off", true, desc_sql).await?;
    let (plain_disabled, plain_bytes_off, _) =
        run_plain("required", false, desc_sql).await?;
    let (plain_enabled, plain_bytes_on, plain_dyn_pruned) =
        run_plain("required", true, desc_sql).await?;
    assert_eq!(
        batches_to_sort_string(&plain_disabled),
        batches_to_sort_string(&expected_desc)
    );
    assert_eq!(
        batches_to_sort_string(&plain_enabled),
        batches_to_sort_string(&expected_desc)
    );
    assert!(
        plain_dyn_pruned >= 10,
        "expected PlainBufferedReaders dynamic DESC TopN pruning >= 10/16 RGs, got {plain_dyn_pruned}"
    );
    assert!(
        plain_bytes_on * 2 < plain_bytes_off,
        "expected PlainBufferedReaders dynamic DESC TopN to cut bytes_scanned by >2x: on={plain_bytes_on}, off={plain_bytes_off}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn topn_dynamic_threshold_multi_file_filter_projection_and_wide_payload()
-> Result<()> {
    // 8 files x 2 RGs = 16 RGs, wide payload (12 columns), static predicate +
    // pass-through Projection renaming/reordering the leading sort key.
    let dir = TempDir::new()?;
    let rows_per_rg = 256usize;
    let mut fields = vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ];
    for c in 0..10 {
        fields.push(Field::new(format!("wide_{c}"), DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(fields));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();

    // Write 8 files in non-monotonic timestamp order so file reordering +
    // row-group pruning + RowFilter Phase-2 skipping all fire together.
    let file_bases = [60_000i64, 20_000, 70_000, 0, 50_000, 10_000, 40_000, 30_000];
    for (file_idx, base) in file_bases.iter().enumerate() {
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("part_{file_idx:02}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        for rg in [1usize, 0] {
            let rg_base = *base + (rg as i64) * 5_000;
            let ts: Vec<i64> =
                (0..rows_per_rg).map(|r| rg_base + (r as i64) * 5).collect();
            let ids: Vec<i32> = (0..rows_per_rg)
                .map(|r| ((file_idx * 2 + rg) * rows_per_rg + r) as i32)
                .collect();
            let tags: Vec<&str> = (0..rows_per_rg)
                .map(|r| if r % 4 == 0 { "match_me" } else { "skip" })
                .collect();
            let mut cols: Vec<Arc<dyn Array>> = vec![
                Arc::new(Int64Array::from(ts)),
                Arc::new(Int32Array::from(ids)),
                Arc::new(StringArray::from(tags)),
            ];
            for c in 0..10 {
                let vals: Vec<String> = (0..rows_per_rg)
                    .map(|r| format!("f{file_idx}_rg{rg}_c{c}_r{r}_{}", "w".repeat(96)))
                    .collect();
                cols.push(Arc::new(StringArray::from(vals)));
            }
            let batch = RecordBatch::try_new(Arc::clone(&schema), cols)?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    let sql = "SELECT wide_0, wide_9, id, ts AS event_ts \
               FROM wide_topn \
               WHERE tag LIKE '%match%' \
               ORDER BY event_ts ASC, id ASC \
               LIMIT 5";

    let run = |mode: &str, enable_topk_dyn: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_batch_size(256)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config
                .options_mut()
                .optimizer
                .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("wide_topn", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx.sql(sql).await?.create_physical_plan().await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let pushed = sum_metric_tree(plan.as_ref(), "topn_dynamic_filters_pushed");
            let claimed = sum_metric_tree(plan.as_ref(), "parquet_morsels_claimed");
            let files_pruned = plan.metrics().map_or(0, |m| {
                m.iter()
                    .filter_map(|metric| match metric.value() {
                        MetricValue::PruningMetrics {
                            name,
                            pruning_metrics,
                        } if name == "files_ranges_pruned_statistics" => {
                            Some(pruning_metrics.pruned())
                        }
                        _ => None,
                    })
                    .sum()
            });
            let rgs_pruned =
                sum_metric_tree(plan.as_ref(), "row_groups_pruned_dynamic_filter")
                    + plan.metrics().map_or(0, |m| {
                        m.iter()
                            .filter_map(|metric| match metric.value() {
                                MetricValue::PruningMetrics {
                                    name,
                                    pruning_metrics,
                                } if name == "row_groups_pruned_statistics" => {
                                    Some(pruning_metrics.pruned())
                                }
                                _ => None,
                            })
                            .sum()
                    });
            Ok::<_, datafusion::error::DataFusionError>((
                batches,
                bytes,
                pushed,
                claimed,
                files_pruned,
                rgs_pruned,
            ))
        }
    };

    let (expected, _, _, _, _, _) = run("off", true).await?;
    let (actual_off, bytes_off, pushed_off, claimed_off, _, _) =
        run("required", false).await?;
    let (actual_on, bytes_on, pushed_on, claimed_on, files_pruned_on, rgs_pruned_on) =
        run("required", true).await?;

    assert_eq!(
        batches_to_sort_string(&actual_off),
        batches_to_sort_string(&expected)
    );
    assert_eq!(
        batches_to_sort_string(&actual_on),
        batches_to_sort_string(&expected)
    );
    assert_eq!(pushed_off, 0);
    assert_eq!(pushed_on, 1);
    assert_eq!(claimed_off, 16);
    assert!(
        claimed_on <= 4,
        "expected <= 4/16 row groups claimed with dynamic TopN pushdown (files_pruned={files_pruned_on}, rgs_pruned={rgs_pruned_on}), got claimed={claimed_on}"
    );
    assert!(
        files_pruned_on > 0 || rgs_pruned_on >= 8,
        "expected file-level or row-group pruning to fire: files_pruned={files_pruned_on}, rgs_pruned={rgs_pruned_on}"
    );
    assert!(
        bytes_on * 2 < bytes_off,
        "expected dynamic TopN pushdown through Filter+Projection to cut bytes_scanned by >2x: on={bytes_on}, off={bytes_off}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn topn_dynamic_threshold_all_directions_nulls_ties_offset_and_limit_zero()
-> Result<()> {
    // Multi-file, multi-RG dataset engineered to exercise every SQL corner case:
    // - All-NULL row groups, non-NULL row groups, and mixed-NULL row groups
    // - Heavy ties on the leading key `k` spanning multiple row groups, broken
    //   strictly by secondary key `tie` (testing non-strict `<=` / `>=`!)
    // - String (`Utf8`) and Float64 (with `NaN` + NULL) leading sort keys
    // - `ASC` / `DESC`, `NULLS FIRST` / `NULLS LAST`, `OFFSET`, `LIMIT 0`, and
    //   0-match filtered scans (verifying SeedGate never deadlocks!)
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new("tie", DataType::Int32, false),
        Field::new("s", DataType::Utf8, true),
        Field::new("f", DataType::Float64, true),
        Field::new("id", DataType::Int32, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(64))
        .build();

    struct EdgeRgSpec<'a> {
        file_idx: usize,
        ks: Vec<Option<i32>>,
        ties: Vec<i32>,
        ss: Vec<Option<&'a str>>,
        fs: Vec<Option<f64>>,
    }

    let mut next_id = 0i32;
    let rg_specs = vec![
        // RG 0: large values (k = 100..163)
        EdgeRgSpec {
            file_idx: 0,
            ks: (0..64).map(|i| Some(100 + i)).collect(),
            ties: (0..64).map(|i| 500 - i).collect(),
            ss: (0..64)
                .map(|i| Some(if i % 2 == 0 { "zzz" } else { "yyy" }))
                .collect(),
            fs: (0..64).map(|i| Some(100.0 + i as f64)).collect(),
        },
        // RG 1: all NULL `k` and `s`, with small `tie` values (0..63) and
        // finite + NULL `f` (no NaNs here so NaNs live in lower-max RGs below).
        EdgeRgSpec {
            file_idx: 0,
            ks: vec![None; 64],
            ties: (0..64).map(|i| 200 + i).collect(),
            ss: vec![None; 64],
            fs: (0..64)
                .map(|i| {
                    if i % 8 == 0 {
                        None
                    } else {
                        Some(50.0 + i as f64)
                    }
                })
                .collect(),
        },
        // RG 2: boundary tie cluster k = 10 with HIGH tie values (1000..1063)
        // and finite `f` mixed with one +NaN and one -NaN.
        EdgeRgSpec {
            file_idx: 1,
            ks: vec![Some(10); 64],
            ties: (0..64).map(|i| 1000 + i).collect(),
            ss: vec![Some("bbb"); 64],
            fs: (0..64)
                .map(|i| match i {
                    0 => Some(f64::NAN),
                    1 => Some(-f64::NAN),
                    _ => Some(10.0 + (i % 5) as f64),
                })
                .collect(),
        },
        // RG 3: boundary tie cluster k = 10 with LOW tie values (0..63) —
        // MUST NOT be pruned or dropped by strict `< 10` on multi-key sort!
        // Also mixes +NaN and -NaN into low finite floats [1.0..7.3] so
        // Parquet min/max statistics would wrongfully prune it on float DESC/ASC.
        EdgeRgSpec {
            file_idx: 1,
            ks: vec![Some(10); 64],
            ties: (0..64).collect(),
            ss: vec![Some("bbb"); 64],
            fs: (0..64)
                .map(|i| match i {
                    2 => Some(f64::NAN),
                    3 => Some(-f64::NAN),
                    _ => Some(1.0 + i as f64 * 0.1),
                })
                .collect(),
        },
        // RG 4: smallest non-null k = 5..8 + mixed NULLs with VERY LOW tie,
        // mixing finite [-50..13] with +NaN and -NaN.
        EdgeRgSpec {
            file_idx: 2,
            ks: (0..64)
                .map(|i| if i < 4 { None } else { Some(5 + (i % 6)) })
                .collect(),
            ties: (0..64).map(|i| 10 + i).collect(),
            ss: (0..64)
                .map(|i| if i < 4 { None } else { Some("aaa") })
                .collect(),
            fs: (0..64)
                .map(|i| match i {
                    5 => Some(f64::NAN),
                    6 => Some(-f64::NAN),
                    _ => Some(-50.0 + i as f64),
                })
                .collect(),
        },
        // RG 5: another tie cluster k = 163 (max) with LOW tie values for DESC,
        // and high finite `f` [437..500] with NO NaNs so DESC opens it first!
        EdgeRgSpec {
            file_idx: 2,
            ks: vec![Some(163); 64],
            ties: (0..64).collect(),
            ss: vec![Some("zzz"); 64],
            fs: (0..64).map(|i| Some(500.0 - i as f64)).collect(),
        },
    ];

    for file_idx in 0..3 {
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("edges_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        for spec in &rg_specs {
            if spec.file_idx != file_idx {
                continue;
            }
            let ids: Vec<i32> = (0..spec.ks.len())
                .map(|_| {
                    let id = next_id;
                    next_id += 1;
                    id
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(spec.ks.clone())),
                    Arc::new(Int32Array::from(spec.ties.clone())),
                    Arc::new(StringArray::from(spec.ss.clone())),
                    Arc::new(Float64Array::from(spec.fs.clone())),
                    Arc::new(Int32Array::from(ids)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    let queries = [
        // Multi-key tie-breaking across all 4 direction/NULL modes (deterministic!)
        "SELECT k, tie, id FROM edges ORDER BY k ASC NULLS FIRST, tie ASC, id ASC LIMIT 12",
        "SELECT k, tie, id FROM edges ORDER BY k ASC NULLS LAST, tie ASC, id ASC LIMIT 12",
        "SELECT k, tie, id FROM edges ORDER BY k DESC NULLS FIRST, tie ASC, id ASC LIMIT 12",
        "SELECT k, tie, id FROM edges ORDER BY k DESC NULLS LAST, tie ASC, id ASC LIMIT 12",
        // Boundary ties on k=10 with OFFSET spanning into the tie cluster!
        "SELECT k, tie, id FROM edges ORDER BY k ASC NULLS LAST, tie ASC, id ASC LIMIT 10 OFFSET 60",
        "SELECT k, tie, id FROM edges ORDER BY k ASC NULLS FIRST, tie ASC, id ASC LIMIT 10 OFFSET 62",
        "SELECT k, tie, id FROM edges ORDER BY k DESC NULLS LAST, tie ASC, id ASC LIMIT 10 OFFSET 60",
        "SELECT k, tie, id FROM edges ORDER BY k DESC NULLS FIRST, tie DESC, id ASC LIMIT 8 OFFSET 5",
        // Single-key queries (compare sort key column only since non-key ties are unconstrained)
        "SELECT k FROM edges ORDER BY k ASC NULLS FIRST LIMIT 5",
        "SELECT k FROM edges ORDER BY k ASC NULLS LAST LIMIT 5",
        "SELECT k FROM edges ORDER BY k DESC NULLS FIRST LIMIT 5",
        "SELECT k FROM edges ORDER BY k DESC NULLS LAST LIMIT 5",
        // Single-key OFFSET past all NULLs
        "SELECT k FROM edges ORDER BY k ASC NULLS FIRST LIMIT 5 OFFSET 66",
        // String sort keys (multi-key + single-key + NULLS)
        "SELECT s, tie, id FROM edges ORDER BY s ASC NULLS LAST, tie ASC, id ASC LIMIT 10 OFFSET 60",
        "SELECT s, tie, id FROM edges ORDER BY s DESC NULLS FIRST, tie ASC, id ASC LIMIT 10",
        "SELECT s FROM edges ORDER BY s ASC NULLS FIRST LIMIT 5",
        // Float64 with mixed finite + (+NaN / -NaN) + NULLs across row groups
        "SELECT f, id FROM edges ORDER BY f ASC NULLS LAST, id ASC LIMIT 10",
        "SELECT f, id FROM edges ORDER BY f ASC NULLS FIRST, id ASC LIMIT 10",
        "SELECT f, id FROM edges ORDER BY f DESC NULLS LAST, id ASC LIMIT 10",
        "SELECT f, id FROM edges ORDER BY f DESC NULLS FIRST, id ASC LIMIT 10",
        "SELECT f FROM edges ORDER BY f DESC NULLS LAST LIMIT 5",
        "SELECT f FROM edges ORDER BY f ASC NULLS LAST LIMIT 5",
        // LIMIT 0
        "SELECT k, tie, id FROM edges ORDER BY k ASC LIMIT 0",
        // Empty filtered scan (SeedGate must release cleanly without deadlock)
        "SELECT k, tie, id FROM edges WHERE id < 0 ORDER BY k ASC LIMIT 5",
    ];

    for pushdown_filters in [true, false] {
        let make_ctx = |mode: &str, enable_topk_dyn: bool| {
            let dir_path = dir.path().to_str().unwrap().to_owned();
            let mode = mode.to_owned();
            async move {
                let mut config = SessionConfig::new()
                    .with_target_partitions(4)
                    .with_batch_size(32)
                    .with_repartition_file_scans(false);
                config.options_mut().execution.parquet.pushdown_filters =
                    pushdown_filters;
                config.options_mut().execution.parquet.reorder_filters = pushdown_filters;
                config
                    .options_mut()
                    .optimizer
                    .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
                let ctx = SessionContext::new_with_config(config);
                ctx.register_parquet("edges", &dir_path, ParquetReadOptions::default())
                    .await?;
                ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                    .await?;
                Ok::<_, datafusion::error::DataFusionError>(ctx)
            }
        };

        // Disable TopK dynamic filter on the stock oracle so float DESC + mixed
        // NaN rows are never dropped by stock Parquet min/max pruning either.
        let stock_ctx = make_ctx("off", false).await?;
        let morsel_no_dyn_ctx = make_ctx("required", false).await?;
        let morsel_ctx = make_ctx("required", true).await?;

        for sql in queries {
            let expected = stock_ctx.sql(sql).await?.collect().await?;
            let no_dyn = morsel_no_dyn_ctx.sql(sql).await?.collect().await?;
            let actual = morsel_ctx.sql(sql).await?.collect().await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "stock parity mismatch (pushdown_filters={pushdown_filters}) on SQL: {sql}"
            );
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&no_dyn),
                "morsel no-dyn parity mismatch (pushdown_filters={pushdown_filters}) on SQL: {sql}"
            );
            let exp_rows: usize = expected.iter().map(RecordBatch::num_rows).sum();
            let act_rows: usize = actual.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(
                act_rows, exp_rows,
                "row count mismatch (pushdown_filters={pushdown_filters}) on SQL: {sql}"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn topn_dynamic_threshold_concurrent_plan_reuse_and_early_cancellation()
-> Result<()> {
    let dir = TempDir::new()?;
    let rows_per_rg = 256usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();
    for file_idx in 0..4 {
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("reuse_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        for rg in 0..4 {
            let base = ((3 - file_idx) * 4 + (3 - rg)) as i64 * 1000;
            let ts: Vec<i64> = (0..rows_per_rg).map(|r| base + r as i64).collect();
            let ids: Vec<i32> = (0..rows_per_rg)
                .map(|r| ((file_idx * 4 + rg) * rows_per_rg + r) as i32)
                .collect();
            let payloads: Vec<String> = (0..rows_per_rg)
                .map(|r| format!("p_{file_idx}_{rg}_{r}_{}", "a".repeat(64)))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(Int32Array::from(ids)),
                    Arc::new(StringArray::from(payloads)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    let sql =
        "SELECT ts, id, payload FROM reuse ORDER BY ts ASC, id ASC LIMIT 7 OFFSET 3";
    let make_ctx = |mode: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_batch_size(128)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("reuse", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock_ctx = make_ctx("off").await?;
    let morsel_ctx = make_ctx("required").await?;
    let expected = stock_ctx.sql(sql).await?.collect().await?;
    let expected_str = batches_to_sort_string(&expected);

    // Build ONE immutable `MorselExec` plan and reuse it across:
    // 1) early cancellation (dropping the stream before consuming),
    // 2) 8 concurrent executions running simultaneously, and
    // 3) a final sequential execution.
    let shared_plan = morsel_ctx.sql(sql).await?.create_physical_plan().await?;

    // Early cancellation: create stream and drop immediately without draining.
    {
        let stream = execute_stream(Arc::clone(&shared_plan), morsel_ctx.task_ctx())?;
        drop(stream);
    }
    // Early cancellation: poll once (or briefly yield) then drop.
    {
        let mut stream = execute_stream(Arc::clone(&shared_plan), morsel_ctx.task_ctx())?;
        let _ = timeout(Duration::from_millis(2), stream.next()).await;
        drop(stream);
    }

    // 8 concurrent runs of the exact same `Arc<dyn ExecutionPlan>`.
    let mut handles = Vec::with_capacity(8);
    for _ in 0..8 {
        let plan = Arc::clone(&shared_plan);
        let task_ctx = morsel_ctx.task_ctx();
        handles.push(datafusion_common_runtime::SpawnedTask::spawn(async move {
            collect(plan, task_ctx).await
        }));
    }
    for handle in handles {
        let batches = handle.await.unwrap()?;
        assert_eq!(batches_to_sort_string(&batches), expected_str);
    }

    // Final sequential verification on the same plan.
    let final_batches = collect(Arc::clone(&shared_plan), morsel_ctx.task_ctx()).await?;
    assert_eq!(batches_to_sort_string(&final_batches), expected_str);
    assert!(sum_metric_tree(shared_plan.as_ref(), "topn_dynamic_filters_pushed") >= 1);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn topn_dynamic_threshold_with_intra_rg_splitting_does_not_deadlock() -> Result<()>
{
    // Regression test for seed-gate + SplitBudget frontier deadlock:
    // A seed lane must never wait on the TopN seed gate while holding an active
    // split row group's `FrontierGuard` or split buffer budget, otherwise the
    // second seed lane blocks forever in `SplitBudget::acquire_frontier`.
    let dir = wide_six_col_split_fixture(2, 2, 4800)?;
    let sql = "SELECT * FROM t WHERE a > 990 ORDER BY id DESC LIMIT 100";

    for pushdown_filters in [true, false] {
        let make_ctx = |mode: &str, with_split: bool| {
            let dir_path = dir.path().to_str().unwrap().to_owned();
            let mode = mode.to_owned();
            async move {
                let mut config = SessionConfig::new()
                    .with_target_partitions(8)
                    .with_repartition_file_scans(false);
                config.options_mut().execution.parquet.pushdown_filters =
                    pushdown_filters;
                config.options_mut().execution.parquet.reorder_filters = pushdown_filters;
                config.options_mut().execution.parquet.enable_page_index = true;
                if with_split {
                    config = config.with_extension(Arc::new(ParquetSplitConfig {
                        enabled: true,
                        min_row_group_rows: 800,
                        target_slice_rows: 300,
                        split_buffer_cap_bytes: 16 << 10,
                        ..Default::default()
                    }));
                }
                let ctx = SessionContext::new_with_config(config);
                ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                    .await?;
                ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                    .await?;
                Ok::<_, datafusion::error::DataFusionError>(ctx)
            }
        };

        let stock_ctx = make_ctx("off", false).await?;
        let morsel_ctx = make_ctx("required", true).await?;

        let expected = stock_ctx.sql(sql).await?.collect().await?;
        let actual = timeout(Duration::from_secs(10), async {
            morsel_ctx.sql(sql).await?.collect().await
        })
        .await
        .unwrap_or_else(|_| {
            panic!(
                "TopN dynamic threshold + intra-RG splitting deadlocked (pushdown_filters={pushdown_filters})"
            )
        })?;

        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "parity mismatch with intra-RG splitting (pushdown_filters={pushdown_filters})"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn topn_dynamic_threshold_lexicographic_multikey_pruning_and_partial_prefix()
-> Result<()> {
    // 16 row groups where every row ties on leading key `flag = 0` while
    // secondary key `ts` spans disjoint ranges per RG, plus nullable/float/tie
    // columns for partial-prefix and mixed-NULL lexicographic verification.
    let dir = TempDir::new()?;
    let rows_per_rg = 256usize;
    let schema = Arc::new(Schema::new(vec![
        Field::new("flag", DataType::Int16, true),
        Field::new("ts", DataType::Int64, true),
        Field::new("id", DataType::Int32, false),
        Field::new("f", DataType::Float64, true),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("lex_prefix.parquet"))?,
        Arc::clone(&schema),
        Some(props),
    )?;
    let rg_order = [10usize, 4, 15, 0, 8, 2, 13, 6, 1, 11, 7, 14, 3, 9, 5, 12];
    for rg in rg_order {
        let base_ts = (rg as i64) * 10_000;
        let flags: Vec<Option<i16>> = (0..rows_per_rg).map(|_| Some(0)).collect();
        // Keep a boundary tie cluster across RG 0 and RG 1 (`ts = 0`) for
        // partial-prefix tie-breaking, and disjoint `ts` on RGs 2..15.
        let ts: Vec<Option<i64>> = (0..rows_per_rg)
            .map(|r| {
                if rg <= 1 && r < 4 {
                    Some(0)
                } else {
                    Some(base_ts + (r as i64) * 10)
                }
            })
            .collect();
        let ids: Vec<i32> = (0..rows_per_rg)
            .map(|r| (rg * rows_per_rg + r) as i32)
            .collect();
        // Mix +NaN / -NaN into low-finite RG 2 and high finite values on RG 15.
        let fs: Vec<Option<f64>> = (0..rows_per_rg)
            .map(|r| {
                if rg == 2 && r == 0 {
                    Some(f64::NAN)
                } else if rg == 2 && r == 1 {
                    Some(-f64::NAN)
                } else {
                    Some((rg as f64) * 100.0 + r as f64)
                }
            })
            .collect();
        let payloads: Vec<String> = (0..rows_per_rg)
            .map(|r| format!("rg{rg:02}_r{r:04}_{}", "p".repeat(128)))
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(arrow::array::Int16Array::from(flags)),
                Arc::new(Int64Array::from(ts)),
                Arc::new(Int32Array::from(ids)),
                Arc::new(Float64Array::from(fs)),
                Arc::new(StringArray::from(payloads)),
            ],
        )?;
        writer.write(&batch)?;
        writer.flush()?;
    }
    writer.close()?;

    let run = |mode: &str, enable_topk_dyn: bool, pushdown: bool, sql: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        let sql = sql.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(2)
                .with_batch_size(256)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = pushdown;
            config.options_mut().execution.parquet.reorder_filters = pushdown;
            config
                .options_mut()
                .optimizer
                .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("lex", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let dyn_pruned =
                sum_metric_tree(plan.as_ref(), "row_groups_pruned_dynamic_filter");
            Ok::<_, datafusion::error::DataFusionError>((batches, bytes, dyn_pruned))
        }
    };

    // 1. All rows tie on leading key `flag = 0`, secondary key `ts` (ASC & DESC)
    //    must prune >= 10/16 row groups and cut bytes_scanned > 2x.
    for sql in [
        "SELECT flag, ts, id, payload FROM lex ORDER BY flag ASC, ts ASC, id ASC LIMIT 5",
        "SELECT flag, ts, id, payload FROM lex ORDER BY flag ASC, ts DESC, id DESC LIMIT 5",
    ] {
        let (expected, _, _) = run("off", false, true, sql).await?;
        let (off_batches, bytes_off, pruned_off) =
            run("required", false, true, sql).await?;
        let (on_batches, bytes_on, pruned_on) = run("required", true, true, sql).await?;
        assert_eq!(
            batches_to_sort_string(&off_batches),
            batches_to_sort_string(&expected)
        );
        assert_eq!(
            batches_to_sort_string(&on_batches),
            batches_to_sort_string(&expected)
        );
        assert_eq!(pruned_off, 0);
        assert!(
            pruned_on >= 10,
            "expected lexicographic multi-key prefix to prune >= 10/16 RGs on `{sql}`, got {pruned_on}"
        );
        assert!(
            bytes_on * 2 < bytes_off,
            "expected lexicographic multi-key prefix to cut bytes_scanned >2x on `{sql}`: on={bytes_on}, off={bytes_off}"
        );
    }

    // 2. Partial prefix with unmapped trailing expression (`id + 1 DESC`) and
    //    float secondary key (`f DESC` / `f ASC` with mixed +NaN/-NaN) must
    //    preserve exact parity with no-dynamic-filter oracle.
    let parity_queries = [
        "SELECT flag, ts, id FROM lex ORDER BY flag ASC, ts ASC, id + 1 DESC LIMIT 6",
        "SELECT flag, f, id FROM lex ORDER BY flag ASC, f DESC, id ASC LIMIT 6",
        "SELECT flag, f, id FROM lex ORDER BY flag ASC, f ASC, id ASC LIMIT 6",
    ];
    for pushdown in [true, false] {
        for sql in parity_queries {
            let (expected, _, _) = run("off", false, pushdown, sql).await?;
            let (no_dyn, _, _) = run("required", false, pushdown, sql).await?;
            let (actual, _, _) = run("required", true, pushdown, sql).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "stock parity mismatch (pushdown={pushdown}) on `{sql}`"
            );
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&no_dyn),
                "morsel no-dyn parity mismatch (pushdown={pushdown}) on `{sql}`"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn topn_dynamic_threshold_single_file_overlapping_rgs_keeps_row_filter_conjunct()
-> Result<()> {
    // Regression test: `conjunct_is_always_true` must NOT elide a live
    // `DynamicFilterPhysicalExpr` from `RowFilter` when a single file opens
    // before the TopN threshold is established.
    //
    // 16 overlapping row groups in ONE file: every RG has `min(ts) = 0` so
    // row-group min/max pruning cannot prune any RG, while RGs 1..15 only have
    // `tag = 'hit_google'` on high `ts >= 1000` rows. Retaining the live TopN
    // conjunct in `RowFilter` lets RGs 1..15 drop to 0 rows before Phase-2.
    let dir = TempDir::new()?;
    let rows_per_rg = 256usize;
    let num_rgs = 16usize;
    let mut fields = vec![
        Field::new("ts", DataType::Int64, false),
        Field::new("id", DataType::Int32, false),
        Field::new("tag", DataType::Utf8, false),
    ];
    for c in 0..8 {
        fields.push(Field::new(format!("payload_{c}"), DataType::Utf8, false));
    }
    let schema = Arc::new(Schema::new(fields));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(rows_per_rg))
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(dir.path().join("single_overlap.parquet"))?,
        Arc::clone(&schema),
        Some(props),
    )?;
    for rg in 0..num_rgs {
        let ts: Vec<i64> = (0..rows_per_rg)
            .map(|r| {
                if rg == 0 && r < 10 {
                    r as i64
                } else if r == 0 {
                    // Overlap min(ts) = 0 across all RGs so RG stats can't prune.
                    0
                } else {
                    1000 + (rg as i64) * 1000 + r as i64
                }
            })
            .collect();
        let ids: Vec<i32> = (0..rows_per_rg)
            .map(|r| (rg * rows_per_rg + r) as i32)
            .collect();
        let tags: Vec<&str> = (0..rows_per_rg)
            .map(|r| {
                if (rg == 0 && r < 10) || (rg > 0 && (10..20).contains(&r)) {
                    "hit_google"
                } else {
                    "miss"
                }
            })
            .collect();
        let mut cols: Vec<Arc<dyn Array>> = vec![
            Arc::new(Int64Array::from(ts)),
            Arc::new(Int32Array::from(ids)),
            Arc::new(StringArray::from(tags)),
        ];
        for c in 0..8 {
            let vals: Vec<String> = (0..rows_per_rg)
                .map(|r| format!("rg{rg:02}_c{c}_r{r:03}_{}", "p".repeat(128)))
                .collect();
            cols.push(Arc::new(StringArray::from(vals)));
        }
        let batch = RecordBatch::try_new(Arc::clone(&schema), cols)?;
        writer.write(&batch)?;
        writer.flush()?;
    }
    writer.close()?;

    let run = |mode: &str, enable_topk_dyn: bool, sql: &str| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        let sql = sql.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(1)
                .with_batch_size(256)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config
                .options_mut()
                .optimizer
                .enable_topk_dynamic_filter_pushdown = enable_topk_dyn;
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("overlap", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            let plan = ctx.sql(&sql).await?.create_physical_plan().await?;
            let batches = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let bytes = sum_metric_tree(plan.as_ref(), "bytes_scanned");
            let rf_preds = sum_metric_tree(plan.as_ref(), "row_filter_predicates");
            let rows_pruned = sum_metric_tree(plan.as_ref(), "pushdown_rows_pruned");
            Ok::<_, datafusion::error::DataFusionError>((
                batches,
                bytes,
                rf_preds,
                rows_pruned,
            ))
        }
    };

    // Case 1: static LIKE + TopN dynamic conjunct on a single overlapping file.
    let sql_like =
        "SELECT * FROM overlap WHERE tag LIKE '%google%' ORDER BY ts ASC LIMIT 5";
    let (expected_like, _, _, _) = run("off", true, sql_like).await?;
    let (off_like, bytes_off_like, rf_off_like, _) =
        run("required", false, sql_like).await?;
    let (on_like, bytes_on_like, rf_on_like, _) = run("required", true, sql_like).await?;
    assert_eq!(
        batches_to_sort_string(&off_like),
        batches_to_sort_string(&expected_like)
    );
    assert_eq!(
        batches_to_sort_string(&on_like),
        batches_to_sort_string(&expected_like)
    );
    assert_eq!(rf_off_like, 1);
    assert_eq!(
        rf_on_like, 2,
        "single-file overlapping scan must retain both static and dynamic TopN conjuncts in RowFilter"
    );
    assert!(
        bytes_on_like * 2 < bytes_off_like,
        "retaining TopN conjunct in single-file RowFilter must skip Phase-2 payload fetches: on={bytes_on_like}, off={bytes_off_like}"
    );

    // Case 2: dynamic TopN conjunct ONLY (no static WHERE) on a single overlapping file.
    // RG 0 sets `ts < 5`; RGs 1..4 each have one `ts = 0` row so RowFilter prunes
    // their 255 high-ts rows (1020 rows total) until five `ts = 0` rows tighten
    // the threshold to `ts < 0`, after which RowGroupPruner prunes RGs 5..15.
    let sql_nofilter = "SELECT * FROM overlap ORDER BY ts ASC LIMIT 5";
    let (expected_nf, _, _, _) = run("off", true, sql_nofilter).await?;
    let (on_nf, bytes_on_nf, rf_on_nf, pruned_on_nf) =
        run("required", true, sql_nofilter).await?;
    let (_, bytes_off_nf, _, _) = run("required", false, sql_nofilter).await?;
    assert_eq!(
        batches_to_sort_string(&on_nf),
        batches_to_sort_string(&expected_nf)
    );
    assert_eq!(
        rf_on_nf, 1,
        "single-file TopN scan without static WHERE must retain the live dynamic TopN conjunct in RowFilter"
    );
    assert!(
        pruned_on_nf >= 4 * (rows_per_rg - 2),
        "expected RowFilter to prune high-ts rows on overlapping RGs, got pushdown_rows_pruned={pruned_on_nf}"
    );
    assert!(
        bytes_on_nf * 2 < bytes_off_nf,
        "expected dynamic RowFilter + RG pruning to cut bytes_scanned >2x on overlapping single file: on={bytes_on_nf}, off={bytes_off_nf}"
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn parquet_exact_metadata_statistics_folding() -> Result<()> {
    use arrow::array::{Date32Array, Float64Array, UInt16Array};
    use datafusion::execution::SessionStateBuilder;
    use datafusion::morsel::MorselQueryPlanner;
    use parquet::file::properties::EnabledStatistics;
    use std::num::NonZeroUsize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("nullable_i", DataType::Int32, true),
        Field::new("all_null", DataType::Int32, true),
        Field::new("event_date_u16", DataType::UInt16, false),
        Field::new("d32", DataType::Date32, true),
        Field::new("short_str", DataType::Utf8, true),
        Field::new("long_str", DataType::Utf8, true),
        Field::new("f_nan", DataType::Float64, true),
    ]));

    let make_batches = || -> Result<Vec<RecordBatch>> {
        let b1 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![10, 20, 30, 40])),
                Arc::new(Int32Array::from(vec![Some(5), None, Some(-3), Some(12)])),
                Arc::new(Int32Array::from(vec![None, None, None, None])),
                Arc::new(UInt16Array::from(vec![15888, 15890, 15900, 15895])),
                Arc::new(Date32Array::from(vec![
                    Some(15888),
                    None,
                    Some(15900),
                    Some(15895),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("beta"),
                    None,
                    Some("alpha"),
                    Some("gamma"),
                ])),
                Arc::new(StringArray::from(vec![
                    Some("prefix_aaaa_0001"),
                    Some("prefix_bbbb_0002"),
                    Some("prefix_cccc_0003"),
                    Some("prefix_dddd_0004"),
                ])),
                Arc::new(Float64Array::from(vec![
                    Some(1.0),
                    Some(f64::NAN),
                    None,
                    Some(2.5),
                ])),
            ],
        )?;
        let b2 = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(vec![50, 60, 70])),
                Arc::new(Int32Array::from(vec![Some(99), Some(0), None])),
                Arc::new(Int32Array::from(vec![None, None, None])),
                Arc::new(UInt16Array::from(vec![15917, 15905, 15889])),
                Arc::new(Date32Array::from(vec![Some(15917), Some(15905), None])),
                Arc::new(StringArray::from(vec![Some("omega"), Some("delta"), None])),
                Arc::new(StringArray::from(vec![
                    Some("prefix_xxxx_9997"),
                    Some("prefix_yyyy_9998"),
                    Some("prefix_zzzz_9999"),
                ])),
                Arc::new(Float64Array::from(vec![Some(-4.0), Some(3.0), Some(0.5)])),
            ],
        )?;
        Ok(vec![b1, b2])
    };
    let batches = make_batches()?;

    // 1. Exact statistics directory (2 files, 2 RGs).
    let exact_dir = TempDir::new()?;
    for (idx, b) in batches.iter().enumerate() {
        let f = File::create(exact_dir.path().join(format!("part_{idx}.parquet")))?;
        let mut w = ArrowWriter::try_new(f, Arc::clone(&schema), None)?;
        w.write(b)?;
        w.close()?;
    }

    // 2. Empty Parquet file (0 rows).
    let empty_file_dir = TempDir::new()?;
    {
        let f = File::create(empty_file_dir.path().join("empty.parquet"))?;
        let mut w = ArrowWriter::try_new(f, Arc::clone(&schema), None)?;
        w.write(&RecordBatch::new_empty(Arc::clone(&schema)))?;
        w.close()?;
    }

    // 3. Disabled column statistics (EnabledStatistics::None): footer num_rows is
    //    still exact for COUNT(*), while column min/max/null_count are absent.
    let no_stats_dir = TempDir::new()?;
    for (idx, b) in batches.iter().enumerate() {
        let f = File::create(no_stats_dir.path().join(format!("part_{idx}.parquet")))?;
        let props = WriterProperties::builder()
            .set_statistics_enabled(EnabledStatistics::None)
            .build();
        let mut w = ArrowWriter::try_new(f, Arc::clone(&schema), Some(props))?;
        w.write(b)?;
        w.close()?;
    }

    // 4. Truncated string statistics (min_is_exact = false, max_is_exact = false).
    let trunc_dir = TempDir::new()?;
    for (idx, b) in batches.iter().enumerate() {
        let f = File::create(trunc_dir.path().join(format!("part_{idx}.parquet")))?;
        let props = WriterProperties::builder()
            .set_statistics_truncate_length(Some(4))
            .build();
        let mut w = ArrowWriter::try_new(f, Arc::clone(&schema), Some(props))?;
        w.write(b)?;
        w.close()?;
    }

    let exact_path = exact_dir.path().to_str().unwrap().to_owned();
    let empty_path = empty_file_dir.path().to_str().unwrap().to_owned();
    let no_stats_path = no_stats_dir.path().to_str().unwrap().to_owned();
    let trunc_path = trunc_dir.path().to_str().unwrap().to_owned();
    let make_ctx = |mode: &'static str, collect_stats: bool| {
        let exact_path = exact_path.clone();
        let empty_path = empty_path.clone();
        let no_stats_path = no_stats_path.clone();
        let trunc_path = trunc_path.clone();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(4);
            cfg.options_mut().execution.collect_statistics = collect_stats;
            cfg.options_mut().execution.parquet.pushdown_filters = true;
            let ctx = if mode == "off" {
                SessionContext::new_with_config(cfg)
            } else {
                let state = SessionStateBuilder::new_with_default_features()
                    .with_config(cfg)
                    .with_query_planner(Arc::new(MorselQueryPlanner::new(
                        NonZeroUsize::new(4).unwrap(),
                    )))
                    .build();
                let c = SessionContext::new_with_state(state);
                c.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                    .await?;
                c
            };
            ctx.register_parquet("exact_t", &exact_path, ParquetReadOptions::default())
                .await?;
            ctx.register_parquet("empty_t", &empty_path, ParquetReadOptions::default())
                .await?;
            ctx.register_parquet(
                "no_stats_t",
                &no_stats_path,
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_parquet("trunc_t", &trunc_path, ParquetReadOptions::default())
                .await?;
            // View matching ClickBench's `hits` EventDate CAST(CAST(u16 AS Int32) AS Date32).
            ctx.sql(
                "CREATE VIEW hits_view AS \
                 SELECT id, nullable_i, CAST(CAST(event_date_u16 AS INT) AS DATE) AS event_date \
                 FROM exact_t",
            )
            .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock = make_ctx("off", true).await?;
    let stock_no_collect = make_ctx("off", false).await?;
    let native = make_ctx("required", true).await?;
    let native_no_collect = make_ctx("required", false).await?;

    // A. Queries that MUST fold to `MetadataValues` with 0 RGs claimed and exact parity.
    for sql in [
        "SELECT COUNT(*) FROM exact_t",
        "SELECT COUNT(id), COUNT(nullable_i), COUNT(all_null), COUNT(f_nan) FROM exact_t",
        "SELECT MIN(id), MAX(id), MIN(nullable_i), MAX(nullable_i), MIN(d32), MAX(d32), MIN(short_str), MAX(short_str) FROM exact_t",
        "SELECT MIN(event_date), MAX(event_date) FROM hits_view",
        "SELECT COUNT(*), COUNT(nullable_i), MIN(id), MAX(id) FROM exact_t",
        "SELECT COUNT(*) + 10 AS n10 FROM exact_t",
        "SELECT COUNT(*) FROM exact_t HAVING COUNT(*) > 5",
        "SELECT COUNT(*) FROM exact_t HAVING COUNT(*) > 1000",
        "SELECT COUNT(*) FROM no_stats_t",
        "SELECT COUNT(*), COUNT(id), COUNT(nullable_i), MIN(id), MAX(id), MIN(d32), MAX(short_str) FROM empty_t",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("MetadataValues["),
            "expected MetadataValues folding for `{sql}`, got:\n{display}"
        );
        let (actual, concurrent) = tokio::try_join!(
            collect(Arc::clone(&plan), native.task_ctx()),
            collect(Arc::clone(&plan), native.task_ctx()),
        )?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "parity mismatch for `{sql}`"
        );
        if let (Some(a), Some(e)) = (actual.first(), expected.first()) {
            let a_types: Vec<_> = a
                .schema()
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect();
            let e_types: Vec<_> = e
                .schema()
                .fields()
                .iter()
                .map(|f| (f.name().clone(), f.data_type().clone()))
                .collect();
            assert_eq!(a_types, e_types, "schema name/type mismatch for `{sql}`");
        }
        assert_eq!(actual, concurrent, "concurrent mismatch for `{sql}`");
        assert_eq!(
            metric(plan.as_ref(), "parquet_morsels_claimed"),
            0,
            "metadata-folded query must claim 0 RGs: `{sql}`"
        );
        assert_eq!(
            metric(plan.as_ref(), "bytes_scanned"),
            0,
            "metadata-folded query must scan 0 bytes: `{sql}`"
        );
    }

    // B. Queries with inexact/absent stats, all-NULL MIN/MAX, NaN float MIN/MAX,
    //    or WHERE filters MUST fall back cleanly to full native Parquet scan (still
    //    strictly `MorselExec:` in `morsel_mode = required`!) with exact parity.
    for sql in [
        "SELECT COUNT(nullable_i) FROM no_stats_t",
        "SELECT MIN(id), MAX(id) FROM no_stats_t",
        "SELECT MIN(long_str), MAX(long_str) FROM trunc_t",
        "SELECT MIN(all_null), MAX(all_null) FROM exact_t",
        "SELECT COUNT(*), MIN(id), MAX(id) FROM exact_t WHERE id > 20",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("NativeParquet["),
            "expected NativeParquet fallback for `{sql}`, got:\n{display}"
        );
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(actual, expected, "parity mismatch for fallback `{sql}`");
        assert!(
            metric(plan.as_ref(), "parquet_morsels_claimed") > 0,
            "expected > 0 RGs claimed on native scan fallback `{sql}`"
        );
    }

    // Floating-point MIN/MAX with NaN must fall back to full native scan
    // (Parquet min/max stats exclude NaN) and match the true scan answer.
    {
        let sql = "SELECT MIN(f_nan), MAX(f_nan) FROM exact_t";
        let expected = stock_no_collect.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("NativeParquet["),
            "expected NativeParquet fallback for float MIN/MAX, got:\n{display}"
        );
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(actual, expected, "NaN float MIN/MAX scan mismatch");
        assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 0);
    }

    // C. When `collect_statistics = false`, unfiltered COUNT(*) and MIN/MAX fall
    //    back to full native scan without folding.
    for sql in [
        "SELECT COUNT(*) FROM exact_t",
        "SELECT MIN(id), MAX(id) FROM exact_t",
    ] {
        let expected = stock_no_collect.sql(sql).await?.collect().await?;
        let plan = native_no_collect
            .sql(sql)
            .await?
            .create_physical_plan()
            .await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("NativeParquet["),
            "expected NativeParquet when collect_statistics=false for `{sql}`, got:\n{display}"
        );
        let actual = collect(Arc::clone(&plan), native_no_collect.task_ctx()).await?;
        assert_eq!(actual, expected);
        assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 0);
    }

    Ok(())
}

/// Custom `TableProvider` whose logical `TableProvider::schema()` differs in
/// nullability from the physical `DataSourceExec` schema returned by `scan`.
#[derive(Debug)]
struct NullabilityMismatchProvider {
    logical_schema: Arc<Schema>,
    physical_schema: Arc<Schema>,
    dir: std::path::PathBuf,
    files: Vec<datafusion::datasource::listing::PartitionedFile>,
}

#[async_trait::async_trait]
impl datafusion::catalog::TableProvider for NullabilityMismatchProvider {
    fn schema(&self) -> Arc<Schema> {
        Arc::clone(&self.logical_schema)
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        datafusion::logical_expr::TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&datafusion::prelude::Expr],
    ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
        Ok(vec![
            datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
            filters.len()
        ])
    }

    async fn scan(
        &self,
        _state: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        _filters: &[datafusion::prelude::Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::execution::object_store::ObjectStoreUrl;

        let source = Arc::new(ParquetSource::new(Arc::clone(&self.physical_schema)));
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
        let _ = &self.dir;
        Ok(DataSourceExec::from_data_source(config))
    }
}

#[tokio::test]
async fn strict_nullability_scan_schema_lowers_natively() -> Result<()> {
    use datafusion::datasource::listing::PartitionedFile;

    let dir = TempDir::new()?;
    let physical_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("payload", DataType::Utf8, false),
    ]));
    let logical_nullable_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, true),
        Field::new("payload", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&physical_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4])),
            Arc::new(StringArray::from(vec!["a", "b", "c", "d"])),
        ],
    )?;
    let path = dir.path().join("strict.parquet");
    let mut writer = ArrowWriter::try_new(File::create(&path)?, batch.schema(), None)?;
    writer.write(&batch)?;
    writer.close()?;
    let size = std::fs::metadata(&path)?.len();
    let pfile = PartitionedFile::new(path.to_string_lossy().to_string(), size);

    // 1. Non-nullable physical scan schema against nullable logical TableScan schema
    //    must lower cleanly under `morsel_mode = 'required'` and preserve exact
    //    non-nullable output schema downstream (matching `morsel_mode = 'off'`).
    let make_ctx = |mode: &str, logical: Arc<Schema>, physical: Arc<Schema>| {
        let mut config = SessionConfig::new().with_target_partitions(2);
        config.options_mut().execution.parquet.pushdown_filters = true;
        config.options_mut().execution.collect_statistics = false;
        let ctx = SessionContext::new_with_config(config);
        let provider = Arc::new(NullabilityMismatchProvider {
            logical_schema: logical,
            physical_schema: physical,
            dir: dir.path().to_path_buf(),
            files: vec![pfile.clone()],
        });
        ctx.register_table("strict_t", provider).unwrap();
        let mode = mode.to_string();
        async move {
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock = make_ctx(
        "off",
        Arc::clone(&logical_nullable_schema),
        Arc::clone(&physical_schema),
    )
    .await?;
    let native = make_ctx(
        "required",
        Arc::clone(&logical_nullable_schema),
        Arc::clone(&physical_schema),
    )
    .await?;

    for sql in [
        "SELECT id, payload FROM strict_t ORDER BY id",
        "SELECT payload FROM strict_t WHERE id >= 2 ORDER BY id",
        "SELECT COUNT(*) FROM strict_t WHERE id > 1",
    ] {
        let expected_plan = stock.sql(sql).await?.create_physical_plan().await?;
        let actual_plan = native.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(actual_plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("NativeParquet["),
            "expected native Parquet lowering for `{sql}`, got:\n{display}"
        );
        assert_eq!(
            actual_plan.schema(),
            expected_plan.schema(),
            "output nullability/schema must match stock for `{sql}`"
        );
        let expected = collect(expected_plan, stock.task_ctx()).await?;
        let actual = collect(actual_plan, native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "result mismatch for `{sql}`"
        );
    }

    // 2. Conversely, a MORE nullable physical schema against a non-nullable logical
    //    schema MUST NOT be accepted as nullability-compatible.
    let looser_native = make_ctx(
        "required",
        Arc::clone(&physical_schema),
        Arc::clone(&logical_nullable_schema),
    )
    .await?;
    let err = looser_native
        .sql("SELECT id, payload FROM strict_t")
        .await?
        .create_physical_plan()
        .await
        .expect_err("looser physical nullability must be rejected");
    assert!(
        err.to_string().contains("scan schema"),
        "unexpected error: {err}"
    );

    Ok(())
}

/// Per-file `PhysicalExprAdapterFactory` used by `MockEvolutionSource` to
/// rewrite references to `default_score` (when missing from a legacy file's
/// physical schema) into a persisted default literal `100i32`, delegating all
/// other columns to `DefaultPhysicalExprAdapterFactory`.
#[derive(Debug)]
struct MockEvolutionExprAdapterFactory {
    default_score: i32,
}

#[derive(Debug)]
struct MockEvolutionExprAdapter {
    default_adapter: Arc<dyn datafusion_physical_expr_adapter::PhysicalExprAdapter>,
    physical_schema: Arc<Schema>,
    default_score: i32,
}

impl datafusion_physical_expr_adapter::PhysicalExprAdapterFactory
    for MockEvolutionExprAdapterFactory
{
    fn create(
        &self,
        logical_file_schema: Arc<Schema>,
        physical_file_schema: Arc<Schema>,
    ) -> Result<Arc<dyn datafusion_physical_expr_adapter::PhysicalExprAdapter>> {
        let default_adapter =
            datafusion_physical_expr_adapter::DefaultPhysicalExprAdapterFactory
                .create(logical_file_schema, Arc::clone(&physical_file_schema))?;
        Ok(Arc::new(MockEvolutionExprAdapter {
            default_adapter,
            physical_schema: physical_file_schema,
            default_score: self.default_score,
        }))
    }
}

impl datafusion_physical_expr_adapter::PhysicalExprAdapter for MockEvolutionExprAdapter {
    fn rewrite(
        &self,
        expr: Arc<dyn datafusion::physical_plan::PhysicalExpr>,
    ) -> Result<Arc<dyn datafusion::physical_plan::PhysicalExpr>> {
        use datafusion::common::ScalarValue;
        use datafusion::common::tree_node::{Transformed, TreeNode};
        use datafusion::physical_expr::expressions::{Column, Literal};

        let missing_score = self
            .physical_schema
            .field_with_name("default_score")
            .is_err();
        let expr =
            if missing_score {
                expr.transform_up(|node| {
                    if let Some(col) = node.downcast_ref::<Column>()
                        && col.name() == "default_score"
                    {
                        return Ok(Transformed::yes(Arc::new(Literal::new(
                            ScalarValue::Int32(Some(self.default_score)),
                        )) as _));
                    }
                    Ok(Transformed::no(node))
                })?
                .data
            } else {
                expr
            };
        self.default_adapter.rewrite(expr)
    }
}

/// Post-decode column completion helper: for legacy files missing `default_tag`,
/// replaces the null-filled `default_tag` column (if projected in `batch`) with
/// the persisted default string value.
fn complete_legacy_default_tag(
    batch: RecordBatch,
    default_tag: &str,
) -> Result<RecordBatch> {
    let schema = batch.schema();
    let Some(idx) = schema
        .fields()
        .iter()
        .position(|f| f.name() == "default_tag")
    else {
        return Ok(batch);
    };
    let mut cols = batch.columns().to_vec();
    cols[idx] = Arc::new(StringArray::from(vec![default_tag; batch.num_rows()]));
    Ok(RecordBatch::try_new(schema, cols)?)
}

#[derive(Debug)]
struct MockEvolutionMorsel {
    inner: Box<dyn datafusion_datasource::morsel::Morsel>,
    is_legacy: bool,
    default_tag: Arc<str>,
}

impl datafusion_datasource::morsel::Morsel for MockEvolutionMorsel {
    fn into_stream(
        self: Box<Self>,
    ) -> futures::stream::BoxStream<'static, Result<RecordBatch>> {
        let Self {
            inner,
            is_legacy,
            default_tag,
        } = *self;
        let stream = inner.into_stream();
        if !is_legacy {
            return stream;
        }
        stream
            .map(move |batch| {
                let batch = batch?;
                complete_legacy_default_tag(batch, default_tag.as_ref())
            })
            .boxed()
    }

    fn buffered_bytes_estimate(&self) -> usize {
        self.inner.buffered_bytes_estimate()
    }
}

#[derive(Debug)]
struct MockEvolutionPlanner {
    inner: Box<dyn datafusion_datasource::morsel::MorselPlanner>,
    is_legacy: bool,
    default_tag: Arc<str>,
}

impl datafusion_datasource::morsel::MorselPlanner for MockEvolutionPlanner {
    fn plan(
        self: Box<Self>,
    ) -> Result<Option<datafusion_datasource::morsel::MorselPlan>> {
        let Self {
            inner,
            is_legacy,
            default_tag,
        } = *self;
        let Some(mut step) = inner.plan()? else {
            return Ok(None);
        };
        let morsels = step
            .take_morsels()
            .into_iter()
            .map(|m| {
                Box::new(MockEvolutionMorsel {
                    inner: m,
                    is_legacy,
                    default_tag: Arc::clone(&default_tag),
                }) as Box<dyn datafusion_datasource::morsel::Morsel>
            })
            .collect();
        let ready = step
            .take_ready_planners()
            .into_iter()
            .map(|p| {
                Box::new(MockEvolutionPlanner {
                    inner: p,
                    is_legacy,
                    default_tag: Arc::clone(&default_tag),
                })
                    as Box<dyn datafusion_datasource::morsel::MorselPlanner>
            })
            .collect();
        let mut out = datafusion_datasource::morsel::MorselPlan::new()
            .with_morsels(morsels)
            .with_planners(ready);
        if let Some(pending) = step.take_pending_planner() {
            let tag = Arc::clone(&default_tag);
            out = out.with_pending_planner(async move {
                let next = pending.await?;
                Ok(Box::new(MockEvolutionPlanner {
                    inner: next,
                    is_legacy,
                    default_tag: tag,
                })
                    as Box<dyn datafusion_datasource::morsel::MorselPlanner>)
            });
        }
        Ok(Some(out))
    }

    fn buffered_bytes_estimate(&self) -> usize {
        self.inner.buffered_bytes_estimate()
    }
}

#[derive(Debug)]
struct MockEvolutionMorselizer {
    inner: Box<dyn datafusion_datasource::morsel::Morselizer>,
    legacy_paths: Arc<HashSet<String>>,
    default_tag: Arc<str>,
}

impl datafusion_datasource::morsel::Morselizer for MockEvolutionMorselizer {
    fn plan_file(
        &self,
        file: datafusion::datasource::listing::PartitionedFile,
    ) -> Result<Box<dyn datafusion_datasource::morsel::MorselPlanner>> {
        let is_legacy = self
            .legacy_paths
            .contains(file.object_meta.location.as_ref());
        let inner = self.inner.plan_file(file)?;
        Ok(Box::new(MockEvolutionPlanner {
            inner,
            is_legacy,
            default_tag: Arc::clone(&self.default_tag),
        }))
    }
}

/// Mock Parquet-wrapping `FileSource` mirroring DEN's `EvolutionSource`:
/// - Exposes its inner `ParquetSource` via `inner_parquet_source()`.
/// - Implements `create_buffered_morselizer()` by attaching a per-file
///   `PhysicalExprAdapterFactory` (`default_score`) and wrapping the inner
///   buffered `ParquetMorselizer` with post-decode column completion
///   (`default_tag`).
/// - Pushes predicates on non-post-decode columns into the inner `ParquetSource`
///   for RowFilter/PageIndex/MinMax pruning while optionally returning
///   `PushedDown::No` for all filters (keeping the residual `Operator::Filter`).
#[derive(Clone, Debug)]
struct MockEvolutionSource {
    inner: datafusion::datasource::physical_plan::ParquetSource,
    legacy_paths: Arc<HashSet<String>>,
    default_score: i32,
    default_tag: Arc<str>,
    always_return_pushed_no: bool,
    buffered_morselizer_calls: Arc<std::sync::atomic::AtomicUsize>,
}

impl MockEvolutionSource {
    fn rewrap(
        &self,
        inner: datafusion::datasource::physical_plan::ParquetSource,
    ) -> Arc<dyn datafusion::datasource::physical_plan::FileSource> {
        Arc::new(Self {
            inner,
            legacy_paths: Arc::clone(&self.legacy_paths),
            default_score: self.default_score,
            default_tag: Arc::clone(&self.default_tag),
            always_return_pushed_no: self.always_return_pushed_no,
            buffered_morselizer_calls: Arc::clone(&self.buffered_morselizer_calls),
        })
    }
}

impl datafusion::datasource::physical_plan::FileSource for MockEvolutionSource {
    fn create_file_opener(
        &self,
        args: &datafusion::datasource::physical_plan::FileSourceArgs,
        partition: usize,
    ) -> Result<Arc<dyn datafusion_datasource::file_stream::FileOpener>> {
        self.inner.create_file_opener(args, partition)
    }

    fn create_morselizer(
        &self,
        args: &datafusion::datasource::physical_plan::FileSourceArgs,
        partition: usize,
    ) -> Result<Box<dyn datafusion_datasource::morsel::Morselizer>> {
        let mut adapted_args = args.clone();
        adapted_args.expr_adapter_factory =
            Some(Arc::new(MockEvolutionExprAdapterFactory {
                default_score: self.default_score,
            }));
        let inner = self.inner.create_morselizer(&adapted_args, partition)?;
        Ok(Box::new(MockEvolutionMorselizer {
            inner,
            legacy_paths: Arc::clone(&self.legacy_paths),
            default_tag: Arc::clone(&self.default_tag),
        }))
    }

    fn inner_parquet_source(&self) -> Option<&dyn std::any::Any> {
        Some(&self.inner)
    }

    fn create_buffered_morselizer(
        &self,
        base_config: &datafusion::datasource::physical_plan::FileScanConfig,
        context: &Arc<datafusion::execution::TaskContext>,
        adaptive_context: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Result<Option<Box<dyn datafusion_datasource::morsel::Morselizer>>> {
        self.buffered_morselizer_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut cfg = base_config.clone();
        cfg.expr_adapter_factory = Some(Arc::new(MockEvolutionExprAdapterFactory {
            default_score: self.default_score,
        }));
        let Some(inner) =
            datafusion::datasource::physical_plan::FileSource::create_buffered_morselizer(
                &self.inner,
                &cfg,
                context,
                adaptive_context,
            )?
        else {
            return Ok(None);
        };
        Ok(Some(Box::new(MockEvolutionMorselizer {
            inner,
            legacy_paths: Arc::clone(&self.legacy_paths),
            default_tag: Arc::clone(&self.default_tag),
        })))
    }

    fn table_schema(&self) -> &datafusion_datasource::TableSchema {
        self.inner.table_schema()
    }

    fn filter(&self) -> Option<Arc<dyn datafusion::physical_plan::PhysicalExpr>> {
        self.inner.filter()
    }

    fn projection(
        &self,
    ) -> Option<&datafusion_physical_expr::projection::ProjectionExprs> {
        self.inner.projection()
    }

    fn metrics(&self) -> &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet {
        self.inner.metrics()
    }

    fn file_type(&self) -> &str {
        "mock_evolution_parquet"
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn datafusion::physical_plan::PhysicalExpr>>,
        config: &datafusion::config::ConfigOptions,
    ) -> Result<
        datafusion::physical_plan::filter_pushdown::FilterPushdownPropagation<
            Arc<dyn datafusion::datasource::physical_plan::FileSource>,
        >,
    > {
        use datafusion::physical_expr::utils::collect_columns;
        use datafusion::physical_plan::filter_pushdown::{
            FilterPushdownPropagation, PushedDown,
        };

        // Never push predicates referencing `default_tag` into Parquet because
        // legacy files lack `default_tag` and only receive its default value
        // during post-decode column completion.
        let mut inner_indices = Vec::new();
        let mut inner_filters = Vec::new();
        for (idx, expr) in filters.iter().enumerate() {
            let refs_post_decode = collect_columns(expr)
                .into_iter()
                .any(|c| c.name() == "default_tag");
            if !refs_post_decode {
                inner_indices.push(idx);
                inner_filters.push(Arc::clone(expr));
            }
        }
        if inner_filters.is_empty() {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        }

        let inner_res = self.inner.try_pushdown_filters(inner_filters, config)?;
        let Some(updated_inner) = inner_res.updated_node else {
            return Ok(FilterPushdownPropagation::with_parent_pushdown_result(
                vec![PushedDown::No; filters.len()],
            ));
        };
        let updated_pq = updated_inner
            .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>()
            .expect("inner pushdown must return ParquetSource")
            .clone();

        let parent_result = if self.always_return_pushed_no {
            vec![PushedDown::No; filters.len()]
        } else {
            let mut out = vec![PushedDown::No; filters.len()];
            for (orig_idx, pushed) in inner_indices.into_iter().zip(inner_res.filters) {
                out[orig_idx] = pushed;
            }
            out
        };

        Ok(
            FilterPushdownPropagation::with_parent_pushdown_result(parent_result)
                .with_updated_node(self.rewrap(updated_pq)),
        )
    }

    fn try_pushdown_projection(
        &self,
        projection: &datafusion_physical_expr::projection::ProjectionExprs,
    ) -> Result<Option<Arc<dyn datafusion::datasource::physical_plan::FileSource>>> {
        let Some(updated) = self.inner.try_pushdown_projection(projection)? else {
            return Ok(None);
        };
        let updated_pq = updated
            .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>()
            .expect("inner projection pushdown must return ParquetSource")
            .clone();
        Ok(Some(self.rewrap(updated_pq)))
    }

    fn try_pushdown_sort(
        &self,
        order: &[datafusion::physical_expr::PhysicalSortExpr],
        eq_properties: &datafusion::physical_expr::EquivalenceProperties,
    ) -> Result<
        datafusion::physical_plan::SortOrderPushdownResult<
            Arc<dyn datafusion::datasource::physical_plan::FileSource>,
        >,
    > {
        use datafusion::physical_plan::SortOrderPushdownResult;
        match self.inner.try_pushdown_sort(order, eq_properties)? {
            SortOrderPushdownResult::Exact { inner } => {
                let pq = inner
                    .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>(
                    )
                    .expect("inner sort pushdown must return ParquetSource")
                    .clone();
                Ok(SortOrderPushdownResult::Exact {
                    inner: self.rewrap(pq),
                })
            }
            SortOrderPushdownResult::Inexact { inner } => {
                let pq = inner
                    .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>(
                    )
                    .expect("inner sort pushdown must return ParquetSource")
                    .clone();
                Ok(SortOrderPushdownResult::Inexact {
                    inner: self.rewrap(pq),
                })
            }
            SortOrderPushdownResult::Unsupported => {
                Ok(SortOrderPushdownResult::Unsupported)
            }
        }
    }

    fn reorder_files(
        &self,
        files: Vec<datafusion::datasource::listing::PartitionedFile>,
    ) -> Vec<datafusion::datasource::listing::PartitionedFile> {
        self.inner.reorder_files(files)
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_plan::PhysicalExpr>,
        )
            -> Result<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> Result<datafusion::common::tree_node::TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }
}

#[derive(Debug)]
struct MockEvolutionTableProvider {
    schema: Arc<Schema>,
    files: Vec<datafusion::datasource::listing::PartitionedFile>,
    legacy_paths: Arc<HashSet<String>>,
    default_score: i32,
    default_tag: Arc<str>,
    always_return_pushed_no: bool,
    buffered_morselizer_calls: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl datafusion::catalog::TableProvider for MockEvolutionTableProvider {
    fn schema(&self) -> Arc<Schema> {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        datafusion::logical_expr::TableType::Base
    }

    fn supports_filters_pushdown(
        &self,
        filters: &[&datafusion::prelude::Expr],
    ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
        Ok(vec![
            datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
            filters.len()
        ])
    }

    async fn scan(
        &self,
        _state: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        _filters: &[datafusion::prelude::Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::execution::object_store::ObjectStoreUrl;

        let inner = ParquetSource::new(Arc::clone(&self.schema));
        let wrapped = Arc::new(MockEvolutionSource {
            inner,
            legacy_paths: Arc::clone(&self.legacy_paths),
            default_score: self.default_score,
            default_tag: Arc::clone(&self.default_tag),
            always_return_pushed_no: self.always_return_pushed_no,
            buffered_morselizer_calls: Arc::clone(&self.buffered_morselizer_calls),
        });
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), wrapped)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
        Ok(DataSourceExec::from_data_source(config))
    }
}

struct EvolutionFixture {
    _dir: TempDir,
    schema: Arc<Schema>,
    files: Vec<datafusion::datasource::listing::PartitionedFile>,
    legacy_paths: Arc<HashSet<String>>,
}

/// Writes 2 legacy files (missing `default_score` & `default_tag`) and 2 evolved
/// files (with all 5 columns), each containing multiple row groups with distinct
/// `gate` and `id` ranges so RowFilter, Min/Max pruning, AdaptiveRowFilter, and
/// TopN/Join pushdown are all exercised.
fn build_evolution_fixture() -> Result<EvolutionFixture> {
    use datafusion::datasource::listing::PartitionedFile;

    let dir = TempDir::new()?;
    let full_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("gate", DataType::Int32, true),
        Field::new("payload", DataType::Utf8, false),
        Field::new("default_score", DataType::Int32, false),
        Field::new("default_tag", DataType::Utf8, true),
    ]));
    let legacy_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("gate", DataType::Int32, true),
        Field::new("payload", DataType::Utf8, false),
    ]));

    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(4))
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();

    let mut files = Vec::new();
    let mut legacy_paths = HashSet::new();

    // 2 legacy files: ids 0..16 and 16..32, missing `default_score` and `default_tag`.
    for f in 0..2i32 {
        let base = f * 16;
        let ids: Vec<i32> = (base..base + 16).collect();
        // First 2 RGs have low gates (1..8), last 2 RGs have high gates (15..30)
        // so `gate > 12` prunes the first 2 RGs per file via Min/Max statistics.
        let gates: Vec<Option<i32>> = (0..16)
            .map(|i| {
                if i < 8 {
                    Some(i + 1)
                } else if i == 10 {
                    None
                } else {
                    Some(i + 10)
                }
            })
            .collect();
        let payloads: Vec<String> = ids.iter().map(|id| format!("legacy_{id}")).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&legacy_schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(gates)),
                Arc::new(StringArray::from(payloads)),
            ],
        )?;
        let path = dir.path().join(format!("legacy_{f}.parquet"));
        let mut writer = ArrowWriter::try_new(
            File::create(&path)?,
            batch.schema(),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
        let size = std::fs::metadata(&path)?.len();
        let pf = PartitionedFile::new(path.to_string_lossy().to_string(), size);
        legacy_paths.insert(pf.object_meta.location.to_string());
        files.push(pf);
    }

    // 2 evolved files: ids 32..48 and 48..64, with explicit `default_score` and `default_tag`.
    for f in 0..2i32 {
        let base = 32 + f * 16;
        let ids: Vec<i32> = (base..base + 16).collect();
        let gates: Vec<Option<i32>> = (0..16)
            .map(|i| if i < 8 { Some(i + 1) } else { Some(i + 12) })
            .collect();
        let payloads: Vec<String> =
            ids.iter().map(|id| format!("evolved_{id}")).collect();
        let scores: Vec<i32> = ids
            .iter()
            .map(|id| if id % 3 == 0 { 100 } else { 200 })
            .collect();
        let tags: Vec<Option<&str>> = ids
            .iter()
            .map(|id| {
                if id % 5 == 0 {
                    None
                } else if id % 2 == 0 {
                    Some("v2_even")
                } else {
                    Some("v2_odd")
                }
            })
            .collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&full_schema),
            vec![
                Arc::new(Int32Array::from(ids)),
                Arc::new(Int32Array::from(gates)),
                Arc::new(StringArray::from(payloads)),
                Arc::new(Int32Array::from(scores)),
                Arc::new(StringArray::from(tags)),
            ],
        )?;
        let path = dir.path().join(format!("evolved_{f}.parquet"));
        let mut writer = ArrowWriter::try_new(
            File::create(&path)?,
            batch.schema(),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
        let size = std::fs::metadata(&path)?.len();
        files.push(PartitionedFile::new(
            path.to_string_lossy().to_string(),
            size,
        ));
    }

    Ok(EvolutionFixture {
        _dir: dir,
        schema: full_schema,
        files,
        legacy_paths: Arc::new(legacy_paths),
    })
}

async fn make_evolution_context(
    fixture: &EvolutionFixture,
    mode: &str,
    pushdown: bool,
    always_return_pushed_no: bool,
    adaptive_cfg: Option<AdaptiveRowFilterConfig>,
) -> Result<(SessionContext, Arc<std::sync::atomic::AtomicUsize>)> {
    let mut config = SessionConfig::new().with_target_partitions(4);
    config.options_mut().execution.parquet.pushdown_filters = pushdown;
    config.options_mut().execution.collect_statistics = false;
    if let Some(cfg) = adaptive_cfg {
        config = config.with_extension(Arc::new(cfg));
    }
    let ctx = SessionContext::new_with_config(config);
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let provider = Arc::new(MockEvolutionTableProvider {
        schema: Arc::clone(&fixture.schema),
        files: fixture.files.clone(),
        legacy_paths: Arc::clone(&fixture.legacy_paths),
        default_score: 100,
        default_tag: Arc::from("legacy_default"),
        always_return_pushed_no,
        buffered_morselizer_calls: Arc::clone(&calls),
    });
    ctx.register_table("evo", provider)?;
    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
        .await?;
    Ok((ctx, calls))
}

#[tokio::test]
async fn parquet_wrapper_file_source_lowers_and_matches_stock_with_static_filters()
-> Result<()> {
    let fixture = build_evolution_fixture()?;

    let queries = [
        "SELECT id, payload, default_score, default_tag FROM evo ORDER BY id",
        "SELECT id, payload, default_score, default_tag FROM evo WHERE gate > 12 AND default_tag = 'legacy_default' ORDER BY id",
        "SELECT id, payload, default_score, default_tag FROM evo WHERE gate > 12 AND default_score = 100 ORDER BY id",
        "SELECT id, payload, default_tag FROM evo WHERE gate > 12 AND default_tag = 'v2_even' ORDER BY id",
        // Projection narrowing: `gate` is only in WHERE, not in SELECT.
        "SELECT id, default_score, default_tag FROM evo WHERE gate >= 20 ORDER BY id",
        // Modulo predicate forces RowFilter evaluation on every surviving row group.
        "SELECT id, payload, default_tag FROM evo WHERE gate % 3 = 1 AND default_tag = 'legacy_default' ORDER BY id",
        "SELECT COUNT(*) AS n FROM evo WHERE gate > 12 AND default_tag = 'legacy_default'",
    ];

    for always_return_pushed_no in [true, false] {
        for pushdown in [false, true] {
            let (stock, _) = make_evolution_context(
                &fixture,
                "off",
                pushdown,
                always_return_pushed_no,
                None,
            )
            .await?;

            let adaptive_modes: Vec<Option<AdaptiveRowFilterConfig>> = if pushdown {
                vec![
                    None,
                    Some(AdaptiveRowFilterConfig {
                        mode: AdaptiveRowFilterMode::ForceRowFilter,
                        ..AdaptiveRowFilterConfig::default()
                    }),
                    Some(AdaptiveRowFilterConfig {
                        mode: AdaptiveRowFilterMode::ForceBulk,
                        ..AdaptiveRowFilterConfig::default()
                    }),
                    Some(AdaptiveRowFilterConfig {
                        mode: AdaptiveRowFilterMode::AlternateForTest,
                        ..AdaptiveRowFilterConfig::default()
                    }),
                ]
            } else {
                vec![None]
            };

            for adaptive_cfg in adaptive_modes {
                let is_alt = adaptive_cfg
                    .as_ref()
                    .is_some_and(|c| c.mode == AdaptiveRowFilterMode::AlternateForTest);
                let (native, calls) = make_evolution_context(
                    &fixture,
                    "required",
                    pushdown,
                    always_return_pushed_no,
                    adaptive_cfg,
                )
                .await?;

                for sql in queries {
                    let calls_before = calls.load(std::sync::atomic::Ordering::Relaxed);
                    let expected = stock.sql(sql).await?.collect().await?;
                    let plan = native.sql(sql).await?.create_physical_plan().await?;
                    let display = displayable(plan.as_ref()).indent(false).to_string();
                    assert!(
                        display.contains("MorselExec:")
                            && display.contains("NativeParquet["),
                        "expected native Parquet lowering for `{sql}` (pushdown={pushdown}, pushed_no={always_return_pushed_no}), got:\n{display}"
                    );
                    let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
                    assert_eq!(
                        batches_to_sort_string(&actual),
                        batches_to_sort_string(&expected),
                        "parity mismatch for `{sql}` (pushdown={pushdown}, pushed_no={always_return_pushed_no})"
                    );
                    assert!(
                        calls.load(std::sync::atomic::Ordering::Relaxed) > calls_before,
                        "expected FileSource::create_buffered_morselizer hook to be invoked for `{sql}`"
                    );

                    // Verify row-group Min/Max pruning still runs through the wrapper.
                    if sql.contains("WHERE gate > 12") {
                        let metrics = plan.metrics().unwrap();
                        let Some(MetricValue::PruningMetrics {
                            pruning_metrics, ..
                        }) = metrics.sum_by_name("row_groups_pruned_statistics")
                        else {
                            panic!(
                                "expected row_groups_pruned_statistics metric for `{sql}`"
                            );
                        };
                        assert!(
                            pruning_metrics.pruned() >= 8,
                            "expected >= 8 row groups pruned by `gate > 12`, got {} (pushed_no={always_return_pushed_no})",
                            pruning_metrics.pruned()
                        );
                    }

                    // Verify AdaptiveRowFilter is active even when `try_pushdown_filters`
                    // returns `PushedDown::No` while populating the inner `ParquetSource`.
                    if is_alt && sql.contains("WHERE gate % 3 = 1") {
                        let rf_rgs = metric(plan.as_ref(), "adaptive_row_filter_rgs");
                        let bulk_rgs = metric(plan.as_ref(), "adaptive_bulk_decode_rgs");
                        assert!(
                            rf_rgs > 0 && bulk_rgs > 0,
                            "expected both RowFilter and BulkDecode under AlternateForTest (rf={rf_rgs}, bulk={bulk_rgs}, pushed_no={always_return_pushed_no})"
                        );
                    }
                }
            }
        }
    }

    Ok(())
}

#[tokio::test]
async fn parquet_wrapper_file_source_dynamic_join_and_topn_pushdown() -> Result<()> {
    let fixture = build_evolution_fixture()?;

    // Register a small selective dimension table for dynamic join filter pushdown.
    let dim_dir = TempDir::new()?;
    let dim_batch = RecordBatch::try_from_iter([
        (
            "dim_id",
            Arc::new(Int32Array::from(vec![2, 10, 20, 35, 50, 60])) as _,
        ),
        (
            "keep",
            Arc::new(BooleanArray::from(vec![
                true, false, true, true, false, true,
            ])) as _,
        ),
    ])?;
    let dim_path = dim_dir.path().join("dim.parquet");
    let mut writer =
        ArrowWriter::try_new(File::create(&dim_path)?, dim_batch.schema(), None)?;
    writer.write(&dim_batch)?;
    writer.close()?;

    for always_return_pushed_no in [true, false] {
        for pushdown in [false, true] {
            let (stock, _) = make_evolution_context(
                &fixture,
                "off",
                pushdown,
                always_return_pushed_no,
                None,
            )
            .await?;
            let (native, calls) = make_evolution_context(
                &fixture,
                "required",
                pushdown,
                always_return_pushed_no,
                None,
            )
            .await?;
            for ctx in [&stock, &native] {
                ctx.register_parquet(
                    "dim",
                    dim_dir.path().to_str().unwrap(),
                    ParquetReadOptions::default(),
                )
                .await?;
            }

            // 1. Dynamic join filter pushdown through the wrapper.
            let join_sql = "SELECT e.id, e.payload, e.default_score, e.default_tag \
                            FROM evo e JOIN dim d ON e.id = d.dim_id \
                            WHERE d.keep = true AND e.default_tag IS NOT NULL \
                            ORDER BY e.id";
            let expected_join = stock.sql(join_sql).await?.collect().await?;
            let calls_before = calls.load(std::sync::atomic::Ordering::Relaxed);
            let join_plan = native.sql(join_sql).await?.create_physical_plan().await?;
            let join_display = displayable(join_plan.as_ref()).indent(false).to_string();
            assert!(
                join_display.contains("MorselExec:")
                    && join_display.contains("NativeParquet["),
                "expected NativeParquet join plan, got:\n{join_display}"
            );
            let actual_join = collect(Arc::clone(&join_plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual_join),
                batches_to_sort_string(&expected_join),
                "dynamic join mismatch (pushdown={pushdown}, pushed_no={always_return_pushed_no})"
            );
            assert!(
                calls.load(std::sync::atomic::Ordering::Relaxed) > calls_before,
                "expected create_buffered_morselizer to run for dynamic join"
            );
            assert!(
                sum_metric_tree(join_plan.as_ref(), "join_dynamic_filters_pushed") >= 1,
                "expected dynamic join filter pushdown through wrapper (pushdown={pushdown}, pushed_no={always_return_pushed_no})"
            );

            // 2. Dynamic TopN filter pushdown through the wrapper (both unfiltered
            //    and with an absent-column residual filter).
            for topn_sql in [
                "SELECT id, payload, default_score, default_tag FROM evo ORDER BY id ASC LIMIT 5",
                "SELECT id, payload, default_score, default_tag FROM evo WHERE default_tag = 'legacy_default' ORDER BY id DESC LIMIT 4",
            ] {
                let expected_topn = stock.sql(topn_sql).await?.collect().await?;
                let calls_before = calls.load(std::sync::atomic::Ordering::Relaxed);
                let topn_plan =
                    native.sql(topn_sql).await?.create_physical_plan().await?;
                let topn_display =
                    displayable(topn_plan.as_ref()).indent(false).to_string();
                assert!(
                    topn_display.contains("MorselExec:")
                        && topn_display.contains("NativeParquet["),
                    "expected NativeParquet TopN plan for `{topn_sql}`, got:\n{topn_display}"
                );
                let actual_topn =
                    collect(Arc::clone(&topn_plan), native.task_ctx()).await?;
                assert_eq!(
                    batches_to_sort_string(&actual_topn),
                    batches_to_sort_string(&expected_topn),
                    "dynamic TopN mismatch for `{topn_sql}` (pushdown={pushdown}, pushed_no={always_return_pushed_no})"
                );
                assert!(
                    calls.load(std::sync::atomic::Ordering::Relaxed) > calls_before,
                    "expected create_buffered_morselizer to run for dynamic TopN"
                );
                assert!(
                    sum_metric_tree(topn_plan.as_ref(), "topn_dynamic_filters_pushed")
                        >= 1,
                    "expected dynamic TopN filter pushdown through wrapper for `{topn_sql}`"
                );
            }
        }
    }

    Ok(())
}

/// Wrapper implementing ONLY `inner_parquet_source` (returning `Ok(None)` from
/// the default `create_buffered_morselizer` hook) to verify that `FileWork`
/// falls back to `parquet.create_adaptive_buffered_morselizer` while still
/// honoring `base_config.expr_adapter_factory` even when file and logical
/// schemas match with no predicate.
#[derive(Clone, Debug)]
struct MinimalParquetWrapper {
    inner: datafusion::datasource::physical_plan::ParquetSource,
}

impl datafusion::datasource::physical_plan::FileSource for MinimalParquetWrapper {
    fn create_file_opener(
        &self,
        args: &datafusion::datasource::physical_plan::FileSourceArgs,
        partition: usize,
    ) -> Result<Arc<dyn datafusion_datasource::file_stream::FileOpener>> {
        self.inner.create_file_opener(args, partition)
    }

    fn create_morselizer(
        &self,
        args: &datafusion::datasource::physical_plan::FileSourceArgs,
        partition: usize,
    ) -> Result<Box<dyn datafusion_datasource::morsel::Morselizer>> {
        self.inner.create_morselizer(args, partition)
    }

    fn inner_parquet_source(&self) -> Option<&dyn std::any::Any> {
        Some(&self.inner)
    }

    fn table_schema(&self) -> &datafusion_datasource::TableSchema {
        self.inner.table_schema()
    }

    fn filter(&self) -> Option<Arc<dyn datafusion::physical_plan::PhysicalExpr>> {
        self.inner.filter()
    }

    fn projection(
        &self,
    ) -> Option<&datafusion_physical_expr::projection::ProjectionExprs> {
        self.inner.projection()
    }

    fn metrics(&self) -> &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet {
        self.inner.metrics()
    }

    fn file_type(&self) -> &str {
        "minimal_parquet_wrapper"
    }

    fn try_pushdown_filters(
        &self,
        filters: Vec<Arc<dyn datafusion::physical_plan::PhysicalExpr>>,
        config: &datafusion::config::ConfigOptions,
    ) -> Result<
        datafusion::physical_plan::filter_pushdown::FilterPushdownPropagation<
            Arc<dyn datafusion::datasource::physical_plan::FileSource>,
        >,
    > {
        let mut res = self.inner.try_pushdown_filters(filters, config)?;
        res.updated_node = res.updated_node.map(|node| {
            let pq = node
                .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>()
                .expect("expected ParquetSource")
                .clone();
            Arc::new(Self { inner: pq })
                as Arc<dyn datafusion::datasource::physical_plan::FileSource>
        });
        Ok(res)
    }

    fn try_pushdown_projection(
        &self,
        projection: &datafusion_physical_expr::projection::ProjectionExprs,
    ) -> Result<Option<Arc<dyn datafusion::datasource::physical_plan::FileSource>>> {
        Ok(self.inner.try_pushdown_projection(projection)?.map(|node| {
            let pq = node
                .downcast_ref::<datafusion::datasource::physical_plan::ParquetSource>()
                .expect("expected ParquetSource")
                .clone();
            Arc::new(Self { inner: pq })
                as Arc<dyn datafusion::datasource::physical_plan::FileSource>
        }))
    }

    fn apply_expressions(
        &self,
        f: &mut dyn FnMut(
            &Arc<dyn datafusion::physical_plan::PhysicalExpr>,
        )
            -> Result<datafusion::common::tree_node::TreeNodeRecursion>,
    ) -> Result<datafusion::common::tree_node::TreeNodeRecursion> {
        self.inner.apply_expressions(f)
    }
}

#[derive(Debug)]
struct MinimalWrapperTableProvider {
    schema: Arc<Schema>,
    files: Vec<datafusion::datasource::listing::PartitionedFile>,
    default_score: i32,
}

#[async_trait::async_trait]
impl datafusion::catalog::TableProvider for MinimalWrapperTableProvider {
    fn schema(&self) -> Arc<Schema> {
        Arc::clone(&self.schema)
    }

    fn table_type(&self) -> datafusion::logical_expr::TableType {
        datafusion::logical_expr::TableType::Base
    }

    async fn scan(
        &self,
        _state: &dyn datafusion::catalog::Session,
        projection: Option<&Vec<usize>>,
        _filters: &[datafusion::prelude::Expr],
        limit: Option<usize>,
    ) -> Result<Arc<dyn ExecutionPlan>> {
        use datafusion::datasource::physical_plan::{
            FileGroup, FileScanConfigBuilder, ParquetSource,
        };
        use datafusion::datasource::source::DataSourceExec;
        use datafusion::execution::object_store::ObjectStoreUrl;

        let inner = ParquetSource::new(Arc::clone(&self.schema));
        let wrapped = Arc::new(MinimalParquetWrapper { inner });
        let config =
            FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), wrapped)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .with_expr_adapter(Some(Arc::new(MockEvolutionExprAdapterFactory {
                    default_score: self.default_score,
                })))
                .build();
        Ok(DataSourceExec::from_data_source(config))
    }
}

#[tokio::test]
async fn parquet_wrapper_default_morselizer_fallback_respects_expr_adapter_factory()
-> Result<()> {
    let fixture = build_evolution_fixture()?;
    // Keep only the 4 columns without post-decode `default_tag` so
    // `MockEvolutionExprAdapterFactory` alone handles `default_score`.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("gate", DataType::Int32, true),
        Field::new("payload", DataType::Utf8, false),
        Field::new("default_score", DataType::Int32, false),
    ]));

    let make_ctx = |mode: &str| {
        let mut config = SessionConfig::new().with_target_partitions(2);
        config.options_mut().execution.parquet.pushdown_filters = true;
        config.options_mut().execution.collect_statistics = false;
        let ctx = SessionContext::new_with_config(config);
        ctx.register_table(
            "minimal_evo",
            Arc::new(MinimalWrapperTableProvider {
                schema: Arc::clone(&schema),
                files: fixture.files.clone(),
                default_score: 100,
            }),
        )
        .unwrap();
        let mode = mode.to_string();
        async move {
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock = make_ctx("off").await?;
    let native = make_ctx("required").await?;

    for sql in [
        "SELECT id, default_score FROM minimal_evo ORDER BY id",
        "SELECT id, payload FROM minimal_evo WHERE gate > 12 AND default_score = 100 ORDER BY id",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("MorselExec:") && display.contains("NativeParquet["),
            "expected NativeParquet for `{sql}`, got:\n{display}"
        );
        let actual = collect(plan, native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "parity mismatch for `{sql}`"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn multi_predicate_string_scan_avoids_force_bulk_and_prunes_with_row_filter()
-> Result<()> {
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::EnabledStatistics;

    // ClickBench Q23 shape: 3 variable-length string predicate columns
    // (`search_phrase`, `title`, `url`) + 1 narrow fixed-width non-predicate
    // column (`user_id`: Int64). `search_phrase <> ''` prunes ~88% of rows,
    // `title LIKE '%Google%'` prunes ~99.5%, and `url NOT LIKE '%.google.%'`
    // filters the remainder.
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("user_id", DataType::Int64, false),
        Field::new("search_phrase", DataType::Utf8, false),
        Field::new("title", DataType::Utf8, false),
        Field::new("url", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2048))
        .set_data_page_size_limit(8 * 1024)
        .set_dictionary_enabled(false)
        .set_compression(Compression::ZSTD(Default::default()))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let title_pad = "t".repeat(120);
    let url_pad = "u".repeat(240);
    let num_files = 4usize;
    let rgs_per_file = 8usize;
    let rg_rows = 2048usize;
    let total_rgs = num_files * rgs_per_file;

    for file_idx in 0..num_files {
        let total = rgs_per_file * rg_rows;
        let mut user_ids = Vec::with_capacity(total);
        let mut search_phrases = Vec::with_capacity(total);
        let mut titles = Vec::with_capacity(total);
        let mut urls = Vec::with_capacity(total);
        for i in 0..total {
            let gid = file_idx * total + i;
            user_ids.push((gid % 100_000) as i64);
            // ~12% non-empty search_phrase (~88% pruned)
            if gid.is_multiple_of(8) {
                search_phrases.push(format!("phrase_{}", gid % 37));
            } else {
                search_phrases.push(String::new());
            }
            // ~0.5% of rows contain "Google" in title
            if gid.is_multiple_of(192) {
                titles.push(format!("Result Google Page {gid:08} {title_pad}"));
            } else {
                titles.push(format!("Ordinary Article {gid:08} {title_pad}"));
            }
            // Half of matching titles have `.google.` in URL and half do not
            if gid.is_multiple_of(384) {
                urls.push(format!("https://docs.google.com/{gid:08}/{url_pad}"));
            } else {
                urls.push(format!("https://example.org/{gid:08}/{url_pad}"));
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(user_ids)),
                Arc::new(StringArray::from(search_phrases)),
                Arc::new(StringArray::from(titles)),
                Arc::new(StringArray::from(urls)),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("q23_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let make_ctx = |mode: &str, adaptive_cfg: Option<AdaptiveRowFilterConfig>| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config.options_mut().execution.collect_statistics = false;
            if let Some(cfg) = adaptive_cfg {
                config.set_extension(Arc::new(cfg));
            }
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("hits", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let sql = "SELECT search_phrase, MIN(url), MIN(title), COUNT(*) AS c, COUNT(DISTINCT user_id) \
               FROM hits \
               WHERE title LIKE '%Google%' \
                 AND url NOT LIKE '%.google.%' \
                 AND search_phrase <> '' \
               GROUP BY search_phrase \
               ORDER BY c DESC, search_phrase ASC \
               LIMIT 10";
    let stock_ctx = make_ctx("off", None).await?;
    let expected = stock_ctx.sql(sql).await?.collect().await?;

    // Default wall-clock Adaptive mode: verify ForceBulk is NOT triggered
    // (RowFilter executes and prunes rows) and exact result parity.
    let morsel_ctx = make_ctx("required", None).await?;
    let plan = morsel_ctx.sql(sql).await?.create_physical_plan().await?;
    let actual = collect(Arc::clone(&plan), morsel_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual),
        batches_to_sort_string(&expected)
    );
    let rf_rgs = metric(plan.as_ref(), "adaptive_row_filter_rgs");
    let bulk_rgs = metric(plan.as_ref(), "adaptive_bulk_decode_rgs");
    let pruned = sum_metric_tree(plan.as_ref(), "pushdown_rows_pruned");
    assert!(
        rf_rgs > 0,
        "multi-predicate variable-length string scan must not trigger ForceBulk (rf={rf_rgs}, bulk={bulk_rgs}, total={total_rgs})"
    );
    assert!(
        pruned > 0,
        "expected RowFilter to prune rows before decoding wide string columns (pruned={pruned})"
    );

    // Deterministic-cost Adaptive mode: verify convergence to RowFilter without
    // wall-clock jitter sensitivity.
    let det_ctx = make_ctx(
        "required",
        Some(AdaptiveRowFilterConfig {
            mode: AdaptiveRowFilterMode::Adaptive,
            probe_rgs_per_mode: 2,
            reprobe_interval: 0,
            test_mode_costs_ns_per_row: Some((10, 100)),
        }),
    )
    .await?;
    let det_plan = det_ctx.sql(sql).await?.create_physical_plan().await?;
    let det_actual = collect(Arc::clone(&det_plan), det_ctx.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&det_actual),
        batches_to_sort_string(&expected)
    );
    let det_rf = metric(det_plan.as_ref(), "adaptive_row_filter_rgs");
    let det_bulk = metric(det_plan.as_ref(), "adaptive_bulk_decode_rgs");
    assert!(
        det_rf > det_bulk,
        "expected deterministic convergence to RowFilter on Q23 shape (rf={det_rf}, bulk={det_bulk})"
    );

    // Fixed-width-only multi-predicate narrow-payload scan must still use ForceBulk.
    let fixed_dir = TempDir::new()?;
    let fixed_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("a", DataType::Int64, false),
        Field::new("b", DataType::Int64, false),
        Field::new("c", DataType::Int64, false),
    ]));
    for file_idx in 0..num_files {
        let total = rgs_per_file * rg_rows;
        let batch = RecordBatch::try_new(
            Arc::clone(&fixed_schema),
            vec![
                Arc::new(Int32Array::from_iter_values(
                    (0..total).map(|i| (file_idx * total + i) as i32),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..total).map(|i| (i % 100) as i64),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..total).map(|i| (i % 50) as i64),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..total).map(|i| (i % 20) as i64),
                )),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(
            File::create(fixed_dir.path().join(format!("fixed_{file_idx}.parquet")))?,
            Arc::clone(&fixed_schema),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }
    let mut fixed_cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_repartition_file_scans(false);
    fixed_cfg.options_mut().execution.parquet.pushdown_filters = true;
    fixed_cfg.options_mut().execution.parquet.reorder_filters = true;
    fixed_cfg.options_mut().execution.collect_statistics = false;
    let fixed_ctx = SessionContext::new_with_config(fixed_cfg);
    fixed_ctx
        .register_parquet(
            "fixed_narrow",
            fixed_dir.path().to_str().unwrap(),
            ParquetReadOptions::default(),
        )
        .await?;
    fixed_ctx
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    let fixed_sql =
        "SELECT id, a, b, c FROM fixed_narrow WHERE a >= 20 AND b < 25 AND c > 5";
    let fixed_plan = fixed_ctx
        .sql(fixed_sql)
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&fixed_plan), fixed_ctx.task_ctx()).await?;
    let fixed_rf = metric(fixed_plan.as_ref(), "adaptive_row_filter_rgs");
    let fixed_bulk = metric(fixed_plan.as_ref(), "adaptive_bulk_decode_rgs");
    assert_eq!(
        fixed_rf, 0,
        "fixed-width-only multi-predicate narrow-payload scan must remain ForceBulk (rf={fixed_rf}, bulk={fixed_bulk})"
    );
    assert_eq!(fixed_bulk, total_rgs);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_row_filter_high_pruning_stays_row_filter_and_high_selectivity_uses_bulk()
-> Result<()> {
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::EnabledStatistics;

    // 4 files x 12 RGs = 48 RGs with 8192 rows/RG (enough for initial probe +
    // multiple reprobe cycles with reprobe_interval=12).
    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("watch_id", DataType::Int64, false),
        Field::new("user_id", DataType::Int64, false),
        Field::new("client_ip", DataType::Int32, false),
        Field::new("counter_id", DataType::Int32, false),
        Field::new("is_refresh", DataType::Int16, false),
        Field::new("resolution_width", DataType::Int16, false),
        Field::new("search_phrase", DataType::Utf8, false),
        Field::new("referer", DataType::Utf8, false),
        Field::new("url", DataType::Utf8, false),
    ]));
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(8192))
        .set_write_batch_size(512)
        .set_data_page_row_count_limit(512)
        .set_data_page_size_limit(8 * 1024)
        .set_dictionary_enabled(false)
        .set_compression(Compression::ZSTD(Default::default()))
        .set_statistics_enabled(EnabledStatistics::Chunk)
        .build();
    let url_pad = "x".repeat(180);
    let ref_pad = "r".repeat(120);
    let num_files = 4usize;
    let rgs_per_file = 12usize;
    let rg_rows = 8192usize;
    let total_rgs = num_files * rgs_per_file;

    for file_idx in 0..num_files {
        let total = rgs_per_file * rg_rows;
        let mut watch_ids = Vec::with_capacity(total);
        let mut user_ids = Vec::with_capacity(total);
        let mut client_ips = Vec::with_capacity(total);
        let mut counter_ids = Vec::with_capacity(total);
        let mut is_refresh = Vec::with_capacity(total);
        let mut res_width = Vec::with_capacity(total);
        let mut search_phrases = Vec::with_capacity(total);
        let mut referers = Vec::with_capacity(total);
        let mut urls = Vec::with_capacity(total);
        for i in 0..total {
            let gid = file_idx * total + i;
            let row_in_rg = i % rg_rows;
            watch_ids.push((gid as i64).wrapping_mul(6364136223846793005));
            user_ids.push((gid as i64).wrapping_mul(2862933555777941757));
            client_ips.push((gid % 65_536) as i32);
            counter_ids.push((gid % 100) as i32);
            is_refresh.push((gid % 2) as i16);
            res_width.push((800 + (gid % 1200)) as i16);
            // ~11% non-empty search_phrase (~89% pruned)
            if row_in_rg < 900 {
                search_phrases.push(format!("search_term_{}", gid % 2000));
            } else {
                search_phrases.push(String::new());
            }
            referers.push(format!("https://ref.example.org/{gid:08}/{ref_pad}"));
            // 95% non-empty URL (high selectivity for Q28/Q29), ~0.5% contains "google" (Q22)
            if gid.is_multiple_of(20) {
                urls.push(String::new());
            } else if gid.is_multiple_of(180) {
                urls.push(format!(
                    "https://www.google.com/search?q={gid:08}&p={url_pad}"
                ));
            } else {
                urls.push(format!("https://site.example.net/path/{gid:08}/{url_pad}"));
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(watch_ids)),
                Arc::new(Int64Array::from(user_ids)),
                Arc::new(Int32Array::from(client_ips)),
                Arc::new(Int32Array::from(counter_ids)),
                Arc::new(arrow::array::Int16Array::from(is_refresh)),
                Arc::new(arrow::array::Int16Array::from(res_width)),
                Arc::new(StringArray::from(search_phrases)),
                Arc::new(StringArray::from(referers)),
                Arc::new(StringArray::from(urls)),
            ],
        )?;
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("cb_{file_idx}.parquet")))?,
            Arc::clone(&schema),
            Some(props.clone()),
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    let make_ctx = |mode: &str, adaptive_cfg: Option<AdaptiveRowFilterConfig>| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut config = SessionConfig::new()
                .with_target_partitions(4)
                .with_repartition_file_scans(false);
            config.options_mut().execution.parquet.pushdown_filters = true;
            config.options_mut().execution.parquet.reorder_filters = true;
            config.options_mut().execution.collect_statistics = false;
            if let Some(cfg) = adaptive_cfg {
                config.set_extension(Arc::new(cfg));
            }
            let ctx = SessionContext::new_with_config(config);
            ctx.register_parquet("cb_hits", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    // High-pruning shapes (Q14 exact, Q22, Q32) and high-selectivity shapes
    // (Q28, Q29, plus a 95%-passing single-predicate scan with a varlen and
    // 3-column payload to guard against overly broad `should_prefer_rf_wave1`).
    // Default wall-clock Adaptive runs assert exact result parity plus
    // deterministic gating invariants; convergence assertions use deterministic
    // probe costs so tests never flake under constrained CPU / parallel load.
    enum GateExpectation {
        /// Adaptive probing active (ForceBulk NOT triggered, RowFilter runs).
        AdaptiveNonForceBulk,
        /// Wide non-predicate payload byte ratio skips BulkDecode probing.
        SkipBulkProbe,
        /// Zero non-predicate payload columns + 1 predicate -> fast-path BulkDecode.
        FastPathBulk,
        /// High-selectivity single-predicate scan (with narrow or varlen/3-col
        /// payload): must NOT trigger `prefer_rf_wave1` so wave-1 overflow stays
        /// on BulkDecode and deterministic Bulk-favored costs keep RF RGs bounded.
        NoPreferRfWave1,
    }

    let cases = [
        (
            "Q14",
            Some((10, 100)),
            GateExpectation::AdaptiveNonForceBulk,
            "SELECT search_phrase, COUNT(DISTINCT user_id) AS u \
             FROM cb_hits WHERE search_phrase <> '' \
             GROUP BY search_phrase ORDER BY u DESC, search_phrase ASC LIMIT 10",
        ),
        (
            "Q22",
            Some((10, 100)),
            GateExpectation::AdaptiveNonForceBulk,
            "SELECT search_phrase, MIN(url), COUNT(*) AS c \
             FROM cb_hits WHERE url LIKE '%google%' AND search_phrase <> '' \
             GROUP BY search_phrase ORDER BY c DESC, search_phrase ASC LIMIT 10",
        ),
        (
            "Q32",
            Some((10, 100)),
            GateExpectation::SkipBulkProbe,
            "SELECT watch_id, client_ip, COUNT(*) AS c, SUM(is_refresh), AVG(resolution_width) \
             FROM cb_hits WHERE search_phrase <> '' \
             GROUP BY watch_id, client_ip ORDER BY c DESC, watch_id ASC LIMIT 10",
        ),
        (
            "Q28",
            Some((100, 10)),
            GateExpectation::NoPreferRfWave1,
            "SELECT counter_id, AVG(octet_length(url)) AS l, COUNT(*) AS c \
             FROM cb_hits WHERE url <> '' \
             GROUP BY counter_id ORDER BY l DESC, counter_id ASC LIMIT 25",
        ),
        (
            "Q29",
            None,
            GateExpectation::FastPathBulk,
            "SELECT AVG(octet_length(url)) AS l, COUNT(*) AS c, MIN(url) \
             FROM cb_hits WHERE url <> ''",
        ),
        (
            "high_sel_varlen_3col_payload",
            Some((100, 10)),
            GateExpectation::NoPreferRfWave1,
            "SELECT counter_id, client_ip, MIN(referer), COUNT(*) AS c \
             FROM cb_hits WHERE url <> '' \
             GROUP BY counter_id, client_ip ORDER BY c DESC, counter_id ASC, client_ip ASC LIMIT 10",
        ),
    ];

    for (name, det_costs, gate, sql) in cases {
        let stock_ctx = make_ctx("off", None).await?;
        let expected = stock_ctx.sql(sql).await?.collect().await?;

        // 1. Default wall-clock Adaptive mode: exact parity + deterministic gating.
        let wall_ctx = make_ctx("required", None).await?;
        let wall_plan = wall_ctx.sql(sql).await?.create_physical_plan().await?;
        let wall_actual = collect(Arc::clone(&wall_plan), wall_ctx.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&wall_actual),
            batches_to_sort_string(&expected),
            "wall-clock Adaptive parity mismatch for {name}"
        );
        let wall_rf = metric(wall_plan.as_ref(), "adaptive_row_filter_rgs");
        let wall_bulk = metric(wall_plan.as_ref(), "adaptive_bulk_decode_rgs");
        let wall_fast_bulk = metric(wall_plan.as_ref(), "adaptive_fast_path_bulk_rgs");
        match gate {
            GateExpectation::AdaptiveNonForceBulk => {
                assert!(
                    wall_rf > 0,
                    "{name}: expected RowFilter probes to run (rf={wall_rf}, bulk={wall_bulk})"
                );
            }
            GateExpectation::SkipBulkProbe => {
                assert_eq!(
                    wall_bulk, 0,
                    "{name}: expected wide non-pred payload to skip BulkDecode probes (rf={wall_rf}, bulk={wall_bulk})"
                );
                assert_eq!(wall_rf, total_rgs);
            }
            GateExpectation::FastPathBulk => {
                assert_eq!(
                    wall_rf, 0,
                    "{name}: expected zero-payload fast-path BulkDecode (rf={wall_rf}, bulk={wall_bulk})"
                );
                assert_eq!(wall_bulk, total_rgs);
                assert_eq!(wall_fast_bulk, total_rgs);
            }
            GateExpectation::NoPreferRfWave1 => {
                assert!(
                    wall_bulk > 0,
                    "{name}: expected BulkDecode probes to run on high-selectivity scan (rf={wall_rf}, bulk={wall_bulk})"
                );
            }
        }

        // 2. Deterministic-cost Adaptive mode: verify clean convergence without
        // wall-clock timing flakiness.
        if let Some((rf_ns, bulk_ns)) = det_costs {
            let det_ctx = make_ctx(
                "required",
                Some(AdaptiveRowFilterConfig {
                    mode: AdaptiveRowFilterMode::Adaptive,
                    probe_rgs_per_mode: 2,
                    reprobe_interval: 12,
                    test_mode_costs_ns_per_row: Some((rf_ns, bulk_ns)),
                }),
            )
            .await?;
            let det_plan = det_ctx.sql(sql).await?.create_physical_plan().await?;
            let det_actual = collect(Arc::clone(&det_plan), det_ctx.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&det_actual),
                batches_to_sort_string(&expected),
                "deterministic Adaptive parity mismatch for {name}"
            );
            let det_rf = metric(det_plan.as_ref(), "adaptive_row_filter_rgs");
            let det_bulk = metric(det_plan.as_ref(), "adaptive_bulk_decode_rgs");
            if rf_ns < bulk_ns {
                assert!(
                    det_rf > det_bulk,
                    "{name}: expected convergence to RowFilter (rf={det_rf}, bulk={det_bulk})"
                );
            } else {
                assert!(
                    det_bulk > det_rf,
                    "{name}: expected convergence to BulkDecode (rf={det_rf}, bulk={det_bulk})"
                );
            }
        }
    }

    Ok(())
}

fn write_tsbs_like_parquet(
    path: &std::path::Path,
    rgs: &[(i64, usize)],
    write_page_index: bool,
) -> Result<()> {
    use datafusion::arrow::array::Float64Array;

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts_sec", DataType::Int64, false),
        Field::new("host", DataType::Utf8, false),
        Field::new("usage_user", DataType::Float64, false),
        Field::new("usage_system", DataType::Int32, true),
    ]));
    let max_rg = rgs.iter().map(|(_, n)| *n).max().unwrap_or(1);
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(max_rg))
        .set_write_batch_size(4096)
        .set_data_page_row_count_limit(32_768)
        .set_statistics_enabled(if write_page_index {
            EnabledStatistics::Page
        } else {
            EnabledStatistics::Chunk
        })
        .set_offset_index_disabled(!write_page_index)
        .build();
    let mut writer =
        ArrowWriter::try_new(File::create(path)?, Arc::clone(&schema), Some(props))?;
    for &(start_id, rows) in rgs {
        let mut offset = 0usize;
        while offset < rows {
            let chunk = (rows - offset).min(65_536);
            let ids: Vec<i64> =
                (start_id + offset as i64..start_id + (offset + chunk) as i64).collect();
            let ts_sec: Vec<i64> = ids.iter().map(|&i| 1_451_606_400 + i).collect();
            let hosts: Vec<String> =
                ids.iter().map(|&i| format!("host_{}", i % 16)).collect();
            let usage_user: Vec<f64> = ids
                .iter()
                .map(|&i| ((i * 37) % 10_000) as f64 / 100.0)
                .collect();
            let usage_system: Vec<Option<i32>> = ids
                .iter()
                .map(|&i| (i % 19 != 0).then_some(((i * 13) % 100) as i32))
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(Int64Array::from(ts_sec)),
                    Arc::new(StringArray::from(hosts)),
                    Arc::new(Float64Array::from(usage_user)),
                    Arc::new(Int32Array::from(usage_system)),
                ],
            )?;
            writer.write(&batch)?;
            offset += chunk;
        }
        writer.flush()?;
    }
    writer.close()?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_single_file_1m_rows_default_config() -> Result<()> {
    // Issue #285: Single-file, 1-RG Parquet table (1,000,000 rows) with workers=4
    // and NO explicit ParquetSplitConfig extension (default out-of-the-box config!).
    // Verifies both OffsetIndex-present and OffsetIndex-absent files split into
    // multiple morsels, run in parallel across workers, and match stock parity.
    for write_page_index in [true, false] {
        let dir = TempDir::new()?;
        write_tsbs_like_parquet(
            &dir.path().join("cpu_0.parquet"),
            &[(0, 1_000_000)],
            write_page_index,
        )?;

        for pushdown in [false, true] {
            let make_ctx = |mode: &str, metrics: Option<Arc<MorselMetrics>>| {
                let dir_path = dir.path().to_str().unwrap().to_owned();
                let mode = mode.to_owned();
                async move {
                    let mut cfg = SessionConfig::new().with_target_partitions(4);
                    cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
                    cfg.options_mut().execution.parquet.enable_page_index = true;
                    cfg.options_mut().execution.collect_statistics = false;
                    if let Some(m) = metrics {
                        cfg.set_extension(m);
                    }
                    let ctx = SessionContext::new_with_config(cfg);
                    ctx.register_parquet("cpu", &dir_path, ParquetReadOptions::default())
                        .await?;
                    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                        .await?;
                    Ok::<_, datafusion::error::DataFusionError>(ctx)
                }
            };

            let stock = make_ctx("off", None).await?;
            let morsel_metrics = Arc::new(MorselMetrics::default());
            let native = make_ctx("required", Some(Arc::clone(&morsel_metrics))).await?;

            // 1. TSBS groupby-orderby-limit (fixed-width projection + filter + GROUP BY + ORDER BY DESC LIMIT 5)
            // 2. String-column GROUP BY (TSBS cpu-max-all pattern on `host: Utf8`)
            // 3. Page-index-pruned range scan
            // 4. Full filtered scan with NULLs
            for sql in [
                "SELECT (ts_sec / 60) * 60 AS minute, MAX(usage_user) AS max_u \
                 FROM cpu WHERE ts_sec < 1452400000 \
                 GROUP BY minute ORDER BY minute DESC LIMIT 5",
                "SELECT host, MAX(usage_user) AS max_u, SUM(usage_system) AS sum_s \
                 FROM cpu WHERE host IN ('host_0', 'host_3', 'host_7') \
                 GROUP BY host ORDER BY host",
                "SELECT COUNT(*) AS n, SUM(usage_system) AS s \
                 FROM cpu WHERE id >= 200000 AND id < 650000",
                "SELECT COUNT(*) AS n, MIN(id) AS lo, MAX(id) AS hi \
                 FROM cpu WHERE usage_system > 50",
            ] {
                let expected = stock.sql(sql).await?.collect().await?;
                let plan = native.sql(sql).await?.create_physical_plan().await?;
                assert!(
                    displayable(plan.as_ref())
                        .indent(false)
                        .to_string()
                        .contains("MorselExec"),
                    "expected MorselExec for {sql}"
                );
                let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
                assert_eq!(
                    batches_to_sort_string(&actual),
                    batches_to_sort_string(&expected),
                    "write_page_index={write_page_index}, pushdown={pushdown}: {sql}"
                );
                let claimed = metric(plan.as_ref(), "parquet_morsels_claimed");
                let split_rgs = metric(plan.as_ref(), "parquet_split_row_groups");
                assert!(
                    claimed > 1,
                    "expected parquet_morsels_claimed > 1 (got {claimed}) for write_page_index={write_page_index}, pushdown={pushdown}: {sql}"
                );
                assert_eq!(
                    split_rgs, 1,
                    "expected 1 split RG (got {split_rgs}) for write_page_index={write_page_index}, pushdown={pushdown}: {sql}"
                );
                let _ = morsel_metrics.take_runs();
            }

            // 5. Prove parallel execution across all 4 workers on the 1-file, 1-RG table
            //    using a barrier UDF (only when pushdown=false so the UDF runs in the worker pipeline).
            if !pushdown {
                let seen_threads = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
                let barrier = Arc::new(Barrier::new(4));
                let seen_threads_udf = Arc::clone(&seen_threads);
                let barrier_udf = Arc::clone(&barrier);
                native.register_udf(create_udf(
                    "sync_four_workers",
                    vec![DataType::Int64],
                    DataType::Boolean,
                    Volatility::Volatile,
                    Arc::new(move |args| {
                        if seen_threads_udf.lock().insert(std::thread::current().id()) {
                            barrier_udf.wait();
                        }
                        let arr = args[0].clone().into_array(1)?;
                        let ids = arr.as_any().downcast_ref::<Int64Array>().unwrap();
                        let mask: BooleanArray =
                            ids.iter().map(|v| v.map(|x| x >= 0)).collect();
                        Ok(ColumnarValue::Array(Arc::new(mask)))
                    }),
                ));
                let plan = native
                    .sql("SELECT COUNT(*) AS n FROM cpu WHERE sync_four_workers(id)")
                    .await?
                    .create_physical_plan()
                    .await?;
                let actual = timeout(
                    Duration::from_secs(15),
                    collect(Arc::clone(&plan), native.task_ctx()),
                )
                .await
                .expect(
                    "timed out waiting for all 4 workers to run in parallel on 1-RG file",
                )?;
                assert_eq!(
                    actual[0]
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int64Array>()
                        .unwrap()
                        .value(0),
                    1_000_000
                );
                assert!(metric(plan.as_ref(), "parquet_morsels_claimed") >= 4);
                let runs = morsel_metrics.take_runs();
                let active_workers = runs[0]
                    .iter()
                    .filter(|m| {
                        m.value().name() == "morsels_claimed" && m.value().as_usize() > 0
                    })
                    .count();
                assert_eq!(
                    active_workers, 4,
                    "all 4 workers must claim split slices (write_page_index={write_page_index})"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_pruned_multi_file_and_many_rg_guardrail()
-> Result<()> {
    let make_default_ctx = |dir: &std::path::Path, mode: &str, pushdown: bool| {
        let dir_path = dir.to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(4);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    // 1. Guardrail: 1 file with 8 large RGs (300K rows each) on workers=4 (8 >= 2*4)
    //    must NOT over-split.
    let single_many_rgs = TempDir::new()?;
    let eight_rgs: Vec<(i64, usize)> =
        (0..8).map(|i| (i as i64 * 300_000, 300_000)).collect();
    write_tsbs_like_parquet(
        &single_many_rgs.path().join("many_rgs.parquet"),
        &eight_rgs,
        true,
    )?;
    for pushdown in [false, true] {
        let stock = make_default_ctx(single_many_rgs.path(), "off", pushdown).await?;
        let native =
            make_default_ctx(single_many_rgs.path(), "required", pushdown).await?;
        let sql =
            "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t WHERE usage_system > 10";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected)
        );
        assert_eq!(
            metric(plan.as_ref(), "parquet_split_row_groups"),
            0,
            "8 RGs >= 2*4 workers must not split (pushdown={pushdown})"
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 8);
    }

    // 2. Guardrail: 8 files x 1 large RG (300K rows) on workers=4 (8 >= 2*4)
    //    must NOT over-split, both without filter and with matching filter.
    let eight_files = TempDir::new()?;
    for f in 0..8usize {
        write_tsbs_like_parquet(
            &eight_files.path().join(format!("part-{f:02}.parquet")),
            &[(f as i64 * 300_000, 300_000)],
            true,
        )?;
    }
    for pushdown in [false, true] {
        let stock = make_default_ctx(eight_files.path(), "off", pushdown).await?;
        let native = make_default_ctx(eight_files.path(), "required", pushdown).await?;
        for sql in [
            "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t",
            "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t WHERE usage_system > 10",
        ] {
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected)
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_split_row_groups"),
                0,
                "8 matching files >= 2*4 workers must not split (pushdown={pushdown}): {sql}"
            );
            assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 8);
        }
    }

    // 3. Guardrail: small RG (200K <= 256K rows) on workers=4 must NOT split.
    let small_rg = TempDir::new()?;
    write_tsbs_like_parquet(
        &small_rg.path().join("small.parquet"),
        &[(0, 200_000)],
        true,
    )?;
    let native_small = make_default_ctx(small_rg.path(), "required", true).await?;
    let plan = native_small
        .sql("SELECT COUNT(*) AS n FROM t WHERE usage_system > 10")
        .await?
        .create_physical_plan()
        .await?;
    let _ = collect(Arc::clone(&plan), native_small.task_ctx()).await?;
    assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 0);
    assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 1);

    // 4. TSBS pruned multi-file scan: 12 files x 1 large RG (300K rows),
    //    filter prunes 10 files so only 2 RGs survive on workers=12 (2 < 12,
    //    mirroring TSBS cpu's 12 files on 30 workers) -> MUST adaptively split
    //    the 2 surviving RGs!
    let tsbs_dir = TempDir::new()?;
    for f in 0..12usize {
        write_tsbs_like_parquet(
            &tsbs_dir.path().join(format!("cpu-{f:02}.parquet")),
            &[(f as i64 * 300_000, 300_000)],
            true,
        )?;
    }
    let make_tsbs_ctx = |mode: &str, pushdown: bool| {
        let dir_path = tsbs_dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(12);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };
    for pushdown in [false, true] {
        let stock = make_tsbs_ctx("off", pushdown).await?;
        let native = make_tsbs_ctx("required", pushdown).await?;
        // Files 0 and 1 cover id in [0, 600_000), ts_sec in [1451606400, 1452206400).
        // Filtering ts_sec < 1452150000 matches only files 0 and 1 (pruning files 2..11).
        let sql = "SELECT (ts_sec / 60) * 60 AS minute, MAX(usage_user) AS max_u \
                   FROM t WHERE ts_sec < 1452150000 \
                   GROUP BY minute ORDER BY minute DESC LIMIT 5";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "pruned multi-file parity mismatch (pushdown={pushdown})"
        );
        assert_eq!(
            metric(plan.as_ref(), "parquet_split_row_groups"),
            2,
            "expected both surviving RGs to split (pushdown={pushdown})"
        );
        assert!(
            metric(plan.as_ref(), "parquet_morsels_claimed") > 2,
            "expected > 2 morsels claimed for 2 split RGs (pushdown={pushdown})"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_with_access_plan_evolution_source_and_hash_join()
-> Result<()> {
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::parquet::arrow::arrow_reader::{RowSelection, RowSelector};
    use datafusion_datasource_parquet::{ParquetAccessPlan, RowGroupAccess};
    use object_store::ObjectMeta;
    use object_store::path::Path as ObjectPath;

    // 1. ParquetAccessPlan: 1 file with 2 large RGs (300K rows each);
    //    ParquetAccessPlan skips RG 0 and selects a RowSelection over RG 1 ->
    //    1 surviving RG (< 2*4 workers) splits cleanly and matches stock parity!
    {
        let dir = TempDir::new()?;
        let file_path = dir.path().join("access_plan.parquet");
        write_tsbs_like_parquet(&file_path, &[(0, 300_000), (300_000, 300_000)], true)?;
        let file_size = std::fs::metadata(&file_path)?.len();
        let selection = RowSelection::from(vec![
            RowSelector::skip(20_000),
            RowSelector::select(180_000),
            RowSelector::skip(100_000),
        ]);
        let access_plan = ParquetAccessPlan::new(vec![
            RowGroupAccess::Skip,
            RowGroupAccess::Selection(selection),
        ]);
        let pf = PartitionedFile::from(ObjectMeta {
            location: ObjectPath::from_filesystem_path(&file_path).unwrap(),
            last_modified: Default::default(),
            size: file_size,
            e_tag: None,
            version: None,
        })
        .with_extension(access_plan);

        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("ts_sec", DataType::Int64, false),
            Field::new("host", DataType::Utf8, false),
            Field::new("usage_user", DataType::Float64, false),
            Field::new("usage_system", DataType::Int32, true),
        ]));

        #[derive(Debug)]
        struct AccessPlanProvider {
            schema: Arc<Schema>,
            file: PartitionedFile,
        }
        #[async_trait::async_trait]
        impl datafusion::catalog::TableProvider for AccessPlanProvider {
            fn schema(&self) -> Arc<Schema> {
                Arc::clone(&self.schema)
            }
            fn table_type(&self) -> datafusion::logical_expr::TableType {
                datafusion::logical_expr::TableType::Base
            }
            async fn scan(
                &self,
                _state: &dyn datafusion::catalog::Session,
                projection: Option<&Vec<usize>>,
                _filters: &[datafusion::prelude::Expr],
                limit: Option<usize>,
            ) -> Result<Arc<dyn ExecutionPlan>> {
                let source = Arc::new(ParquetSource::new(Arc::clone(&self.schema)));
                let config = FileScanConfigBuilder::new(
                    ObjectStoreUrl::local_filesystem(),
                    source,
                )
                .with_file_group(FileGroup::new(vec![self.file.clone()]))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
                Ok(DataSourceExec::from_data_source(config))
            }
        }

        let provider = Arc::new(AccessPlanProvider { schema, file: pf });
        for pushdown in [false, true] {
            let make_ctx = |mode: &str| {
                let provider = Arc::clone(&provider);
                let mode = mode.to_owned();
                async move {
                    let mut cfg = SessionConfig::new().with_target_partitions(4);
                    cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
                    cfg.options_mut().execution.parquet.enable_page_index = true;
                    let ctx = SessionContext::new_with_config(cfg);
                    ctx.register_table("ap", provider)?;
                    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                        .await?;
                    Ok::<_, datafusion::error::DataFusionError>(ctx)
                }
            };
            let stock = make_ctx("off").await?;
            let native = make_ctx("required").await?;
            let sql = "SELECT COUNT(*) AS n, MIN(id) AS lo, MAX(id) AS hi, SUM(usage_system) AS s \
                       FROM ap WHERE usage_system > 25";
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "ParquetAccessPlan parity mismatch (pushdown={pushdown})"
            );
            assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
            assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 1);
        }
    }

    // 2. EvolutionSource / custom wrapping FileSource:
    //    1 file x 1 large RG (300K rows) with MockEvolutionSource on workers=4
    //    and NO explicit ParquetSplitConfig -> verifies create_buffered_morselizer
    //    hook is preserved AND adaptive splitting activates with exact parity!
    {
        let dir = TempDir::new()?;
        let legacy_path = dir.path().join("legacy_large.parquet");
        let legacy_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int32, false),
        ]));
        let logical_schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Int64, false),
            Field::new("val", DataType::Int32, false),
            Field::new("default_score", DataType::Int32, false),
            Field::new("default_tag", DataType::Utf8, true),
        ]));
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(300_000))
            .set_data_page_row_count_limit(32_768)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(&legacy_path)?,
            Arc::clone(&legacy_schema),
            Some(props),
        )?;
        let ids: Vec<i64> = (0..300_000).collect();
        let vals: Vec<i32> = ids.iter().map(|&i| (i % 100) as i32).collect();
        writer.write(&RecordBatch::try_new(
            Arc::clone(&legacy_schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int32Array::from(vals)),
            ],
        )?)?;
        writer.close()?;

        let file_size = std::fs::metadata(&legacy_path)?.len();
        let loc = ObjectPath::from_filesystem_path(&legacy_path).unwrap();
        let legacy_paths = Arc::new(HashSet::from([loc.to_string()]));
        let pf = PartitionedFile::from(ObjectMeta {
            location: loc,
            last_modified: Default::default(),
            size: file_size,
            e_tag: None,
            version: None,
        });
        let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let provider = Arc::new(MockEvolutionTableProvider {
            schema: logical_schema,
            files: vec![pf],
            legacy_paths,
            default_score: 42,
            default_tag: Arc::from("legacy"),
            always_return_pushed_no: false,
            buffered_morselizer_calls: Arc::clone(&calls),
        });

        let mut stock_cfg = SessionConfig::new().with_target_partitions(4);
        stock_cfg.options_mut().execution.parquet.pushdown_filters = true;
        let stock = SessionContext::new_with_config(stock_cfg);
        stock.register_table("evo", Arc::clone(&provider) as _)?;
        stock
            .sql("SET datafusion.execution.morsel_mode = 'off'")
            .await?;

        let mut native_cfg = SessionConfig::new().with_target_partitions(4);
        native_cfg.options_mut().execution.parquet.pushdown_filters = true;
        let native = SessionContext::new_with_config(native_cfg);
        native.register_table("evo", provider)?;
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;

        let sql = "SELECT default_tag, COUNT(*) AS n, SUM(default_score) AS s \
                   FROM evo WHERE val > 50 AND default_score = 42 GROUP BY default_tag";
        let expected = stock.sql(sql).await?.collect().await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "EvolutionSource adaptive split parity mismatch"
        );
        assert!(
            calls.load(std::sync::atomic::Ordering::Relaxed) > 0,
            "expected create_buffered_morselizer hook to be invoked"
        );
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
        assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 1);
    }

    // 3. HashJoin with dynamic join filters pushed into a large 1-RG probe scan:
    //    400K-row 1-RG probe table joined against a selective 50-row build table
    //    on workers=4 with NO explicit ParquetSplitConfig -> splits cleanly with
    //    exact stock parity!
    {
        let probe_dir = TempDir::new()?;
        write_tsbs_like_parquet(
            &probe_dir.path().join("probe.parquet"),
            &[(0, 400_000)],
            true,
        )?;
        let build_dir = TempDir::new()?;
        let build_schema = Arc::new(Schema::new(vec![
            Field::new("bid", DataType::Int64, false),
            Field::new("weight", DataType::Int32, false),
        ]));
        let mut bw = ArrowWriter::try_new(
            File::create(build_dir.path().join("build.parquet"))?,
            Arc::clone(&build_schema),
            None,
        )?;
        let bids: Vec<i64> = (0..50).map(|i| 50_000 + i * 5_000).collect();
        let weights: Vec<i32> = (0..50).map(|i| (i + 1) * 10).collect();
        bw.write(&RecordBatch::try_new(
            Arc::clone(&build_schema),
            vec![
                Arc::new(Int64Array::from(bids)),
                Arc::new(Int32Array::from(weights)),
            ],
        )?)?;
        bw.close()?;

        for pushdown in [false, true] {
            let make_ctx = |mode: &str| {
                let probe_path = probe_dir.path().to_str().unwrap().to_owned();
                let build_path = build_dir.path().to_str().unwrap().to_owned();
                let mode = mode.to_owned();
                async move {
                    let mut cfg = SessionConfig::new().with_target_partitions(4);
                    cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
                    cfg.options_mut().execution.parquet.enable_page_index = true;
                    cfg.options_mut().execution.collect_statistics = false;
                    let ctx = SessionContext::new_with_config(cfg);
                    ctx.register_parquet(
                        "probe",
                        &probe_path,
                        ParquetReadOptions::default(),
                    )
                    .await?;
                    ctx.register_parquet(
                        "build",
                        &build_path,
                        ParquetReadOptions::default(),
                    )
                    .await?;
                    ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                        .await?;
                    Ok::<_, datafusion::error::DataFusionError>(ctx)
                }
            };

            let stock = make_ctx("off").await?;
            let native = make_ctx("required").await?;
            let sql = "SELECT p.host, COUNT(*) AS n, SUM(b.weight) AS w \
                       FROM probe p INNER JOIN build b ON p.id = b.bid \
                       GROUP BY p.host ORDER BY p.host";
            let expected = stock.sql(sql).await?.collect().await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "HashJoin + dynamic filter adaptive split parity mismatch (pushdown={pushdown})"
            );
            assert!(
                metric(plan.as_ref(), "parquet_split_row_groups") >= 1,
                "expected probe RG to split under HashJoin (pushdown={pushdown})"
            );
            assert!(
                metric(plan.as_ref(), "parquet_morsels_claimed") > 2,
                "expected > 2 morsels claimed across probe+build (pushdown={pushdown})"
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_wrapper_skipped_file_does_not_hang() -> Result<()> {
    // Regression test for WaitSplitWave hang: a wrapping FileSource may return
    // `Ok(None)` from `MorselPlanner::plan` for a file without ever calling
    // into `ParquetOpenState::record_file_pruned`. The remaining lane holding
    // a >256Ki-row RG must settle as soon as the sibling lane exits instead of
    // waiting forever.
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion_datasource::morsel::{MorselPlan, MorselPlanner, Morselizer};
    use object_store::ObjectMeta;
    use object_store::path::Path as ObjectPath;

    #[derive(Debug)]
    struct EmptySkipPlanner;
    impl MorselPlanner for EmptySkipPlanner {
        fn plan(self: Box<Self>) -> Result<Option<MorselPlan>> {
            Ok(None)
        }
    }

    #[derive(Debug)]
    struct SkippingWrapperMorselizer {
        inner: Box<dyn Morselizer>,
        skipped_path: String,
    }
    impl Morselizer for SkippingWrapperMorselizer {
        fn plan_file(&self, file: PartitionedFile) -> Result<Box<dyn MorselPlanner>> {
            if file.object_meta.location.as_ref() == self.skipped_path {
                return Ok(Box::new(EmptySkipPlanner));
            }
            self.inner.plan_file(file)
        }
    }

    #[derive(Debug)]
    struct SkippingWrapperSource {
        inner: ParquetSource,
        skipped_path: String,
    }
    impl datafusion::datasource::physical_plan::FileSource for SkippingWrapperSource {
        fn create_file_opener(
            &self,
            args: &datafusion::datasource::physical_plan::FileSourceArgs,
            partition: usize,
        ) -> Result<Arc<dyn datafusion_datasource::file_stream::FileOpener>> {
            self.inner.create_file_opener(args, partition)
        }
        fn inner_parquet_source(&self) -> Option<&dyn std::any::Any> {
            Some(&self.inner)
        }
        fn create_buffered_morselizer(
            &self,
            base_config: &datafusion::datasource::physical_plan::FileScanConfig,
            context: &Arc<datafusion::execution::TaskContext>,
            adaptive_context: Option<Arc<dyn std::any::Any + Send + Sync>>,
        ) -> Result<Option<Box<dyn Morselizer>>> {
            let Some(inner) =
                datafusion::datasource::physical_plan::FileSource::create_buffered_morselizer(
                    &self.inner,
                    base_config,
                    context,
                    adaptive_context,
                )?
            else {
                return Ok(None);
            };
            Ok(Some(Box::new(SkippingWrapperMorselizer {
                inner,
                skipped_path: self.skipped_path.clone(),
            })))
        }
        fn table_schema(&self) -> &datafusion_datasource::TableSchema {
            self.inner.table_schema()
        }
        fn filter(&self) -> Option<Arc<dyn datafusion::physical_plan::PhysicalExpr>> {
            self.inner.filter()
        }
        fn projection(
            &self,
        ) -> Option<&datafusion_physical_expr::projection::ProjectionExprs> {
            self.inner.projection()
        }
        fn metrics(
            &self,
        ) -> &datafusion::physical_plan::metrics::ExecutionPlanMetricsSet {
            self.inner.metrics()
        }
        fn file_type(&self) -> &str {
            "skipping_wrapper_parquet"
        }
        fn try_pushdown_projection(
            &self,
            projection: &datafusion_physical_expr::projection::ProjectionExprs,
        ) -> Result<Option<Arc<dyn datafusion::datasource::physical_plan::FileSource>>>
        {
            let Some(updated) = self.inner.try_pushdown_projection(projection)? else {
                return Ok(None);
            };
            Ok(Some(Arc::new(Self {
                inner: updated.downcast_ref::<ParquetSource>().unwrap().clone(),
                skipped_path: self.skipped_path.clone(),
            })))
        }
        fn apply_expressions(
            &self,
            f: &mut dyn FnMut(
                &Arc<dyn datafusion::physical_plan::PhysicalExpr>,
            )
                -> Result<datafusion::common::tree_node::TreeNodeRecursion>,
        ) -> Result<datafusion::common::tree_node::TreeNodeRecursion> {
            self.inner.apply_expressions(f)
        }
    }

    #[derive(Debug)]
    struct SkippingWrapperProvider {
        schema: Arc<Schema>,
        files: Vec<PartitionedFile>,
        skipped_path: String,
    }
    #[async_trait::async_trait]
    impl datafusion::catalog::TableProvider for SkippingWrapperProvider {
        fn schema(&self) -> Arc<Schema> {
            Arc::clone(&self.schema)
        }
        fn table_type(&self) -> datafusion::logical_expr::TableType {
            datafusion::logical_expr::TableType::Base
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let source = Arc::new(SkippingWrapperSource {
                inner: ParquetSource::new(Arc::clone(&self.schema)),
                skipped_path: self.skipped_path.clone(),
            });
            let config =
                FileScanConfigBuilder::new(ObjectStoreUrl::local_filesystem(), source)
                    .with_file_group(FileGroup::new(self.files.clone()))
                    .with_projection_indices(projection.cloned())?
                    .with_limit(limit)
                    .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("val", DataType::Int32, false),
    ]));
    let real_path = dir.path().join("real_300k.parquet");
    let skipped_path = dir.path().join("skipped_by_wrapper.parquet");
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(300_000))
        .set_data_page_row_count_limit(32_768)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&real_path)?,
        Arc::clone(&schema),
        Some(props),
    )?;
    let ids: Vec<i64> = (0..300_000).collect();
    let vals: Vec<i32> = ids.iter().map(|&i| (i % 97) as i32).collect();
    let expected_sum: i64 = vals.iter().map(|&v| i64::from(v)).sum();
    writer.write(&RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(ids)),
            Arc::new(Int32Array::from(vals)),
        ],
    )?)?;
    writer.close()?;
    // Create an empty placeholder file for the skipped entry (never opened by Parquet).
    File::create(&skipped_path)?;

    let real_loc = ObjectPath::from_filesystem_path(&real_path).unwrap();
    let skipped_loc = ObjectPath::from_filesystem_path(&skipped_path).unwrap();
    let files = vec![
        PartitionedFile::from(ObjectMeta {
            location: real_loc,
            last_modified: Default::default(),
            size: std::fs::metadata(&real_path)?.len(),
            e_tag: None,
            version: None,
        }),
        PartitionedFile::from(ObjectMeta {
            location: skipped_loc.clone(),
            last_modified: Default::default(),
            size: 0,
            e_tag: None,
            version: None,
        }),
    ];
    let provider = Arc::new(SkippingWrapperProvider {
        schema,
        files,
        skipped_path: skipped_loc.to_string(),
    });

    let cfg = SessionConfig::new().with_target_partitions(4);
    let ctx = SessionContext::new_with_config(cfg);
    ctx.register_table("evo", provider)?;
    ctx.sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;

    let plan = ctx
        .sql("SELECT COUNT(*) AS n, SUM(val) AS s FROM evo")
        .await?
        .create_physical_plan()
        .await?;
    let actual = timeout(
        Duration::from_secs(10),
        collect(Arc::clone(&plan), ctx.task_ctx()),
    )
    .await
    .expect("WaitSplitWave hung when wrapping FileSource skipped a file")?;
    assert_eq!(
        actual[0]
            .column(0)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        300_000
    );
    assert_eq!(
        actual[0]
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap()
            .value(0),
        expected_sum
    );
    assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
    assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 1);
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_remote_latency_store_batches_requests() -> Result<()>
{
    // Regression test for remote-store per-request latency: on a simulated
    // remote ObjectStore injecting 20ms latency per GET, a split row group must
    // batch/prefetch its slice ranges rather than issuing one sequential
    // get_byte_ranges request per slice.
    use bytes::Bytes;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use futures::stream::BoxStream;
    use object_store::local::LocalFileSystem;
    use object_store::path::Path as ObjectPath;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
        ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use url::Url;

    type FetchedRanges = Arc<Mutex<Vec<(String, Range<u64>)>>>;

    #[derive(Debug)]
    struct LatencyObjectStore {
        inner: Arc<LocalFileSystem>,
        latency: Duration,
        get_requests: Arc<AtomicUsize>,
        fetched_ranges: FetchedRanges,
    }

    impl std::fmt::Display for LatencyObjectStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "LatencyObjectStore({:?})", self.latency)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for LatencyObjectStore {
        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: PutPayload,
            _opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            unimplemented!()
        }
        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unimplemented!()
        }
        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if !options.head {
                self.get_requests.fetch_add(1, Ordering::Relaxed);
                if let Some(GetRange::Bounded(ref r)) = options.range {
                    self.fetched_ranges
                        .lock()
                        .push((location.to_string(), r.clone()));
                }
                tokio::time::sleep(self.latency).await;
            }
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            self.get_requests.fetch_add(1, Ordering::Relaxed);
            {
                let mut log = self.fetched_ranges.lock();
                for r in ranges {
                    log.push((location.to_string(), r.clone()));
                }
            }
            tokio::time::sleep(self.latency).await;
            self.inner.get_ranges(location, ranges).await
        }
        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            unimplemented!()
        }
        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: CopyOptions,
        ) -> object_store::Result<()> {
            unimplemented!()
        }
    }

    #[derive(Debug)]
    struct RemoteTableProvider {
        url: ObjectStoreUrl,
        schema: Arc<Schema>,
        files: Vec<PartitionedFile>,
    }
    #[async_trait::async_trait]
    impl datafusion::catalog::TableProvider for RemoteTableProvider {
        fn schema(&self) -> Arc<Schema> {
            Arc::clone(&self.schema)
        }
        fn table_type(&self) -> datafusion::logical_expr::TableType {
            datafusion::logical_expr::TableType::Base
        }
        fn supports_filters_pushdown(
            &self,
            filters: &[&datafusion::prelude::Expr],
        ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
            Ok(vec![
                datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
                filters.len()
            ])
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let source = Arc::new(ParquetSource::new(Arc::clone(&self.schema)));
            let config = FileScanConfigBuilder::new(self.url.clone(), source)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts_sec", DataType::Int64, false),
        Field::new("host", DataType::Utf8, false),
        Field::new("usage_user", DataType::Float64, false),
        Field::new("usage_system", DataType::Int32, true),
    ]));
    // 1 file x 4 large RGs x 300K rows = 1.2M rows (on workers=4, 4 RGs < 2*4 -> splits!)
    let multi_rg_path = dir.path().join("multi_rg.parquet");
    write_tsbs_like_parquet(
        &multi_rg_path,
        &[
            (0, 300_000),
            (300_000, 300_000),
            (600_000, 300_000),
            (900_000, 300_000),
        ],
        true,
    )?;
    // 1 file x 1 giant RG x 1M rows (TSBS single-RG pattern -> ~8 slices!)
    let single_rg_path = dir.path().join("single_1m.parquet");
    write_tsbs_like_parquet(&single_rg_path, &[(0, 1_000_000)], true)?;

    let local_fs = Arc::new(LocalFileSystem::new_with_prefix(dir.path())?);
    let latency = Duration::from_millis(20);
    let remote_url = ObjectStoreUrl::parse("mock://remote")?;

    let assert_no_duplicate_bytes = |ranges: &[(String, Range<u64>)], label: &str| {
        let mut by_file: std::collections::HashMap<&str, Vec<Range<u64>>> =
            std::collections::HashMap::new();
        for (path, r) in ranges {
            by_file.entry(path.as_str()).or_default().push(r.clone());
        }
        for (path, mut file_ranges) in by_file {
            file_ranges.sort_unstable_by_key(|r| (r.start, r.end));
            for win in file_ranges.windows(2) {
                assert!(
                    win[0].end <= win[1].start,
                    "{label}: duplicate/overlapping remote store fetch on {path}: {:?} and {:?}",
                    win[0],
                    win[1]
                );
            }
        }
    };

    let make_ctx = |mode: &str, pushdown: bool| {
        let local_fs = Arc::clone(&local_fs);
        let remote_url = remote_url.clone();
        let schema = Arc::clone(&schema);
        let multi_size = std::fs::metadata(&multi_rg_path).unwrap().len();
        let single_size = std::fs::metadata(&single_rg_path).unwrap().len();
        let mode = mode.to_owned();
        async move {
            let get_requests = Arc::new(AtomicUsize::new(0));
            let fetched_ranges = Arc::new(Mutex::new(Vec::<(String, Range<u64>)>::new()));
            let store = Arc::new(LatencyObjectStore {
                inner: local_fs,
                latency,
                get_requests: Arc::clone(&get_requests),
                fetched_ranges: Arc::clone(&fetched_ranges),
            });
            // Use 8 workers so 4 RGs in `multi_rg` (< 8 workers) still split
            // adaptively while 8+ RGs would stay unsplit.
            let mut cfg = SessionConfig::new().with_target_partitions(8);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_object_store(&Url::parse("mock://remote").unwrap(), store);
            ctx.sql("SET datafusion.runtime.metadata_cache_limit = '0'")
                .await?;
            ctx.register_table(
                "multi_rg",
                Arc::new(RemoteTableProvider {
                    url: remote_url.clone(),
                    schema: Arc::clone(&schema),
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: ObjectPath::from("multi_rg.parquet"),
                        last_modified: Default::default(),
                        size: multi_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.register_table(
                "single_rg",
                Arc::new(RemoteTableProvider {
                    url: remote_url,
                    schema,
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: ObjectPath::from("single_1m.parquet"),
                        last_modified: Default::default(),
                        size: single_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>((
                ctx,
                get_requests,
                fetched_ranges,
            ))
        }
    };

    for pushdown in [false, true] {
        let (stock, _, _) = make_ctx("off", pushdown).await?;
        let (native, native_reqs, native_ranges) = make_ctx("required", pushdown).await?;

        // Workload 1: 1 file x 4 RGs x 300K rows, GROUP BY (8+ split slices across 4 RGs)
        let sql_multi = "SELECT host, COUNT(*) AS n, MAX(usage_user) AS max_u FROM multi_rg GROUP BY host ORDER BY host";
        let expected = stock.sql(sql_multi).await?.collect().await?;
        native_reqs.store(0, Ordering::Relaxed);
        native_ranges.lock().clear();
        let plan = native.sql(sql_multi).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        let reqs_multi = native_reqs.load(Ordering::Relaxed);
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "remote multi_rg parity mismatch (pushdown={pushdown})"
        );
        let split_rgs = metric(plan.as_ref(), "parquet_split_row_groups");
        let split_slices = metric(plan.as_ref(), "parquet_split_slices");
        assert_eq!(split_rgs, 4);
        assert!(
            split_slices >= 8,
            "expected >= 8 slices, got {split_slices}"
        );
        // Must NOT issue one sequential GET per slice and must NEVER fetch any byte twice!
        assert!(
            reqs_multi <= split_slices,
            "expected total store GETs ({reqs_multi}) <= split_slices ({split_slices}) (pushdown={pushdown})"
        );
        assert_no_duplicate_bytes(
            &native_ranges.lock(),
            &format!("multi_rg pushdown={pushdown}"),
        );

        // Workload 1b: Plain multi-column aggregate on 1M-row RG (exercises
        // column-chunk boundaries with WorkUnitPrefetcher attached).
        let sql_plain_agg = "SELECT COUNT(*) AS n, MAX(usage_user) AS max_u, SUM(usage_system) AS sum_s FROM single_rg";
        let expected_agg = stock.sql(sql_plain_agg).await?.collect().await?;
        native_reqs.store(0, Ordering::Relaxed);
        native_ranges.lock().clear();
        let plan_agg = native
            .sql(sql_plain_agg)
            .await?
            .create_physical_plan()
            .await?;
        let actual_agg = collect(Arc::clone(&plan_agg), native.task_ctx()).await?;
        let reqs_agg = native_reqs.load(Ordering::Relaxed);
        assert_eq!(
            batches_to_sort_string(&actual_agg),
            batches_to_sort_string(&expected_agg),
            "remote single_rg plain agg parity mismatch (pushdown={pushdown})"
        );
        let agg_slices = metric(plan_agg.as_ref(), "parquet_split_slices");
        assert_eq!(metric(plan_agg.as_ref(), "parquet_split_row_groups"), 1);
        assert!(agg_slices >= 6);
        assert!(
            reqs_agg < agg_slices,
            "expected < {agg_slices} total GETs on single_rg plain agg (got {reqs_agg})"
        );
        assert_no_duplicate_bytes(
            &native_ranges.lock(),
            &format!("single_rg plain agg pushdown={pushdown}"),
        );

        // Workload 2: 1 file x 1 RG x 1M rows, TSBS groupby-orderby-limit (~8 slices)
        // `ts_sec < 1452400000` partially matches (~793K of 1M rows).
        let sql_tsbs = "SELECT (ts_sec / 60) * 60 AS minute, MAX(usage_user) AS max_u \
                        FROM single_rg WHERE ts_sec < 1452400000 \
                        GROUP BY minute ORDER BY minute DESC LIMIT 5";
        let expected_tsbs = stock.sql(sql_tsbs).await?.collect().await?;
        native_reqs.store(0, Ordering::Relaxed);
        native_ranges.lock().clear();
        let plan_tsbs = native.sql(sql_tsbs).await?.create_physical_plan().await?;
        let actual_tsbs = collect(Arc::clone(&plan_tsbs), native.task_ctx()).await?;
        let reqs_tsbs = native_reqs.load(Ordering::Relaxed);
        assert_eq!(
            batches_to_sort_string(&actual_tsbs),
            batches_to_sort_string(&expected_tsbs),
            "remote single_rg TSBS parity mismatch (pushdown={pushdown})"
        );
        if !pushdown {
            let tsbs_slices = metric(plan_tsbs.as_ref(), "parquet_split_slices");
            assert_eq!(metric(plan_tsbs.as_ref(), "parquet_split_row_groups"), 1);
            assert!(
                tsbs_slices >= 6,
                "expected >= 6 slices on 1M-row RG, got {tsbs_slices}"
            );
            assert!(
                reqs_tsbs < tsbs_slices,
                "plain batched prefetch should use < {tsbs_slices} total GETs (got {reqs_tsbs})"
            );
            assert_no_duplicate_bytes(&native_ranges.lock(), "single_rg tsbs plain");
        } else {
            // Issue #287 Case A: partially-matched remote RG with narrow
            // fixed-width Phase-2 payload (`usage_user`) splits in 1-phase
            // BulkDecode mode with RG-level coalesced prefetching and zero
            // Phase-2 GET amplification or duplicate byte downloads!
            let tsbs_slices = metric(plan_tsbs.as_ref(), "parquet_split_slices");
            assert_eq!(
                metric(plan_tsbs.as_ref(), "parquet_split_row_groups"),
                1,
                "remote partially-matched narrow RG must split in 1-phase BulkDecode mode"
            );
            assert_eq!(metric(plan_tsbs.as_ref(), "adaptive_bulk_decode_rgs"), 1);
            assert_eq!(metric(plan_tsbs.as_ref(), "adaptive_row_filter_rgs"), 0);
            assert!(
                tsbs_slices >= 6,
                "expected >= 6 slices on 1M-row RG, got {tsbs_slices}"
            );
            assert!(
                reqs_tsbs <= 6 && reqs_tsbs < tsbs_slices,
                "expected coalesced 1-phase BulkDecode split to use <= 6 and < {tsbs_slices} GETs (got {reqs_tsbs})"
            );
            assert_no_duplicate_bytes(
                &native_ranges.lock(),
                "single_rg tsbs pushdown=true",
            );

            // Also test the fully-matched RG path (TSBS RG 0: predicate matches
            // entire RG so `install_filter == false` -> zero Phase-2 GETs!),
            // verifying it DOES split on remote stores with < full_slices GETs
            // and zero duplicate bytes fetched!
            let sql_full = "SELECT (ts_sec / 60) * 60 AS minute, MAX(usage_user) AS max_u \
                            FROM single_rg WHERE ts_sec < 2000000000 \
                            GROUP BY minute ORDER BY minute DESC LIMIT 5";
            let expected_full = stock.sql(sql_full).await?.collect().await?;
            native_reqs.store(0, Ordering::Relaxed);
            native_ranges.lock().clear();
            let plan_full = native.sql(sql_full).await?.create_physical_plan().await?;
            let actual_full = collect(Arc::clone(&plan_full), native.task_ctx()).await?;
            let reqs_full = native_reqs.load(Ordering::Relaxed);
            assert_eq!(
                batches_to_sort_string(&actual_full),
                batches_to_sort_string(&expected_full),
                "remote fully-matched RG parity mismatch"
            );
            let full_slices = metric(plan_full.as_ref(), "parquet_split_slices");
            assert_eq!(metric(plan_full.as_ref(), "parquet_split_row_groups"), 1);
            assert!(full_slices >= 6);
            assert!(
                reqs_full < full_slices,
                "fully-matched split RG should batch prefetch in < {full_slices} GETs (got {reqs_full})"
            );
            assert_no_duplicate_bytes(
                &native_ranges.lock(),
                "single_rg fully_matched pushdown=true",
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_filtered_prefetch_tight_cap_multi_lane_no_fallback()
-> Result<()> {
    // Regression test for filtered-path prefetch headroom:
    // `AsyncRangeBroker::prefetch_ranges` must preserve `admitted_frontier_bytes`
    // across all active lanes so speculative Phase-1 prefetching can never
    // starve Phase-2 admission, cause slice-0 fallbacks to unsplit, or trigger
    // mid-RG `ResourcesExhausted` errors under tight `split_buffer_cap_bytes`.
    let dir = TempDir::new()?;
    let num_files = 6usize;
    for f in 0..num_files {
        write_tsbs_like_parquet(
            &dir.path().join(format!("part-{f:02}.parquet")),
            &[(f as i64 * 300_000, 300_000)],
            true,
        )?;
    }

    let make_ctx = |mode: &str, split_cfg: Option<ParquetSplitConfig>| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(12);
            cfg.options_mut().execution.parquet.pushdown_filters = true;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(sc) = split_cfg {
                cfg.set_extension(Arc::new(sc));
            }
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let sql = "SELECT host, COUNT(*) AS n, MAX(usage_user) AS max_u \
               FROM t WHERE usage_system > 30 GROUP BY host ORDER BY host";
    let stock = make_ctx("off", None).await?;
    let expected = stock.sql(sql).await?.collect().await?;

    // Run multiple rounds across tight split_buffer_cap_bytes (4 MiB & 8 MiB:
    // smaller than WorkUnitPrefetcher threshold so AsyncRangeBroker::prefetch_ranges
    // actively runs across concurrent file lanes on all 6 files < 9 threshold!).
    for cap_mib in [4usize, 8] {
        let split_cfg = ParquetSplitConfig {
            split_buffer_cap_bytes: cap_mib << 20,
            target_slice_rows: 65_536,
            ..ParquetSplitConfig::adaptive(12)
        };
        for round in 0..3 {
            let native = make_ctx("required", Some(split_cfg.clone())).await?;
            let plan = native.sql(sql).await?.create_physical_plan().await?;
            let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
            assert_eq!(
                batches_to_sort_string(&actual),
                batches_to_sort_string(&expected),
                "tight cap={cap_mib}MiB round={round} parity mismatch"
            );
            assert_eq!(
                metric(plan.as_ref(), "parquet_split_row_groups"),
                num_files,
                "every row group must split without fallback under cap={cap_mib}MiB round={round}"
            );
            assert!(
                metric(plan.as_ref(), "parquet_split_slices") >= num_files * 4,
                "expected multiple slices per RG under cap={cap_mib}MiB round={round}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_preserves_bulk_decode_fast_path_metrics()
-> Result<()> {
    // Regression test: split row groups in `FilteredBufferedReaders` must route
    // through `AdaptiveRowFilterContext::assign_rg` so zero-payload fast-path
    // BulkDecode and narrow-payload ForceBulk survive auto-splitting instead of
    // forcing every slice through RowFilter.
    let dir = TempDir::new()?;
    write_tsbs_like_parquet(
        &dir.path().join("bulk_split.parquet"),
        &[(0, 300_000), (300_000, 300_000)],
        true,
    )?;

    let make_ctx = |mode: &str, adaptive_cfg: Option<AdaptiveRowFilterConfig>| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(4);
            cfg.options_mut().execution.parquet.pushdown_filters = true;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(ac) = adaptive_cfg {
                cfg.set_extension(Arc::new(ac));
            }
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let stock = make_ctx("off", None).await?;
    let native = make_ctx("required", None).await?;

    // 1. Zero-payload fast-path BulkDecode: predicate column IS the only
    //    projected column -> must split both RGs AND preserve fast-path BulkDecode!
    let sql_fast_bulk = "SELECT SUM(usage_system) AS s FROM t WHERE usage_system > 10";
    let expected_fast = stock.sql(sql_fast_bulk).await?.collect().await?;
    let plan_fast = native
        .sql(sql_fast_bulk)
        .await?
        .create_physical_plan()
        .await?;
    let actual_fast = collect(Arc::clone(&plan_fast), native.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_fast),
        batches_to_sort_string(&expected_fast)
    );
    assert_eq!(metric(plan_fast.as_ref(), "parquet_split_row_groups"), 2);
    assert!(metric(plan_fast.as_ref(), "parquet_split_slices") >= 4);
    assert_eq!(
        metric(plan_fast.as_ref(), "adaptive_fast_path_bulk_rgs"),
        2,
        "zero-payload filtered split RGs must use fast-path BulkDecode"
    );
    assert_eq!(metric(plan_fast.as_ref(), "adaptive_bulk_decode_rgs"), 2);
    assert_eq!(metric(plan_fast.as_ref(), "adaptive_row_filter_rgs"), 0);

    // 2. Narrow static payload (`usage_user` 8B + `ts_sec` 8B in predicate vs
    //    `usage_system` 4B payload: 4*3 < 16) selects ForceBulk automatically
    //    and matches partially in both RGs -> must split both RGs AND run BulkDecode!
    let sql_narrow = "SELECT MAX(usage_user) AS mu, MAX(ts_sec) AS mt, SUM(usage_system) AS s \
                      FROM t WHERE usage_user > 25.0 AND (ts_sec % 100) > 10";
    let expected_narrow = stock.sql(sql_narrow).await?.collect().await?;
    let plan_narrow = native.sql(sql_narrow).await?.create_physical_plan().await?;
    let actual_narrow = collect(Arc::clone(&plan_narrow), native.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_narrow),
        batches_to_sort_string(&expected_narrow)
    );
    assert_eq!(metric(plan_narrow.as_ref(), "parquet_split_row_groups"), 2);
    assert!(metric(plan_narrow.as_ref(), "parquet_split_slices") >= 4);
    assert_eq!(
        metric(plan_narrow.as_ref(), "adaptive_bulk_decode_rgs"),
        2,
        "narrow-payload filtered split RGs must preserve BulkDecode"
    );
    assert_eq!(metric(plan_narrow.as_ref(), "adaptive_row_filter_rgs"), 0);

    // 3. Alternating mode across 2 split RGs exercises both RowFilter (1 RG,
    //    including scaled Auto Mask policy on dense predicates) and BulkDecode
    //    (1 RG) with exact parity against stock DataFusion.
    let sql_dense = "SELECT MAX(usage_user) AS m, SUM(usage_system) AS s \
                     FROM t WHERE usage_system > 50";
    let expected_dense = stock.sql(sql_dense).await?.collect().await?;
    let alt = make_ctx(
        "required",
        Some(AdaptiveRowFilterConfig {
            mode: AdaptiveRowFilterMode::AlternateForTest,
            ..Default::default()
        }),
    )
    .await?;
    let plan_alt = alt.sql(sql_dense).await?.create_physical_plan().await?;
    let actual_alt = collect(Arc::clone(&plan_alt), alt.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_alt),
        batches_to_sort_string(&expected_dense)
    );
    assert_eq!(metric(plan_alt.as_ref(), "parquet_split_row_groups"), 2);
    assert_eq!(metric(plan_alt.as_ref(), "adaptive_row_filter_rgs"), 1);
    assert_eq!(metric(plan_alt.as_ref(), "adaptive_bulk_decode_rgs"), 1);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_uncompressed_utf8_view_collect_releases_budget()
-> Result<()> {
    // Regression test: uncompressed plain-encoded Utf8 (and DataPage V2
    // incompressible pages written with `is_compressed=false`) decoded as
    // `Utf8View` must detach view data buffers so `collect()` retaining all
    // output batches never pins `TrackedBytes`/`SplitBufferLease` and triggers
    // `Parquet split buffer cap exhausted` or `MemoryPool` exhaustion.
    use arrow::array::AsArray;
    use datafusion::parquet::basic::Compression;
    use datafusion::parquet::file::properties::WriterVersion;

    let dir_uncompressed = TempDir::new()?;
    let dir_v2_snappy = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("s", DataType::Utf8, false),
    ]));
    let total_rows = 600_000usize;

    let write_high_card_file = |path: &std::path::Path,
                                version: WriterVersion,
                                compression: Compression|
     -> Result<()> {
        let props = WriterProperties::builder()
            .set_writer_version(version)
            .set_max_row_group_row_count(Some(total_rows))
            .set_write_batch_size(4096)
            .set_data_page_row_count_limit(32_768)
            .set_compression(compression)
            .set_dictionary_enabled(false)
            .set_statistics_enabled(EnabledStatistics::Page)
            .build();
        let mut writer =
            ArrowWriter::try_new(File::create(path)?, Arc::clone(&schema), Some(props))?;
        let mut offset = 0usize;
        while offset < total_rows {
            let chunk = (total_rows - offset).min(65_536);
            let ids: Vec<i64> = (offset as i64..(offset + chunk) as i64).collect();
            // High-entropy ~64-byte strings (non-inline > 12 bytes, incompressible
            // so DataPage V2 writes `is_compressed=false` even with SNAPPY).
            let strs: Vec<String> = ids
                .iter()
                .map(|&i| {
                    let h1 = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                    let h2 = h1.rotate_left(27).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                    let h3 = h2.rotate_left(31).wrapping_mul(0x94d0_49bb_1331_11eb);
                    format!("r{i:07}_{h1:016x}_{h2:016x}_{h3:016x}")
                })
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ids)),
                    Arc::new(StringArray::from(strs)),
                ],
            )?;
            writer.write(&batch)?;
            offset += chunk;
        }
        writer.close()?;
        Ok(())
    };

    write_high_card_file(
        &dir_uncompressed.path().join("uncompressed_600k.parquet"),
        WriterVersion::PARQUET_1_0,
        Compression::UNCOMPRESSED,
    )?;
    write_high_card_file(
        &dir_v2_snappy
            .path()
            .join("v2_snappy_incompressible.parquet"),
        WriterVersion::PARQUET_2_0,
        Compression::SNAPPY,
    )?;

    let make_ctx = |dir: &std::path::Path,
                    mode: &str,
                    pushdown: bool,
                    split_cfg: Option<ParquetSplitConfig>,
                    pool: Option<Arc<dyn MemoryPool>>| {
        let dir_path = dir.to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(4);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.parquet.schema_force_view_types = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(sc) = split_cfg {
                cfg.set_extension(Arc::new(sc));
            }
            let ctx = if let Some(pool) = pool {
                let rt = RuntimeEnvBuilder::new()
                    .with_memory_pool(pool)
                    .build_arc()?;
                SessionContext::new_with_config_rt(cfg, rt)
            } else {
                SessionContext::new_with_config(cfg)
            };
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let summarize = |batches: &[RecordBatch]| -> (usize, i64, u64) {
        let mut rows = 0usize;
        let mut id_sum = 0i64;
        let mut len_sum = 0u64;
        for b in batches {
            assert_eq!(b.column(1).data_type(), &DataType::Utf8View);
            let ids = b.column(0).as_any().downcast_ref::<Int64Array>().unwrap();
            let s = b.column(1).as_string_view();
            rows += b.num_rows();
            for row in 0..b.num_rows() {
                id_sum += ids.value(row);
                len_sum += s.value(row).len() as u64;
            }
        }
        (rows, id_sum, len_sum)
    };

    for (label, dir) in [
        ("uncompressed_v1", dir_uncompressed.path()),
        ("incompressible_v2_snappy", dir_v2_snappy.path()),
    ] {
        for pushdown in [false, true] {
            let sql = if pushdown {
                "SELECT id, s FROM t WHERE id >= 1000"
            } else {
                "SELECT id, s FROM t"
            };
            let stock = make_ctx(dir, "off", pushdown, None, None).await?;
            let expected = stock.sql(sql).await?.collect().await?;
            let expected_summary = summarize(&expected);

            // 1. Default adaptive config under a 32 MiB memory pool (smaller
            //    than the ~42 MiB uncompressed RG!): must split, collect all
            //    batches without error, match stock, and release pool to 0
            //    EVEN WHILE `actual` retains all batches!
            let pool_32m: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(32 << 20));
            let native_default =
                make_ctx(dir, "required", pushdown, None, Some(Arc::clone(&pool_32m)))
                    .await?;
            let plan = native_default
                .sql(sql)
                .await?
                .create_physical_plan()
                .await?;
            let actual = collect(Arc::clone(&plan), native_default.task_ctx()).await?;
            assert_eq!(
                pool_32m.reserved(),
                0,
                "{label} (pushdown={pushdown}, 32MiB pool): retained Utf8View batches pinned pool bytes"
            );
            assert_eq!(
                summarize(&actual),
                expected_summary,
                "{label} (pushdown={pushdown}, 32MiB pool) parity mismatch"
            );
            assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
            assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 1);

            // 2. Explicit small `split_buffer_cap_bytes` (16 MiB, well below the
            //    ~42 MiB RG!) retaining all collected batches: must split and
            //    succeed without `Parquet split buffer cap exhausted`.
            let pool_cap: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 << 20));
            let small_cap_cfg = ParquetSplitConfig {
                split_buffer_cap_bytes: 16 << 20,
                ..ParquetSplitConfig::adaptive(4)
            };
            let native_small_cap = make_ctx(
                dir,
                "required",
                pushdown,
                Some(small_cap_cfg),
                Some(Arc::clone(&pool_cap)),
            )
            .await?;
            let plan_cap = native_small_cap
                .sql(sql)
                .await?
                .create_physical_plan()
                .await?;
            let actual_cap =
                collect(Arc::clone(&plan_cap), native_small_cap.task_ctx()).await?;
            assert_eq!(
                pool_cap.reserved(),
                0,
                "{label} (pushdown={pushdown}, 16MiB cap): retained Utf8View batches pinned pool bytes"
            );
            assert_eq!(
                summarize(&actual_cap),
                expected_summary,
                "{label} (pushdown={pushdown}, 16MiB cap) parity mismatch"
            );
            assert_eq!(metric(plan_cap.as_ref(), "parquet_split_row_groups"), 1);
            assert!(metric(plan_cap.as_ref(), "parquet_morsels_claimed") > 1);
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn adaptive_intra_rg_splitting_equal_rgs_and_workers_guardrail() -> Result<()> {
    // Regression guardrail: when surviving row groups >= workers (e.g. 1 file
    // x 8 RGs x 1M rows on target_partitions=8), default auto-splitting must
    // NOT split (0% overhead). When workers > surviving RGs (target_partitions=16,
    // 8 < 16), it splits using the scan-wide slice budget (<= 4 * workers total
    // morsels rather than 4 * workers per RG).
    let dir = TempDir::new()?;
    let eight_rgs: Vec<(i64, usize)> =
        (0..8).map(|i| (i as i64 * 1_000_000, 1_000_000)).collect();
    write_tsbs_like_parquet(&dir.path().join("eight_1m_rgs.parquet"), &eight_rgs, true)?;

    let make_ctx = |mode: &str, workers: usize, pushdown: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(workers);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let sql = "SELECT SUM(CAST(usage_user * 100.0 AS BIGINT)) AS s, COUNT(*) AS n \
               FROM t WHERE usage_system > 10";

    for pushdown in [false, true] {
        let stock = make_ctx("off", 8, pushdown).await?;
        let expected = stock.sql(sql).await?.collect().await?;

        // 1. 8 surviving RGs on 8 workers -> must NOT split (parquet_split_row_groups == 0).
        let native_8 = make_ctx("required", 8, pushdown).await?;
        let plan_8 = native_8.sql(sql).await?.create_physical_plan().await?;
        let actual_8 = collect(Arc::clone(&plan_8), native_8.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual_8),
            batches_to_sort_string(&expected),
            "8 RGs on 8 workers parity mismatch (pushdown={pushdown})"
        );
        assert_eq!(
            metric(plan_8.as_ref(), "parquet_split_row_groups"),
            0,
            "8 RGs >= 8 workers must not auto-split (pushdown={pushdown})"
        );
        assert_eq!(metric(plan_8.as_ref(), "parquet_morsels_claimed"), 8);

        // 2. 8 surviving RGs on 16 workers (8 < 16) -> splits with scan-wide
        //    morsel cap <= 4 * 16 (64), NOT 4 * 16 per RG!
        let native_16 = make_ctx("required", 16, pushdown).await?;
        let plan_16 = native_16.sql(sql).await?.create_physical_plan().await?;
        let actual_16 = collect(Arc::clone(&plan_16), native_16.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual_16),
            batches_to_sort_string(&expected),
            "8 RGs on 16 workers parity mismatch (pushdown={pushdown})"
        );
        assert_eq!(metric(plan_16.as_ref(), "parquet_split_row_groups"), 8);
        let claimed_16 = metric(plan_16.as_ref(), "parquet_morsels_claimed");
        assert!(
            claimed_16 > 8 && claimed_16 <= 4 * 16,
            "expected 8 < parquet_morsels_claimed <= 64 for 8 RGs on 16 workers (got {claimed_16}, pushdown={pushdown})"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn adaptive_intra_rg_splitting_near_worker_count_guardrail() -> Result<()> {
    // Regression guardrail: when surviving row groups = workers - 1 (15 RGs on
    // 16 workers, >= 3/4 * workers), default auto-splitting must NOT split so
    // near-saturated scans pay zero splitting overhead.
    let dir = TempDir::new()?;
    let fifteen_rgs: Vec<(i64, usize)> =
        (0..15).map(|i| (i as i64 * 300_000, 300_000)).collect();
    write_tsbs_like_parquet(
        &dir.path().join("fifteen_300k_rgs.parquet"),
        &fifteen_rgs,
        true,
    )?;

    let make_ctx = |mode: &str, pushdown: bool| {
        let dir_path = dir.path().to_str().unwrap().to_owned();
        let mode = mode.to_owned();
        async move {
            let mut cfg = SessionConfig::new().with_target_partitions(16);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_parquet("t", &dir_path, ParquetReadOptions::default())
                .await?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>(ctx)
        }
    };

    let sql = "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t WHERE usage_system > 10";
    for pushdown in [false, true] {
        let stock = make_ctx("off", pushdown).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        let native = make_ctx("required", pushdown).await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "15 RGs on 16 workers parity mismatch (pushdown={pushdown})"
        );
        assert_eq!(
            metric(plan.as_ref(), "parquet_split_row_groups"),
            0,
            "15 RGs on 16 workers (>= 3/4 * workers) must not auto-split (pushdown={pushdown})"
        );
        assert_eq!(metric(plan.as_ref(), "parquet_morsels_claimed"), 15);
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_page_index_predicate_overlaps_prefetches()
-> Result<()> {
    // Regression test: a multi-RG split file with a page-index predicate that
    // attaches a `RowSelection` (even when `skipped_row_count() == 0`) must
    // still run `WorkUnitPrefetcher` so storage GETs overlap across row groups
    // in both pushdown modes. Selective page-index predicates must also skip
    // pruned pages without downloading whole column chunks.
    use bytes::Bytes;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use futures::stream::BoxStream;
    use object_store::local::LocalFileSystem;
    use object_store::path::Path as ObjectPath;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
        ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use std::ops::Range;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use url::Url;

    type RecordedRanges = Arc<Mutex<Vec<Range<u64>>>>;

    struct InFlightDec<'a>(&'a AtomicUsize);
    impl Drop for InFlightDec<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::AcqRel);
        }
    }

    #[derive(Debug)]
    struct ConcurrentTrackingStore {
        inner: Arc<LocalFileSystem>,
        latency: Duration,
        in_flight: Arc<AtomicUsize>,
        max_concurrent: Arc<AtomicUsize>,
        ranges: RecordedRanges,
    }

    impl std::fmt::Display for ConcurrentTrackingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "ConcurrentTrackingStore")
        }
    }

    impl ConcurrentTrackingStore {
        fn enter_get(&self) -> InFlightDec<'_> {
            let cur = self.in_flight.fetch_add(1, Ordering::AcqRel) + 1;
            self.max_concurrent.fetch_max(cur, Ordering::AcqRel);
            InFlightDec(&self.in_flight)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for ConcurrentTrackingStore {
        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: PutPayload,
            _opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            unimplemented!()
        }
        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unimplemented!()
        }
        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            let _guard = if !options.head {
                if let Some(GetRange::Bounded(ref r)) = options.range {
                    self.ranges.lock().push(r.clone());
                }
                let g = self.enter_get();
                tokio::time::sleep(self.latency).await;
                Some(g)
            } else {
                None
            };
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            {
                let mut log = self.ranges.lock();
                for r in ranges {
                    log.push(r.clone());
                }
            }
            let _guard = self.enter_get();
            tokio::time::sleep(self.latency).await;
            self.inner.get_ranges(location, ranges).await
        }
        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            unimplemented!()
        }
        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: CopyOptions,
        ) -> object_store::Result<()> {
            unimplemented!()
        }
    }

    #[derive(Debug)]
    struct OverlapTableProvider {
        url: ObjectStoreUrl,
        schema: Arc<Schema>,
        files: Vec<PartitionedFile>,
    }
    #[async_trait::async_trait]
    impl datafusion::catalog::TableProvider for OverlapTableProvider {
        fn schema(&self) -> Arc<Schema> {
            Arc::clone(&self.schema)
        }
        fn table_type(&self) -> datafusion::logical_expr::TableType {
            datafusion::logical_expr::TableType::Base
        }
        fn supports_filters_pushdown(
            &self,
            filters: &[&datafusion::prelude::Expr],
        ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
            Ok(vec![
                datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
                filters.len()
            ])
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let source = Arc::new(ParquetSource::new(Arc::clone(&self.schema)));
            let config = FileScanConfigBuilder::new(self.url.clone(), source)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("ts_sec", DataType::Int64, false),
        Field::new("host", DataType::Utf8, false),
        Field::new("usage_user", DataType::Float64, false),
        Field::new("usage_system", DataType::Int32, true),
    ]));
    // 1 file x 4 RGs x 300K rows = 1.2M rows (on 8 workers, 4 < 6 -> splits all 4 RGs).
    let file_path = dir.path().join("overlap_4rg.parquet");
    write_tsbs_like_parquet(
        &file_path,
        &[
            (0, 300_000),
            (300_000, 300_000),
            (600_000, 300_000),
            (900_000, 300_000),
        ],
        true,
    )?;
    let file_size = std::fs::metadata(&file_path)?.len();
    let local_fs = Arc::new(LocalFileSystem::new_with_prefix(dir.path())?);
    let url = ObjectStoreUrl::parse("mock://overlap")?;

    let make_ctx = |mode: &str, pushdown: bool, split_cfg: Option<ParquetSplitConfig>| {
        let local_fs = Arc::clone(&local_fs);
        let url = url.clone();
        let schema = Arc::clone(&schema);
        let mode = mode.to_owned();
        async move {
            let in_flight = Arc::new(AtomicUsize::new(0));
            let max_concurrent = Arc::new(AtomicUsize::new(0));
            let ranges: RecordedRanges = Arc::new(Mutex::new(Vec::new()));
            let store = Arc::new(ConcurrentTrackingStore {
                inner: local_fs,
                latency: Duration::from_millis(25),
                in_flight,
                max_concurrent: Arc::clone(&max_concurrent),
                ranges: Arc::clone(&ranges),
            });
            let mut cfg = SessionConfig::new().with_target_partitions(8);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(sc) = split_cfg {
                cfg.set_extension(Arc::new(sc));
            }
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_object_store(&Url::parse("mock://overlap").unwrap(), store);
            ctx.sql("SET datafusion.runtime.metadata_cache_limit = '0'")
                .await?;
            ctx.register_table(
                "t",
                Arc::new(OverlapTableProvider {
                    url,
                    schema,
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: ObjectPath::from("overlap_4rg.parquet"),
                        last_modified: Default::default(),
                        size: file_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>((ctx, max_concurrent, ranges))
        }
    };

    // 1. Page-index predicate matching EVERY page (`skipped_row_count() == 0`)
    //    across all 4 RGs: both pushdown modes MUST keep WorkUnitPrefetcher
    //    active so storage GETs overlap (`max_concurrent >= 2`) with zero
    //    duplicate bytes fetched!
    for (label, pushdown, split_cfg, sql) in [
        (
            "plain_page_index_match_all",
            false,
            None,
            "SELECT COUNT(*) AS n, MAX(usage_user) AS m \
             FROM t WHERE ts_sec >= 1451606400 AND usage_user > 50.0",
        ),
        (
            "pushdown_bulk_page_index_match_all",
            true,
            None,
            "SELECT COUNT(*) AS n, SUM(usage_system) AS s \
             FROM t WHERE ts_sec >= 1451606400 AND usage_system > 10",
        ),
        (
            "pushdown_rf_page_index_match_all",
            true,
            Some(ParquetSplitConfig::adaptive(8)),
            "SELECT COUNT(*) AS n, MAX(usage_user) AS m \
             FROM t WHERE id >= 0 AND usage_system > 10",
        ),
    ] {
        let (stock, _, _) = make_ctx("off", pushdown, None).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        let (native, max_conc, ranges) =
            make_ctx("required", pushdown, split_cfg).await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "{label}: parity mismatch"
        );
        assert_eq!(
            metric(plan.as_ref(), "parquet_split_row_groups"),
            4,
            "{label}: expected all 4 RGs to split"
        );
        let peak_conc = max_conc.load(Ordering::Acquire);
        assert!(
            peak_conc >= 2,
            "{label}: expected overlapping prefetched GETs (max_concurrent >= 2, got {peak_conc})"
        );
        let mut recorded = ranges.lock().clone();
        recorded.sort_unstable_by_key(|r| (r.start, r.end));
        for win in recorded.windows(2) {
            assert!(
                win[0].end <= win[1].start,
                "{label}: duplicate/overlapping fetch: {:?} and {:?}",
                win[0],
                win[1]
            );
        }
    }

    // 2. Selective page-index predicate (`id >= 0 AND id < 150000`, pruning
    //    RGs 1..3 and the second half of RG 0): selection-aware prefetcher
    //    must NOT download pruned pages (bytes fetched < unpruned RG 0 bytes).
    let sql_full_rg0 =
        "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t WHERE id >= 0 AND id < 300000";
    let sql_half_rg0 =
        "SELECT COUNT(*) AS n, MAX(usage_user) AS m FROM t WHERE id >= 0 AND id < 150000";
    let (stock, _, _) = make_ctx("off", false, None).await?;
    let expected_half = stock.sql(sql_half_rg0).await?.collect().await?;
    let (native_full, _, ranges_full) = make_ctx("required", false, None).await?;
    let _ = native_full.sql(sql_full_rg0).await?.collect().await?;
    let full_rg0_bytes: u64 = ranges_full.lock().iter().map(|r| r.end - r.start).sum();

    let (native_half, _, ranges_half) = make_ctx("required", false, None).await?;
    let plan_half = native_half
        .sql(sql_half_rg0)
        .await?
        .create_physical_plan()
        .await?;
    let actual_half = collect(Arc::clone(&plan_half), native_half.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_half),
        batches_to_sort_string(&expected_half)
    );
    let half_rg0_bytes: u64 = ranges_half.lock().iter().map(|r| r.end - r.start).sum();
    assert!(
        half_rg0_bytes < full_rg0_bytes * 3 / 4,
        "selection-aware prefetcher must skip pruned pages (half={half_rg0_bytes} B vs full={full_rg0_bytes} B)"
    );

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn adaptive_intra_rg_splitting_large_selection_spans_over_16mib_no_duplicate_reads()
-> Result<()> {
    // Regression test: when a partial page-index selection leaves > 16 MiB of
    // surviving pages in a single column (exceeding WorkUnitPrefetcher's 16 MiB
    // `chunk_bytes` span cap) with non-power-of-two page sizes, slice requests
    // coalesced across the 16 MiB span boundary must be served by joining
    // adjacent prefetched spans with ZERO duplicate/overlapping store reads.
    use bytes::Bytes;
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::parquet::basic::Compression;
    use futures::stream::BoxStream;
    use object_store::local::LocalFileSystem;
    use object_store::path::Path as ObjectPath;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
        ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
    };
    use std::ops::Range;
    use url::Url;

    type RecordedRanges = Arc<Mutex<Vec<Range<u64>>>>;

    #[derive(Debug)]
    struct RangeRecordingStore {
        inner: Arc<LocalFileSystem>,
        ranges: RecordedRanges,
    }

    impl std::fmt::Display for RangeRecordingStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RangeRecordingStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for RangeRecordingStore {
        async fn put_opts(
            &self,
            _location: &ObjectPath,
            _payload: PutPayload,
            _opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            unimplemented!()
        }
        async fn put_multipart_opts(
            &self,
            _location: &ObjectPath,
            _opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            unimplemented!()
        }
        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if !options.head
                && let Some(GetRange::Bounded(ref r)) = options.range
            {
                self.ranges.lock().push(r.clone());
            }
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            {
                let mut log = self.ranges.lock();
                for r in ranges {
                    log.push(r.clone());
                }
            }
            self.inner.get_ranges(location, ranges).await
        }
        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        fn delete_stream(
            &self,
            _locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            unimplemented!()
        }
        async fn copy_opts(
            &self,
            _from: &ObjectPath,
            _to: &ObjectPath,
            _options: CopyOptions,
        ) -> object_store::Result<()> {
            unimplemented!()
        }
    }

    #[derive(Debug)]
    struct LargeSpanProvider {
        url: ObjectStoreUrl,
        schema: Arc<Schema>,
        files: Vec<PartitionedFile>,
    }
    #[async_trait::async_trait]
    impl datafusion::catalog::TableProvider for LargeSpanProvider {
        fn schema(&self) -> Arc<Schema> {
            Arc::clone(&self.schema)
        }
        fn table_type(&self) -> datafusion::logical_expr::TableType {
            datafusion::logical_expr::TableType::Base
        }
        fn supports_filters_pushdown(
            &self,
            filters: &[&datafusion::prelude::Expr],
        ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
            Ok(vec![
                datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
                filters.len()
            ])
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let source = Arc::new(ParquetSource::new(Arc::clone(&self.schema)));
            let config = FileScanConfigBuilder::new(self.url.clone(), source)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    let dir = TempDir::new()?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("v", DataType::Int64, false),
    ]));
    // 3M rows x 8B = 24 MB per column; non-power-of-two ~50 KB pages (6250 rows)
    // so pages deliberately misalign with both 1 MiB and 16 MiB span limits.
    let total_rows = 3_000_000usize;
    let file_path = dir.path().join("large_non_pow2_pages.parquet");
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(total_rows))
        .set_write_batch_size(1250)
        .set_data_page_row_count_limit(6250)
        .set_data_page_size_limit(50_000)
        .set_compression(Compression::UNCOMPRESSED)
        .set_dictionary_enabled(false)
        .set_statistics_enabled(EnabledStatistics::Page)
        .build();
    let mut writer = ArrowWriter::try_new(
        File::create(&file_path)?,
        Arc::clone(&schema),
        Some(props),
    )?;
    let mut offset = 0usize;
    while offset < total_rows {
        let chunk = (total_rows - offset).min(100_000);
        let ids: Vec<i64> = (offset as i64..(offset + chunk) as i64).collect();
        let vals: Vec<i64> = ids.iter().map(|&i| (i * 7 + 3) % 10_000).collect();
        writer.write(&RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ids)),
                Arc::new(Int64Array::from(vals)),
            ],
        )?)?;
        offset += chunk;
    }
    writer.close()?;

    let file_size = std::fs::metadata(&file_path)?.len();
    let local_fs = Arc::new(LocalFileSystem::new_with_prefix(dir.path())?);
    let url = ObjectStoreUrl::parse("mock://largespan")?;

    let make_ctx = |mode: &str, pushdown: bool, split_cfg: Option<ParquetSplitConfig>| {
        let local_fs = Arc::clone(&local_fs);
        let url = url.clone();
        let schema = Arc::clone(&schema);
        let mode = mode.to_owned();
        async move {
            let ranges: RecordedRanges = Arc::new(Mutex::new(Vec::new()));
            let store = Arc::new(RangeRecordingStore {
                inner: local_fs,
                ranges: Arc::clone(&ranges),
            });
            let mut cfg = SessionConfig::new().with_target_partitions(8);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(sc) = split_cfg {
                cfg.set_extension(Arc::new(sc));
            }
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_object_store(&Url::parse("mock://largespan").unwrap(), store);
            ctx.sql("SET datafusion.runtime.metadata_cache_limit = '0'")
                .await?;
            ctx.register_table(
                "t",
                Arc::new(LargeSpanProvider {
                    url,
                    schema,
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: ObjectPath::from("large_non_pow2_pages.parquet"),
                        last_modified: Default::default(),
                        size: file_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>((ctx, ranges))
        }
    };

    // Partial page-index selection leaving 2.6M rows (~20.8 MB > 16 MiB) of
    // surviving pages in EACH of `id` and `v`!
    let sql =
        "SELECT SUM(v) AS s, COUNT(*) AS n FROM t WHERE id >= 200000 AND id < 2800000";
    for (label, pushdown, split_cfg) in [
        ("plain_over_16mib", false, None),
        (
            "pushdown_over_16mib",
            true,
            Some(ParquetSplitConfig::adaptive(8)),
        ),
    ] {
        let (stock, _) = make_ctx("off", pushdown, None).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        let (native, ranges) = make_ctx("required", pushdown, split_cfg).await?;
        let plan = native.sql(sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "{label}: parity mismatch"
        );
        assert_eq!(metric(plan.as_ref(), "parquet_split_row_groups"), 1);
        assert!(metric(plan.as_ref(), "parquet_morsels_claimed") > 1);
        let mut recorded = ranges.lock().clone();
        let total_bytes: u64 = recorded.iter().map(|r| r.end - r.start).sum();
        assert!(
            total_bytes > 32 * 1024 * 1024,
            "{label}: expected > 32 MiB fetched across both >16 MiB columns (got {total_bytes} B)"
        );
        recorded.sort_unstable_by_key(|r| (r.start, r.end));
        for win in recorded.windows(2) {
            assert!(
                win[0].end <= win[1].start,
                "{label}: duplicate/overlapping store read across >16 MiB span boundary: {:?} and {:?}",
                win[0],
                win[1]
            );
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 8)]
async fn adaptive_remote_splits_partially_matched_rgs_narrow_wide_and_concurrent()
-> Result<()> {
    // Regression test for issue #287:
    // Large partially-matched (`RowFilter`) row groups on non-`file://` (remote)
    // object stores must split adaptively instead of falling back to 1 core:
    // - Case A (narrow fixed-width Phase-2 payload): splits in 1-phase BulkDecode
    //   with coalesced batched GETs and zero Phase-2 amplification.
    // - Case B (wide string Phase-2 payload on giant >= 1M-row RG): splits in
    //   two-phase RowFilter with coarse >= 512 Ki slices and zero duplicate bytes,
    //   while smaller (< 1M-row) wide remote two-phase RGs stay unsplit.
    // - Concurrency: split slices from a single large partially-matched remote RG
    //   execute concurrently across multiple workers without head-of-line blocking.
    use bytes::Bytes;
    use datafusion::arrow::array::{Float64Array, StringArray};
    use datafusion::datasource::listing::PartitionedFile;
    use datafusion::datasource::physical_plan::{
        FileGroup, FileScanConfigBuilder, ParquetSource,
    };
    use datafusion::datasource::source::DataSourceExec;
    use datafusion::execution::object_store::ObjectStoreUrl;
    use datafusion::parquet::basic::Compression;
    use futures::stream::BoxStream;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use object_store::{
        CopyOptions, GetOptions, GetRange, GetResult, ListResult, MultipartUpload,
        ObjectMeta, ObjectStore, ObjectStoreExt, PutMultipartOptions, PutOptions,
        PutPayload, PutResult,
    };
    use std::ops::Range;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::ThreadId;
    use url::Url;

    type RangeLog = Arc<Mutex<Vec<(String, Range<u64>)>>>;

    #[derive(Debug)]
    struct CountingMemStore {
        inner: Arc<InMemory>,
        get_requests: Arc<AtomicUsize>,
        fetched_ranges: RangeLog,
    }

    impl std::fmt::Display for CountingMemStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingMemStore")
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingMemStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> object_store::Result<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }
        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: PutMultipartOptions,
        ) -> object_store::Result<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }
        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> object_store::Result<GetResult> {
            if !options.head {
                self.get_requests.fetch_add(1, Ordering::Relaxed);
                if let Some(GetRange::Bounded(ref r)) = options.range {
                    self.fetched_ranges
                        .lock()
                        .push((location.to_string(), r.clone()));
                }
            }
            self.inner.get_opts(location, options).await
        }
        async fn get_ranges(
            &self,
            location: &ObjectPath,
            ranges: &[Range<u64>],
        ) -> object_store::Result<Vec<Bytes>> {
            self.get_requests.fetch_add(1, Ordering::Relaxed);
            {
                let mut log = self.fetched_ranges.lock();
                for r in ranges {
                    log.push((location.to_string(), r.clone()));
                }
            }
            self.inner.get_ranges(location, ranges).await
        }
        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list(prefix)
        }
        fn list_with_offset(
            &self,
            prefix: Option<&ObjectPath>,
            offset: &ObjectPath,
        ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
            self.inner.list_with_offset(prefix, offset)
        }
        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> object_store::Result<ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }
        fn delete_stream(
            &self,
            locations: BoxStream<'static, object_store::Result<ObjectPath>>,
        ) -> BoxStream<'static, object_store::Result<ObjectPath>> {
            self.inner.delete_stream(locations)
        }
        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[derive(Debug)]
    struct MemParquetProvider {
        url: ObjectStoreUrl,
        schema: Arc<Schema>,
        files: Vec<PartitionedFile>,
    }
    #[async_trait::async_trait]
    impl datafusion::catalog::TableProvider for MemParquetProvider {
        fn schema(&self) -> Arc<Schema> {
            Arc::clone(&self.schema)
        }
        fn table_type(&self) -> datafusion::logical_expr::TableType {
            datafusion::logical_expr::TableType::Base
        }
        fn supports_filters_pushdown(
            &self,
            filters: &[&datafusion::prelude::Expr],
        ) -> Result<Vec<datafusion::logical_expr::TableProviderFilterPushDown>> {
            Ok(vec![
                datafusion::logical_expr::TableProviderFilterPushDown::Inexact;
                filters.len()
            ])
        }
        async fn scan(
            &self,
            _state: &dyn datafusion::catalog::Session,
            projection: Option<&Vec<usize>>,
            _filters: &[datafusion::prelude::Expr],
            limit: Option<usize>,
        ) -> Result<Arc<dyn ExecutionPlan>> {
            let source = Arc::new(ParquetSource::new(Arc::clone(&self.schema)));
            let config = FileScanConfigBuilder::new(self.url.clone(), source)
                .with_file_group(FileGroup::new(self.files.clone()))
                .with_projection_indices(projection.cloned())?
                .with_limit(limit)
                .build();
            Ok(DataSourceExec::from_data_source(config))
        }
    }

    let assert_no_duplicate_ranges = |ranges: &[(String, Range<u64>)], label: &str| {
        let mut by_file: std::collections::HashMap<&str, Vec<Range<u64>>> =
            std::collections::HashMap::new();
        for (path, r) in ranges {
            by_file.entry(path.as_str()).or_default().push(r.clone());
        }
        for (path, mut file_ranges) in by_file {
            file_ranges.sort_unstable_by_key(|r| (r.start, r.end));
            for win in file_ranges.windows(2) {
                assert!(
                    win[0].end <= win[1].start,
                    "{label}: duplicate/overlapping remote GET on {path}: {:?} and {:?}",
                    win[0],
                    win[1]
                );
            }
        }
    };

    let build_narrow_parquet = |schema: &Arc<Schema>,
                                rg_specs: &[(i64, usize)]|
     -> Result<Bytes> {
        let mut buf = Vec::new();
        let max_rg = rg_specs.iter().map(|&(_, n)| n).max().unwrap_or(1);
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(max_rg))
            .set_write_batch_size(8_192)
            .set_data_page_row_count_limit(16_384)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_compression(Compression::SNAPPY)
            .build();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(schema), Some(props))?;
        for &(base_ts, num_rows) in rg_specs {
            let mut written = 0usize;
            while written < num_rows {
                let chunk = (num_rows - written).min(65_536);
                let start = base_ts + written as i64;
                let ts: Vec<i64> = (start..start + chunk as i64).collect();
                let usage: Vec<f64> = ts
                    .iter()
                    .map(|&t| ((t * 17 + 13) % 10_000) as f64 / 100.0)
                    .collect();
                writer.write(&RecordBatch::try_new(
                    Arc::clone(schema),
                    vec![
                        Arc::new(Int64Array::from(ts)),
                        Arc::new(Float64Array::from(usage)),
                    ],
                )?)?;
                written += chunk;
            }
            writer.flush()?;
        }
        writer.close()?;
        Ok(Bytes::from(buf))
    };

    let build_wide_parquet = |schema: &Arc<Schema>, num_rows: usize| -> Result<Bytes> {
        let mut buf = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(num_rows))
            .set_write_batch_size(8_192)
            .set_data_page_row_count_limit(32_768)
            .set_statistics_enabled(EnabledStatistics::Page)
            .set_dictionary_enabled(false)
            .set_compression(Compression::SNAPPY)
            .build();
        let mut writer = ArrowWriter::try_new(&mut buf, Arc::clone(schema), Some(props))?;
        let mut written = 0usize;
        while written < num_rows {
            let chunk = (num_rows - written).min(65_536);
            let ts: Vec<i64> = (written as i64..(written + chunk) as i64).collect();
            let titles: Vec<String> = ts
                .iter()
                .map(|&i| format!("article-title-{:08}-{}", i, i % 97))
                .collect();
            let urls: Vec<String> = ts
                .iter()
                .map(|&i| {
                    format!("https://example.org/p/{}/section/{:06}/item", i % 53, i)
                })
                .collect();
            let bodies: Vec<String> = ts
                .iter()
                .map(|&i| {
                    format!(
                        "payload-body-content-row-{i:08}-padding-data-for-wide-column"
                    )
                })
                .collect();
            writer.write(&RecordBatch::try_new(
                Arc::clone(schema),
                vec![
                    Arc::new(Int64Array::from(ts)),
                    Arc::new(StringArray::from(titles)),
                    Arc::new(StringArray::from(urls)),
                    Arc::new(StringArray::from(bodies)),
                ],
            )?)?;
            written += chunk;
        }
        writer.close()?;
        Ok(Bytes::from(buf))
    };

    let mem = Arc::new(InMemory::new());
    let narrow_schema = Arc::new(Schema::new(vec![
        Field::new("ts_sec", DataType::Int64, false),
        Field::new("usage_user", DataType::Float64, false),
    ]));
    let wide_schema = Arc::new(Schema::new(vec![
        Field::new("ts_sec", DataType::Int64, false),
        Field::new("title", DataType::Utf8, false),
        Field::new("url", DataType::Utf8, false),
        Field::new("body", DataType::Utf8, false),
    ]));

    let mut tsbs_files = Vec::new();
    for (idx, base_ts) in [0i64, 500_000, 1_000_000, 1_500_000]
        .into_iter()
        .enumerate()
    {
        let data = build_narrow_parquet(&narrow_schema, &[(base_ts, 500_000)])?;
        let size = data.len() as u64;
        let path = ObjectPath::from(format!("tsbs_{idx}.parquet"));
        mem.put(&path, PutPayload::from_bytes(data)).await?;
        tsbs_files.push(PartitionedFile::from(ObjectMeta {
            location: path,
            last_modified: Default::default(),
            size,
            e_tag: None,
            version: None,
        }));
    }

    // Single file containing 2 fully-matched RGs + 1 partially-matched RG
    let mixed_data = build_narrow_parquet(
        &narrow_schema,
        &[(0, 500_000), (500_000, 500_000), (1_000_000, 500_000)],
    )?;
    let mixed_size = mixed_data.len() as u64;
    let mixed_path = ObjectPath::from("mixed_3rg.parquet");
    mem.put(&mixed_path, PutPayload::from_bytes(mixed_data))
        .await?;

    // Single giant partially-matched RG (1.2M rows) for concurrency test
    let single_narrow_data = build_narrow_parquet(&narrow_schema, &[(0, 1_200_000)])?;
    let single_narrow_size = single_narrow_data.len() as u64;
    let single_narrow_path = ObjectPath::from("single_narrow_1200k.parquet");
    mem.put(
        &single_narrow_path,
        PutPayload::from_bytes(single_narrow_data),
    )
    .await?;

    // Giant wide string RG (1.2M rows -> Case B two-phase split)
    let wide_giant_data = build_wide_parquet(&wide_schema, 1_200_000)?;
    let wide_giant_size = wide_giant_data.len() as u64;
    let wide_giant_path = ObjectPath::from("wide_giant_1200k.parquet");
    mem.put(&wide_giant_path, PutPayload::from_bytes(wide_giant_data))
        .await?;

    // Medium wide string RG (300K rows < 1M -> stays unsplit on remote two-phase)
    let wide_med_data = build_wide_parquet(&wide_schema, 300_000)?;
    let wide_med_size = wide_med_data.len() as u64;
    let wide_med_path = ObjectPath::from("wide_med_300k.parquet");
    mem.put(&wide_med_path, PutPayload::from_bytes(wide_med_data))
        .await?;

    let mem_url = ObjectStoreUrl::parse("mem://remote-split-test")?;

    let make_ctx = |mode: &str, workers: usize, metrics: Option<Arc<MorselMetrics>>| {
        let mem = Arc::clone(&mem);
        let mem_url = mem_url.clone();
        let narrow_schema = Arc::clone(&narrow_schema);
        let wide_schema = Arc::clone(&wide_schema);
        let tsbs_files = tsbs_files.clone();
        let mixed_path = mixed_path.clone();
        let single_narrow_path = single_narrow_path.clone();
        let wide_giant_path = wide_giant_path.clone();
        let wide_med_path = wide_med_path.clone();
        let mode = mode.to_owned();
        async move {
            let get_requests = Arc::new(AtomicUsize::new(0));
            let fetched_ranges: RangeLog = Arc::new(Mutex::new(Vec::new()));
            let store = Arc::new(CountingMemStore {
                inner: mem,
                get_requests: Arc::clone(&get_requests),
                fetched_ranges: Arc::clone(&fetched_ranges),
            });
            let mut cfg = SessionConfig::new().with_target_partitions(workers);
            cfg.options_mut().execution.parquet.pushdown_filters = true;
            cfg.options_mut().execution.parquet.enable_page_index = true;
            cfg.options_mut().execution.collect_statistics = false;
            if let Some(m) = metrics {
                cfg.set_extension(m);
            }
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_object_store(
                &Url::parse("mem://remote-split-test").unwrap(),
                store,
            );
            ctx.sql("SET datafusion.runtime.metadata_cache_limit = '0'")
                .await?;
            ctx.register_table(
                "tsbs_4f",
                Arc::new(MemParquetProvider {
                    url: mem_url.clone(),
                    schema: Arc::clone(&narrow_schema),
                    files: tsbs_files,
                }),
            )?;
            ctx.register_table(
                "mixed_3rg",
                Arc::new(MemParquetProvider {
                    url: mem_url.clone(),
                    schema: Arc::clone(&narrow_schema),
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: mixed_path,
                        last_modified: Default::default(),
                        size: mixed_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.register_table(
                "single_narrow",
                Arc::new(MemParquetProvider {
                    url: mem_url.clone(),
                    schema: narrow_schema,
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: single_narrow_path,
                        last_modified: Default::default(),
                        size: single_narrow_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.register_table(
                "wide_giant",
                Arc::new(MemParquetProvider {
                    url: mem_url.clone(),
                    schema: Arc::clone(&wide_schema),
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: wide_giant_path,
                        last_modified: Default::default(),
                        size: wide_giant_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.register_table(
                "wide_med",
                Arc::new(MemParquetProvider {
                    url: mem_url,
                    schema: wide_schema,
                    files: vec![PartitionedFile::from(ObjectMeta {
                        location: wide_med_path,
                        last_modified: Default::default(),
                        size: wide_med_size,
                        e_tag: None,
                        version: None,
                    })],
                }),
            )?;
            ctx.sql(&format!("SET datafusion.execution.morsel_mode = '{mode}'"))
                .await?;
            Ok::<_, datafusion::error::DataFusionError>((
                ctx,
                get_requests,
                fetched_ranges,
            ))
        }
    };

    // --- Part 1: TSBS groupby-orderby-limit (2 fully-matched + 1 partially-matched) ---
    // Case A: narrow fixed-width payload splits in 1-phase BulkDecode on remote store!
    let (stock16, stock16_reqs, _) = make_ctx("off", 16, None).await?;
    for (table, max_expected_gets, label) in [
        (
            "tsbs_4f",
            16usize, // 4 files * (footer + page index + 1 coalesced data GET)
            "4-file TSBS shape (2 full + 1 partial + 1 pruned)",
        ),
        (
            "mixed_3rg",
            8usize, // 1 file: footer + page index + <= 3 coalesced RG data GETs (< 11 slices!)
            "1-file mixed 3-RG shape (2 full + 1 partial)",
        ),
    ] {
        let sql = format!(
            "SELECT (ts_sec / 60) * 60 AS minute, MAX(usage_user) AS max_u \
             FROM {table} WHERE ts_sec < 1300000 \
             GROUP BY minute ORDER BY minute DESC LIMIT 10"
        );
        stock16_reqs.store(0, Ordering::Relaxed);
        let expected = stock16.sql(&sql).await?.collect().await?;
        let stock_gets = stock16_reqs.load(Ordering::Relaxed);
        let metrics = Arc::new(MorselMetrics::default());
        let (native, reqs, ranges) =
            make_ctx("required", 16, Some(Arc::clone(&metrics))).await?;
        let plan = native.sql(&sql).await?.create_physical_plan().await?;
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(
            batches_to_sort_string(&actual),
            batches_to_sort_string(&expected),
            "{label}: parity mismatch"
        );
        assert_eq!(
            metric(plan.as_ref(), "parquet_split_row_groups"),
            3,
            "{label}: all 3 large surviving RGs (2 full + 1 partial) must split"
        );
        assert_eq!(
            metric(plan.as_ref(), "adaptive_bulk_decode_rgs"),
            1,
            "{label}: partially-matched narrow RG must run 1-phase BulkDecode"
        );
        assert_eq!(
            metric(plan.as_ref(), "adaptive_row_filter_rgs"),
            0,
            "{label}: partially-matched narrow RG must not fall back to two-phase RowFilter"
        );
        let slices = metric(plan.as_ref(), "parquet_split_slices");
        let claimed = metric(plan.as_ref(), "parquet_morsels_claimed");
        assert!(
            slices >= 9 && claimed >= 9,
            "{label}: expected >= 9 split slices/claims, got slices={slices}, claimed={claimed}"
        );
        let total_gets = reqs.load(Ordering::Relaxed);
        assert!(
            total_gets <= max_expected_gets && total_gets <= stock_gets + 4,
            "{label}: expected coalesced remote GETs ({total_gets}) <= {max_expected_gets} and <= stock_gets+4 ({stock_gets}+4) for {slices} slices"
        );
        assert_no_duplicate_ranges(&ranges.lock(), label);
        let runs = metrics.take_runs();
        let active_workers = runs
            .iter()
            .flat_map(|r| r.iter())
            .filter(|m| m.value().name() == "morsels_claimed" && m.value().as_usize() > 0)
            .count();
        assert!(
            active_workers > 1,
            "{label}: expected multi-worker execution, got active_workers={active_workers}"
        );
    }

    // --- Part 2: Wide string payload on giant remote RG (Case B: two-phase RowFilter) ---
    let sql_wide_giant = "SELECT COUNT(*) AS n, MIN(title) AS min_t, MAX(url) AS max_u \
                          FROM wide_giant WHERE ts_sec < 900000";
    let expected_wide = stock16.sql(sql_wide_giant).await?.collect().await?;
    let (native_wide, wide_reqs, wide_ranges) = make_ctx("required", 16, None).await?;
    let plan_wide = native_wide
        .sql(sql_wide_giant)
        .await?
        .create_physical_plan()
        .await?;
    let actual_wide = collect(Arc::clone(&plan_wide), native_wide.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_wide),
        batches_to_sort_string(&expected_wide),
        "wide_giant parity mismatch"
    );
    assert_eq!(
        metric(plan_wide.as_ref(), "parquet_split_row_groups"),
        1,
        "giant (>= 1M-row) wide partially-matched remote RG must split in two-phase mode"
    );
    assert_eq!(
        metric(plan_wide.as_ref(), "adaptive_row_filter_rgs"),
        1,
        "wide string payload must stay on two-phase RowFilter (not BulkDecode)"
    );
    assert_eq!(
        metric(plan_wide.as_ref(), "adaptive_bulk_decode_rgs"),
        0,
        "wide string payload must not switch to BulkDecode"
    );
    let wide_slices = metric(plan_wide.as_ref(), "parquet_split_slices");
    assert!(
        (2..=4).contains(&wide_slices),
        "expected coarse (>= 512 Ki) remote two-phase slices on 1.2M-row RG (2..=4), got {wide_slices}"
    );
    let wide_gets = wide_reqs.load(Ordering::Relaxed);
    assert!(
        wide_gets <= 16,
        "expected bounded remote GETs on wide_giant two-phase split (got {wide_gets})"
    );
    assert_no_duplicate_ranges(&wide_ranges.lock(), "wide_giant");

    // Medium (< 1M-row) wide string RG on remote store stays unsplit in two-phase mode
    let sql_wide_med = "SELECT COUNT(*) AS n, MIN(title) AS min_t, MAX(url) AS max_u \
                        FROM wide_med WHERE ts_sec < 200000";
    let expected_med = stock16.sql(sql_wide_med).await?.collect().await?;
    let (native_med, _, med_ranges) = make_ctx("required", 16, None).await?;
    let plan_med = native_med
        .sql(sql_wide_med)
        .await?
        .create_physical_plan()
        .await?;
    let actual_med = collect(Arc::clone(&plan_med), native_med.task_ctx()).await?;
    assert_eq!(
        batches_to_sort_string(&actual_med),
        batches_to_sort_string(&expected_med),
        "wide_med parity mismatch"
    );
    assert_eq!(
        metric(plan_med.as_ref(), "parquet_split_row_groups"),
        0,
        "medium (< 1M-row) wide remote two-phase RG should stay unsplit"
    );
    assert_no_duplicate_ranges(&med_ranges.lock(), "wide_med");

    // --- Part 3: Zero head-of-line serialization — barrier proves concurrent workers ---
    let (native_conc, conc_reqs, conc_ranges) = make_ctx("required", 8, None).await?;
    let seen_threads = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
    let barrier = Arc::new(Barrier::new(4));
    let seen_udf = Arc::clone(&seen_threads);
    let barrier_udf = Arc::clone(&barrier);
    let gate_udf = create_udf(
        "sync_remote_workers",
        vec![DataType::Int64],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args: &[ColumnarValue]| {
            let len = match &args[0] {
                ColumnarValue::Array(arr) => arr.len(),
                ColumnarValue::Scalar(_) => 1,
            };
            let should_wait = {
                let mut seen = seen_udf.lock();
                seen.insert(std::thread::current().id()) && seen.len() <= 4
            };
            if should_wait {
                // Only the first 4 unique worker threads synchronize on the barrier
                // to prove concurrent execution of split slices from ONE RG.
                barrier_udf.wait();
            }
            Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
                true;
                len
            ]))))
        }),
    );
    native_conc.register_udf(gate_udf);
    let sql_conc = "SELECT COUNT(*) AS n, MAX(usage_user) AS max_u \
                    FROM single_narrow \
                    WHERE ts_sec < 900000 AND sync_remote_workers(ts_sec)";
    let plan_conc = native_conc
        .sql(sql_conc)
        .await?
        .create_physical_plan()
        .await?;
    let actual_conc = timeout(
        Duration::from_secs(15),
        collect(Arc::clone(&plan_conc), native_conc.task_ctx()),
    )
    .await
    .expect(
        "concurrent worker barrier timed out — slices from single RG were serialized!",
    )?;
    let (stock8, _, _) = make_ctx("off", 8, None).await?;
    let expected_conc = stock8
        .sql("SELECT COUNT(*) AS n, MAX(usage_user) AS max_u FROM single_narrow WHERE ts_sec < 900000")
        .await?
        .collect()
        .await?;
    assert_eq!(
        batches_to_sort_string(&actual_conc),
        batches_to_sort_string(&expected_conc),
        "single_narrow concurrency parity mismatch"
    );
    assert_eq!(metric(plan_conc.as_ref(), "parquet_split_row_groups"), 1);
    assert!(
        seen_threads.lock().len() >= 4,
        "expected >= 4 concurrent worker threads, saw {}",
        seen_threads.lock().len()
    );
    let conc_slices = metric(plan_conc.as_ref(), "parquet_split_slices");
    let conc_gets = conc_reqs.load(Ordering::Relaxed);
    assert!(
        conc_gets < conc_slices,
        "expected coalesced remote GETs ({conc_gets}) < slices ({conc_slices})"
    );
    assert_no_duplicate_ranges(&conc_ranges.lock(), "single_narrow_concurrent");

    Ok(())
}
