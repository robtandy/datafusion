// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

#![cfg(all(feature = "sql", feature = "parquet"))]

use std::collections::HashMap;
use std::fs::File;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    Array, ArrayRef, BooleanArray, Date32Array, Decimal128Array, DictionaryArray,
    Float32Array, Float64Array, Int8Array, Int16Array, Int32Array, Int64Array,
    LargeStringArray, RecordBatch, StringArray, StringViewArray,
    TimestampMicrosecondArray, UInt8Array, UInt16Array, UInt32Array, UInt64Array,
};
use arrow::datatypes::{DataType, Field, Int32Type, Schema, TimeUnit};
use arrow::row::{OwnedRow, RowConverter, SortField};
use datafusion::common::ScalarValue;
use datafusion::common::instant::Instant;
use datafusion::datasource::MemTable;
use datafusion::error::{DataFusionError, Result};
use datafusion::execution::SessionStateBuilder;
use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
use datafusion::execution::memory_pool::{
    GreedyMemoryPool, MemoryConsumer, MemoryLimit, MemoryPool, MemoryReservation,
    UnboundedMemoryPool,
};
use datafusion::execution::runtime_env::RuntimeEnvBuilder;
use datafusion::logical_expr::{
    Accumulator, AggregateUDF, AggregateUDFImpl, Signature, Volatility,
};
use datafusion::morsel::{MorselMetrics, MorselQueryPlanner};
use datafusion::physical_plan::{ExecutionPlan, collect, displayable, execute_stream};
use datafusion::prelude::{ParquetReadOptions, SessionConfig, SessionContext};
use futures::StreamExt;
use parquet::arrow::ArrowWriter;
use parquet::file::properties::WriterProperties;
use tempfile::TempDir;
use tokio::time::timeout;

fn morsel_context(workers: usize) -> SessionContext {
    morsel_context_with_config(workers, SessionConfig::new())
}

fn morsel_context_with_config(workers: usize, config: SessionConfig) -> SessionContext {
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(config)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(workers).unwrap(),
        )))
        .build();
    SessionContext::new_with_state(state)
}

async fn physical(ctx: &SessionContext, sql: &str) -> Result<Arc<dyn ExecutionPlan>> {
    ctx.sql(sql).await?.create_physical_plan().await
}

fn sorted_rows(batches: &[RecordBatch]) -> Result<Vec<OwnedRow>> {
    let Some(first) = batches.first() else {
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

fn metric(plan: &dyn ExecutionPlan, name: &str) -> usize {
    plan.metrics()
        .and_then(|m| m.sum_by_name(name))
        .map_or(0, |v| v.as_usize())
}

fn rich_schema() -> Arc<Schema> {
    let mut meta = HashMap::new();
    meta.insert("table_owner".to_string(), "morsel_test".to_string());
    let mut key_meta = HashMap::new();
    key_meta.insert("col_tag".to_string(), "group_key".to_string());

    Arc::new(Schema::new_with_metadata(
        vec![
            Field::new("k_i8", DataType::Int8, true),
            Field::new("k_i16", DataType::Int16, true),
            Field::new("k_i32", DataType::Int32, true).with_metadata(key_meta),
            Field::new("k_i64", DataType::Int64, true),
            Field::new("k_u8", DataType::UInt8, true),
            Field::new("k_u16", DataType::UInt16, true),
            Field::new("k_u32", DataType::UInt32, true),
            Field::new("k_u64", DataType::UInt64, true),
            Field::new("k_f32", DataType::Float32, true),
            Field::new("k_f64", DataType::Float64, true),
            Field::new("k_dec", DataType::Decimal128(15, 2), true),
            Field::new("k_date", DataType::Date32, true),
            Field::new(
                "k_ts",
                DataType::Timestamp(TimeUnit::Microsecond, None),
                true,
            ),
            Field::new("k_str", DataType::Utf8, true),
            Field::new("k_lstr", DataType::LargeUtf8, true),
            Field::new("k_sview", DataType::Utf8View, true),
            Field::new("k_bool", DataType::Boolean, true),
            Field::new("v_i32", DataType::Int32, true),
            Field::new("v_i64", DataType::Int64, true),
            Field::new("v_u64", DataType::UInt64, true),
            Field::new("v_f64", DataType::Float64, true),
            Field::new("v_dec", DataType::Decimal128(15, 2), true),
            Field::new("v_str", DataType::Utf8, true),
            Field::new("v_nulls", DataType::Int64, true),
            Field::new("gate", DataType::Int32, true),
        ],
        meta,
    ))
}

fn rich_batches(empty: bool) -> Result<(Arc<Schema>, Vec<Vec<RecordBatch>>)> {
    let schema = rich_schema();
    if empty {
        return Ok((schema, vec![vec![], vec![]]));
    }
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(), Vec::new()];
    let labels = [Some("alpha"), Some("beta"), Some("gamma"), None, Some("")];
    let float_vals = [
        Some(1.5),
        Some(-0.0),
        Some(0.0),
        Some(f64::NAN),
        None,
        Some(-2.25),
        Some(10.0),
    ];

    for b in 0..8usize {
        let n = 17usize;
        let base = b * n;
        let mut k_i8 = Vec::with_capacity(n);
        let mut k_i16 = Vec::with_capacity(n);
        let mut k_i32 = Vec::with_capacity(n);
        let mut k_i64 = Vec::with_capacity(n);
        let mut k_u8 = Vec::with_capacity(n);
        let mut k_u16 = Vec::with_capacity(n);
        let mut k_u32 = Vec::with_capacity(n);
        let mut k_u64 = Vec::with_capacity(n);
        let mut k_f32 = Vec::with_capacity(n);
        let mut k_f64 = Vec::with_capacity(n);
        let mut k_dec = Vec::with_capacity(n);
        let mut k_date = Vec::with_capacity(n);
        let mut k_ts = Vec::with_capacity(n);
        let mut k_str = Vec::with_capacity(n);
        let mut k_lstr = Vec::with_capacity(n);
        let mut k_sview = Vec::with_capacity(n);
        let mut k_bool = Vec::with_capacity(n);
        let mut v_i32 = Vec::with_capacity(n);
        let mut v_i64 = Vec::with_capacity(n);
        let mut v_u64 = Vec::with_capacity(n);
        let mut v_f64 = Vec::with_capacity(n);
        let mut v_dec = Vec::with_capacity(n);
        let mut v_str = Vec::with_capacity(n);
        let mut v_nulls = Vec::with_capacity(n);
        let mut gate = Vec::with_capacity(n);

        for j in 0..n {
            let i = base + j;
            let grp = i % 5;
            k_i8.push((grp != 4).then_some((grp as i8) - 2));
            k_i16.push((grp != 4).then_some((grp as i16) * 100 - 200));
            k_i32.push((grp != 4).then_some(grp as i32));
            k_i64.push((grp != 4).then_some((grp as i64) * 10_000));
            k_u8.push((grp != 4).then_some(grp as u8));
            k_u16.push((grp != 4).then_some((grp as u16) * 10));
            k_u32.push((grp != 4).then_some((grp as u32) * 100));
            k_u64.push((grp != 4).then_some((grp as u64) * 1000));
            let fv = float_vals[i % float_vals.len()];
            k_f32.push(fv.map(|v| v as f32));
            k_f64.push(fv);
            k_dec.push((grp != 4).then_some((grp as i128) * 125 - 250));
            k_date.push((grp != 4).then_some(9000 + grp as i32));
            k_ts.push((grp != 4).then_some(1_700_000_000_000_000 + (grp as i64) * 1000));
            let lbl = labels[grp];
            k_str.push(lbl);
            k_lstr.push(lbl);
            k_sview.push(lbl);
            k_bool.push(match i % 3 {
                0 => Some(true),
                1 => Some(false),
                _ => None,
            });
            // Make group 3 have all-NULL values to test all-NULL group semantics.
            let is_val_null = grp == 3 || i.is_multiple_of(7);
            v_i32.push((!is_val_null).then_some((i as i32) * 3 - 50));
            v_i64.push((!is_val_null).then_some((i as i64) * 11 - 200));
            v_u64.push((!is_val_null).then_some((i as u64) * 7 + 1));
            v_f64.push((!is_val_null).then_some((i as f64) * 0.5 - 12.25));
            v_dec.push((!is_val_null).then_some((i as i128) * 103 - 500));
            v_str.push((!is_val_null).then_some(match i % 4 {
                0 => "aardvark",
                1 => "zebra",
                2 => "middle",
                _ => "long-string-for-view-and-heap-storage",
            }));
            v_nulls.push(None);
            gate.push(if i.is_multiple_of(11) {
                None
            } else {
                Some((i % 10) as i32)
            });
        }

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int8Array::from(k_i8)),
                Arc::new(Int16Array::from(k_i16)),
                Arc::new(Int32Array::from(k_i32)),
                Arc::new(Int64Array::from(k_i64)),
                Arc::new(UInt8Array::from(k_u8)),
                Arc::new(UInt16Array::from(k_u16)),
                Arc::new(UInt32Array::from(k_u32)),
                Arc::new(UInt64Array::from(k_u64)),
                Arc::new(Float32Array::from(k_f32)),
                Arc::new(Float64Array::from(k_f64)),
                Arc::new(Decimal128Array::from(k_dec).with_precision_and_scale(15, 2)?),
                Arc::new(Date32Array::from(k_date)),
                Arc::new(TimestampMicrosecondArray::from(k_ts)),
                Arc::new(StringArray::from(k_str)),
                Arc::new(LargeStringArray::from(k_lstr)),
                Arc::new(StringViewArray::from(k_sview)),
                Arc::new(BooleanArray::from(k_bool)),
                Arc::new(Int32Array::from(v_i32)),
                Arc::new(Int64Array::from(v_i64)),
                Arc::new(UInt64Array::from(v_u64)),
                Arc::new(Float64Array::from(v_f64)),
                Arc::new(Decimal128Array::from(v_dec).with_precision_and_scale(15, 2)?),
                Arc::new(StringArray::from(v_str)),
                Arc::new(Int64Array::from(v_nulls)),
                Arc::new(Int32Array::from(gate)),
            ],
        )?;
        partitions[b % 2].push(batch);
    }
    Ok((schema, partitions))
}

fn write_parquet_files(
    dir: &TempDir,
    schema: &Arc<Schema>,
    partitions: &[Vec<RecordBatch>],
    rows_per_rg: usize,
) -> Result<()> {
    for (file_idx, batches) in partitions.iter().enumerate() {
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .build();
        let mut writer = ArrowWriter::try_new(
            File::create(dir.path().join(format!("part-{file_idx}.parquet")))?,
            Arc::clone(schema),
            Some(props),
        )?;
        for batch in batches {
            writer.write(batch)?;
        }
        writer.close()?;
    }
    Ok(())
}

async fn assert_parity(
    stock: &SessionContext,
    native: &SessionContext,
    sql: &str,
    expected_sink_token: &str,
) -> Result<()> {
    let stock_plan = physical(stock, sql).await?;
    let native_plan = physical(native, sql).await?;
    assert_eq!(native_plan.name(), "MorselExec", "{sql}");
    let display = displayable(native_plan.as_ref()).indent(false).to_string();
    assert!(
        display.contains(expected_sink_token),
        "{sql}: expected `{expected_sink_token}` in:\n{display}"
    );
    assert_eq!(
        native_plan.schema(),
        stock_plan.schema(),
        "{sql}: schema mismatch"
    );

    let expected = collect(stock_plan, stock.task_ctx()).await?;
    let actual = collect(Arc::clone(&native_plan), native.task_ctx()).await?;
    assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");

    let finalizations = match expected_sink_token {
        "CountSink" => metric(native_plan.as_ref(), "count_finalizations"),
        "GroupCountSink" => metric(native_plan.as_ref(), "group_count_finalizations"),
        _ => metric(native_plan.as_ref(), "aggregate_finalizations"),
    };
    assert_eq!(finalizations, 1, "{sql}");
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ungrouped_multi_aggregate_parity_memtable_and_parquet() -> Result<()> {
    let (schema, partitions) = rich_batches(false)?;
    let (empty_schema, empty_partitions) = rich_batches(true)?;

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions.clone())?);
    let empty_mem = Arc::new(MemTable::try_new(
        Arc::clone(&empty_schema),
        empty_partitions.clone(),
    )?);

    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &partitions, 24)?;
    let empty_dir = TempDir::new()?;
    write_parquet_files(&empty_dir, &empty_schema, &empty_partitions, 24)?;

    let queries = [
        ("SELECT COUNT(*) FROM t", "CountSink"),
        ("SELECT COUNT(*) FROM t WHERE gate > 3", "CountSink"),
        (
            "SELECT COUNT(*), COUNT(v_i32), COUNT(v_nulls), COUNT(1), COUNT(NULL) FROM t",
            "AggregateSink",
        ),
        (
            "SELECT SUM(v_i32), SUM(v_i64), SUM(v_u64), SUM(v_f64), SUM(v_dec), SUM(v_nulls) FROM t",
            "AggregateSink",
        ),
        (
            "SELECT MIN(v_i32), MAX(v_i32), MIN(v_f64), MAX(v_f64), MIN(v_dec), MAX(v_dec), MIN(k_date), MAX(k_date), MIN(v_str), MAX(v_str), MIN(k_bool), MAX(k_bool), MIN(v_nulls), MAX(v_nulls) FROM t",
            "AggregateSink",
        ),
        (
            "SELECT AVG(v_i32), AVG(v_i64), AVG(v_f64), AVG(v_dec), AVG(v_nulls) FROM t",
            "AggregateSink",
        ),
        (
            "SELECT COUNT(*) AS n, COUNT(v_dec) AS n_dec, SUM(v_dec) AS s_dec, AVG(v_dec) AS a_dec, MIN(v_str) AS lo, MAX(v_str) AS hi, COALESCE(SUM(v_nulls), 0) AS z FROM t WHERE gate >= 2",
            "AggregateSink",
        ),
        // Filter eliminates every row -> ungrouped aggregate must still emit 1 row.
        (
            "SELECT COUNT(*) AS n, COUNT(v_i64) AS nc, SUM(v_i64) AS s, MIN(v_str) AS lo, MAX(v_dec) AS hi, AVG(v_dec) AS a FROM t WHERE gate > 100",
            "AggregateSink",
        ),
        // Empty table -> ungrouped aggregate must emit 1 row.
        (
            "SELECT COUNT(*) AS n, COUNT(v_i64) AS nc, SUM(v_i64) AS s, MIN(v_str) AS lo, MAX(v_dec) AS hi, AVG(v_dec) AS a FROM empty_t",
            "AggregateSink",
        ),
        (
            "SELECT COUNT(*) + 10 AS n10, COALESCE(SUM(v_i64), -1) AS s FROM empty_t",
            "AggregateSink",
        ),
    ];

    // MemTable: workers = 1 and 4
    for workers in [1usize, 4] {
        let stock = SessionContext::new();
        let native = morsel_context(workers);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_table("t", mem.clone())?;
            ctx.register_table("empty_t", empty_mem.clone())?;
        }
        for (sql, sink) in queries {
            assert_parity(&stock, &native, sql, sink).await?;
        }
    }

    // Parquet: pushdown_filters = false and true
    for pushdown in [false, true] {
        let mut cfg = SessionConfig::new().with_target_partitions(4);
        cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = morsel_context_with_config(4, cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_parquet(
                "empty_t",
                empty_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        }
        for (sql, sink) in queries {
            assert_parity(&stock, &native, sql, sink).await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn grouped_multi_aggregate_parity_all_key_types_memtable_and_parquet() -> Result<()>
{
    let (schema, partitions) = rich_batches(false)?;
    let (empty_schema, empty_partitions) = rich_batches(true)?;

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions.clone())?);
    let empty_mem = Arc::new(MemTable::try_new(
        Arc::clone(&empty_schema),
        empty_partitions.clone(),
    )?);

    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &partitions, 24)?;
    let empty_dir = TempDir::new()?;
    write_parquet_files(&empty_dir, &empty_schema, &empty_partitions, 24)?;

    let single_key_cols = [
        "k_i8", "k_i16", "k_i32", "k_i64", "k_u8", "k_u16", "k_u32", "k_u64", "k_f32",
        "k_f64", "k_dec", "k_date", "k_ts", "k_str", "k_lstr", "k_sview", "k_bool",
    ];

    let mut queries: Vec<(String, &'static str)> = single_key_cols
        .iter()
        .map(|col| {
            (
                format!(
                    "SELECT {col}, COUNT(*) AS n, COUNT(v_i64) AS nc, SUM(v_i64) AS s, \
                     MIN(v_dec) AS lo_dec, MAX(v_str) AS hi_str, AVG(v_dec) AS a_dec, \
                     AVG(v_f64) AS a_f64 \
                     FROM t GROUP BY {col}"
                ),
                "AggregateSink",
            )
        })
        .collect();

    // Multi-column keys, expression keys, filtered, empty, pure GROUP BY, and fast-path check.
    queries.extend([
        (
            "SELECT k_i32, COUNT(*) AS n FROM t GROUP BY k_i32".into(),
            "GroupCountSink",
        ),
        (
            "SELECT k_str, k_bool, COUNT(*) AS n, SUM(v_dec) AS s, AVG(v_dec) AS a, MIN(v_i32) AS lo, MAX(v_i32) AS hi FROM t GROUP BY k_str, k_bool".into(),
            "AggregateSink",
        ),
        (
            "SELECT k_date, k_dec, k_sview, COUNT(*) AS n, COUNT(v_nulls) AS nn, SUM(v_i64) AS s, AVG(v_f64) AS af FROM t WHERE gate >= 2 GROUP BY k_date, k_dec, k_sview".into(),
            "AggregateSink",
        ),
        (
            "SELECT k_i32 + 1 AS k_plus, lower(k_str) AS kl, SUM(v_i64) + 5 AS s5, COUNT(*) AS n FROM t GROUP BY k_i32 + 1, lower(k_str)".into(),
            "AggregateSink",
        ),
        // Pure GROUP BY / DISTINCT (0 aggregates)
        (
            "SELECT k_str, k_i32 FROM t GROUP BY k_str, k_i32".into(),
            "AggregateSink",
        ),
        // Grouped empty input -> 0 rows!
        (
            "SELECT k_str, k_bool, COUNT(*) AS n, SUM(v_dec) AS s, AVG(v_dec) AS a FROM t WHERE gate > 100 GROUP BY k_str, k_bool".into(),
            "AggregateSink",
        ),
        (
            "SELECT k_str, k_bool, COUNT(*) AS n, SUM(v_dec) AS s, AVG(v_dec) AS a FROM empty_t GROUP BY k_str, k_bool".into(),
            "AggregateSink",
        ),
    ]);

    // MemTable: workers = 1 and 4
    for workers in [1usize, 4] {
        let stock = SessionContext::new();
        let native = morsel_context(workers);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_table("t", mem.clone())?;
            ctx.register_table("empty_t", empty_mem.clone())?;
        }
        for (sql, sink) in &queries {
            assert_parity(&stock, &native, sql, sink).await?;
        }
    }

    // Parquet: pushdown_filters = false and true
    for pushdown in [false, true] {
        let mut cfg = SessionConfig::new().with_target_partitions(4);
        cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = morsel_context_with_config(4, cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_parquet(
                "empty_t",
                empty_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        }
        for (sql, sink) in &queries {
            assert_parity(&stock, &native, sql, sink).await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn dictionary_group_key_and_multi_arg_count_parity() -> Result<()> {
    let dict_values = StringArray::from(vec!["east", "west", "north"]);
    let dict_keys = Int32Array::from(vec![
        Some(0),
        Some(1),
        None,
        Some(0),
        Some(2),
        Some(1),
        None,
        Some(0),
    ]);
    let dict = DictionaryArray::<Int32Type>::try_new(dict_keys, Arc::new(dict_values))?;
    let schema = Arc::new(Schema::new(vec![
        Field::new(
            "region",
            DataType::Dictionary(Box::new(DataType::Int32), Box::new(DataType::Utf8)),
            true,
        ),
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(dict) as ArrayRef,
            Arc::new(Int64Array::from(vec![
                Some(10),
                None,
                Some(5),
                Some(20),
                Some(3),
                Some(7),
                None,
                Some(30),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(2),
                None,
                Some(4),
                None,
                Some(6),
                None,
                Some(8),
            ])),
        ],
    )?;
    let table = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);
    let stock = SessionContext::new();
    let native = morsel_context(2);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", table.clone())?;
    }
    for sql in [
        "SELECT region, COUNT(*), COUNT(a), COUNT(a, b), SUM(a), MIN(b), MAX(b), AVG(a) FROM t GROUP BY region",
        "SELECT COUNT(a, b), SUM(a + b) FROM t",
    ] {
        assert_parity(&stock, &native, sql, "AggregateSink").await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn tpch_q6_and_q1_unordered_parity_memtable_and_parquet() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("l_quantity", DataType::Decimal128(15, 2), false),
        Field::new("l_extendedprice", DataType::Decimal128(15, 2), false),
        Field::new("l_discount", DataType::Decimal128(15, 2), false),
        Field::new("l_tax", DataType::Decimal128(15, 2), false),
        Field::new("l_returnflag", DataType::Utf8, false),
        Field::new("l_linestatus", DataType::Utf8, false),
        Field::new("l_shipdate", DataType::Date32, false),
    ]));

    let flags = ["A", "N", "N", "R"];
    let statuses = ["F", "F", "O", "F"];
    // 1994-01-01 is day 8766; 1998-09-02 is day 10471.
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for b in 0..16usize {
        let n = 256usize;
        let base = b * n;
        let qty: Vec<i128> = (0..n)
            .map(|j| (((base + j) % 50) as i128 + 1) * 100)
            .collect();
        let price: Vec<i128> = (0..n)
            .map(|j| (((base + j) % 900) as i128 + 100) * 100 + ((base + j) % 99) as i128)
            .collect();
        let disc: Vec<i128> = (0..n).map(|j| ((base + j) % 11) as i128).collect();
        let tax: Vec<i128> = (0..n).map(|j| ((base + j) % 9) as i128).collect();
        let rf: Vec<&str> = (0..n).map(|j| flags[(base + j) % 4]).collect();
        let ls: Vec<&str> = (0..n).map(|j| statuses[(base + j) % 4]).collect();
        let shipdate: Vec<i32> = (0..n)
            .map(|j| 8500 + (((base + j) * 13) % 2100) as i32)
            .collect();

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Decimal128Array::from(qty).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(price).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(disc).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(tax).with_precision_and_scale(15, 2)?),
                Arc::new(StringArray::from(rf)),
                Arc::new(StringArray::from(ls)),
                Arc::new(Date32Array::from(shipdate)),
            ],
        )?;
        partitions[b % 4].push(batch);
    }

    let q6 = "
        SELECT SUM(l_extendedprice * l_discount) AS revenue
        FROM lineitem
        WHERE l_shipdate >= DATE '1994-01-01'
          AND l_shipdate < DATE '1994-01-01' + INTERVAL '1' YEAR
          AND l_discount BETWEEN 0.06 - 0.01 AND 0.06 + 0.01
          AND l_quantity < 24
    ";
    let q1_unordered = "
        SELECT
            l_returnflag,
            l_linestatus,
            SUM(l_quantity) AS sum_qty,
            SUM(l_extendedprice) AS sum_base_price,
            SUM(l_extendedprice * (1 - l_discount)) AS sum_disc_price,
            SUM(l_extendedprice * (1 - l_discount) * (1 + l_tax)) AS sum_charge,
            AVG(l_quantity) AS avg_qty,
            AVG(l_extendedprice) AS avg_price,
            AVG(l_discount) AS avg_disc,
            COUNT(*) AS count_order
        FROM lineitem
        WHERE l_shipdate <= DATE '1998-09-02'
        GROUP BY l_returnflag, l_linestatus
    ";

    // MemTable
    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions.clone())?);
    let stock = SessionContext::new();
    let native = morsel_context(4);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("lineitem", mem.clone())?;
    }
    assert_parity(&stock, &native, q6, "AggregateSink").await?;
    assert_parity(&stock, &native, q1_unordered, "AggregateSink").await?;

    // Parquet (both pushdown_filters=false and true)
    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &partitions, 512)?;
    for pushdown in [false, true] {
        let mut cfg = SessionConfig::new().with_target_partitions(4);
        cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = morsel_context_with_config(4, cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "lineitem",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        }
        assert_parity(&stock, &native, q6, "AggregateSink").await?;
        assert_parity(&stock, &native, q1_unordered, "AggregateSink").await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn high_cardinality_skewed_concurrent_and_metrics() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("skewed", DataType::Utf8, true),
        Field::new("high_card", DataType::Utf8, false),
        Field::new("k2", DataType::Int32, false),
        Field::new("val", DataType::Decimal128(15, 2), true),
        Field::new("gate", DataType::Int32, false),
    ]));
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for b in 0..32usize {
        let n = 1024usize;
        let start = b * n;
        let skewed: Vec<Option<String>> = (start..start + n)
            .map(|i| {
                if !i.is_multiple_of(5) {
                    Some("hot_key".into())
                } else if i.is_multiple_of(50) {
                    None
                } else {
                    Some(format!("cold_{}", i % 32))
                }
            })
            .collect();
        let high_card: Vec<String> = (start..start + n)
            .map(|i| format!("grp_{:05}", (i * 2654435761) % 25_000))
            .collect();
        let k2: Vec<i32> = (start..start + n).map(|i| (i % 3) as i32).collect();
        let val: Vec<Option<i128>> = (start..start + n)
            .map(|i| (!i.is_multiple_of(13)).then_some((i as i128) * 17 - 1000))
            .collect();
        let gate: Vec<i32> = (start..start + n).map(|i| (i % 10) as i32).collect();
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(skewed)),
                Arc::new(StringArray::from(high_card)),
                Arc::new(Int32Array::from(k2)),
                Arc::new(Decimal128Array::from(val).with_precision_and_scale(15, 2)?),
                Arc::new(Int32Array::from(gate)),
            ],
        )?;
        partitions[b % 4].push(batch);
    }

    let queries = [
        "SELECT skewed, COUNT(*) AS n, COUNT(val) AS nv, SUM(val) AS s, AVG(val) AS a, MIN(val) AS lo, MAX(val) AS hi FROM big WHERE gate < 7 GROUP BY skewed",
        "SELECT high_card, COUNT(*) AS n, SUM(val) AS s, AVG(val) AS a FROM big GROUP BY high_card",
        "SELECT high_card, k2, COUNT(*) AS n, SUM(val) AS s, AVG(val) AS a FROM big GROUP BY high_card, k2",
        "SELECT COUNT(*) AS n, SUM(val) AS s, AVG(val) AS a, MIN(val) AS lo, MAX(val) AS hi FROM big WHERE gate >= 2",
    ];

    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions.clone())?);
    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &partitions, 2048)?;

    for (label, is_parquet, pushdown) in [
        ("memtable", false, false),
        ("parquet_no_pushdown", true, false),
        ("parquet_pushdown", true, true),
    ] {
        let metrics = Arc::new(MorselMetrics::default());
        let mut stock_cfg = SessionConfig::new()
            .with_batch_size(512)
            .with_target_partitions(4);
        stock_cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        stock_cfg.options_mut().execution.collect_statistics = false;
        let native_cfg = stock_cfg.clone().with_extension(Arc::clone(&metrics));

        let stock = SessionContext::new_with_config(stock_cfg);
        let native = morsel_context_with_config(4, native_cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            if is_parquet {
                ctx.register_parquet(
                    "big",
                    dir.path().to_str().unwrap(),
                    ParquetReadOptions::default(),
                )
                .await?;
            } else {
                ctx.register_table("big", table.clone())?;
            }
        }

        for sql in queries {
            let stock_plan = physical(&stock, sql).await?;
            let native_plan = physical(&native, sql).await?;
            assert_eq!(native_plan.name(), "MorselExec", "{label}: {sql}");
            let display = displayable(native_plan.as_ref()).indent(false).to_string();
            assert!(
                display.contains("AggregateSink"),
                "{label}: {sql}: {display}"
            );
            if is_parquet {
                assert!(
                    display.contains("NativeParquet[big"),
                    "{label}: {sql}: {display}"
                );
            }
            let expected = sorted_rows(&collect(stock_plan, stock.task_ctx()).await?)?;
            let (a, b) = tokio::try_join!(
                collect(Arc::clone(&native_plan), native.task_ctx()),
                collect(Arc::clone(&native_plan), native.task_ctx()),
            )?;
            assert_eq!(sorted_rows(&a)?, expected, "{label}: {sql}");
            assert_eq!(sorted_rows(&b)?, expected, "{label}: {sql}");
            assert_eq!(
                metric(native_plan.as_ref(), "aggregate_finalizations"),
                2,
                "{label}: {sql}"
            );
            let runs = metrics.take_runs();
            assert_eq!(runs.len(), 2, "{label}: {sql}");
            for run in &runs {
                assert!(
                    run.sum_by_name("morsels_claimed").unwrap().as_usize() > 0,
                    "{label}: {sql}"
                );
                assert!(
                    run.sum_by_name("morsels_completed").unwrap().as_usize() > 0,
                    "{label}: {sql}"
                );
                assert!(
                    run.sum_by_name("morsel_peak_output_depth")
                        .unwrap()
                        .as_usize()
                        > 0,
                    "{label}: {sql}"
                );
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn memory_limit_oom_worker_error_and_early_cancel_memtable_and_parquet()
-> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Utf8, false),
        Field::new("v", DataType::Int64, false),
        Field::new("gate", DataType::Int32, false),
    ]));
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for b in 0..16usize {
        let n = 1024usize;
        let start = b * n;
        let keys: Vec<String> = (start..start + n)
            .map(|i| format!("group-key-{i:08}-extra-payload"))
            .collect();
        let vals: Vec<i64> = (start..start + n).map(|i| i as i64).collect();
        let gate: Vec<i32> = (start..start + n).map(|i| (i % 5) as i32).collect();
        partitions[b % 4].push(RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(StringArray::from(keys)),
                Arc::new(Int64Array::from(vals)),
                Arc::new(Int32Array::from(gate)),
            ],
        )?);
    }
    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions.clone())?);
    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &partitions, 1024)?;

    let make_ctx = |pool: Arc<dyn MemoryPool>, pushdown: bool| -> SessionContext {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .build_arc()
            .unwrap();
        let mut config = SessionConfig::new()
            .with_batch_size(128)
            .with_target_partitions(4);
        config.options_mut().execution.parquet.pushdown_filters = pushdown;
        config.options_mut().execution.collect_statistics = false;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(4).unwrap(),
            )))
            .build();
        SessionContext::new_with_state(state)
    };

    let sql = "SELECT k, COUNT(*) AS n, SUM(v) AS s, AVG(v) AS a, MIN(v) AS lo, MAX(v) AS hi FROM t GROUP BY k";
    let err_sql = "SELECT k, SUM(v) AS s FROM t WHERE 100 / gate > 1 GROUP BY k";

    for (label, is_parquet, pushdown) in [
        ("memtable", false, false),
        ("parquet_no_pushdown", true, false),
        ("parquet_pushdown", true, true),
    ] {
        // 1. Tight memory pool -> clean ResourcesExhausted, 0 finalizations, 0 leaked bytes.
        let tight: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(128 * 1024));
        let ctx = make_ctx(Arc::clone(&tight), pushdown);
        ctx.sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        if is_parquet {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        } else {
            ctx.register_table("t", mem.clone())?;
        }
        let plan = physical(&ctx, sql).await?;
        let err = collect(Arc::clone(&plan), ctx.task_ctx())
            .await
            .unwrap_err();
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "{label}: expected ResourcesExhausted, got: {err}"
        );
        assert_eq!(
            metric(plan.as_ref(), "aggregate_finalizations"),
            0,
            "{label}"
        );
        assert_eq!(tight.reserved(), 0, "{label}");

        // 2. Worker runtime error -> skips finalization, 0 leaked bytes.
        let err_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let ctx = make_ctx(Arc::clone(&err_pool), pushdown);
        ctx.sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        if is_parquet {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        } else {
            ctx.register_table("t", mem.clone())?;
        }
        let plan = physical(&ctx, err_sql).await?;
        let err = collect(Arc::clone(&plan), ctx.task_ctx())
            .await
            .unwrap_err()
            .to_string();
        assert!(
            err.to_lowercase().contains("divide by zero"),
            "{label}: {err}"
        );
        assert_eq!(
            metric(plan.as_ref(), "aggregate_finalizations"),
            0,
            "{label}"
        );
        assert_eq!(err_pool.reserved(), 0, "{label}");

        // 3. Early stream cancellation mid-emission -> frees all memory.
        let cancel_pool: Arc<dyn MemoryPool> =
            Arc::new(GreedyMemoryPool::new(64 * 1024 * 1024));
        let ctx = make_ctx(Arc::clone(&cancel_pool), pushdown);
        ctx.sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        if is_parquet {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        } else {
            ctx.register_table("t", mem.clone())?;
        }
        let plan = physical(&ctx, sql).await?;
        let mut stream = execute_stream(Arc::clone(&plan), ctx.task_ctx())?;
        let first = stream.next().await.expect("first batch")?;
        assert_eq!(first.num_rows(), 128, "{label}");
        drop(stream);
        let deadline = Instant::now() + Duration::from_secs(5);
        timeout(Duration::from_secs(5), async {
            while cancel_pool.reserved() != 0 && Instant::now() < deadline {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert_eq!(cancel_pool.reserved(), 0, "{label}");
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct CustomSumUdaf {
    signature: Signature,
}

impl CustomSumUdaf {
    fn new() -> Self {
        Self {
            signature: Signature::exact(vec![DataType::Int64], Volatility::Immutable),
        }
    }
}

#[derive(Debug, Default)]
struct CustomSumAccumulator(i64);

impl Accumulator for CustomSumAccumulator {
    fn update_batch(&mut self, values: &[ArrayRef]) -> Result<()> {
        let arr = values[0].as_any().downcast_ref::<Int64Array>().unwrap();
        for v in arr.iter().flatten() {
            self.0 += v;
        }
        Ok(())
    }

    fn evaluate(&mut self) -> Result<ScalarValue> {
        Ok(ScalarValue::Int64(Some(self.0)))
    }

    fn size(&self) -> usize {
        size_of_val(self)
    }

    fn state(&mut self) -> Result<Vec<ScalarValue>> {
        Ok(vec![ScalarValue::Int64(Some(self.0))])
    }

    fn merge_batch(&mut self, states: &[ArrayRef]) -> Result<()> {
        self.update_batch(states)
    }
}

impl AggregateUDFImpl for CustomSumUdaf {
    fn name(&self) -> &str {
        "custom_sum"
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, _arg_types: &[DataType]) -> Result<DataType> {
        Ok(DataType::Int64)
    }

    fn accumulator(
        &self,
        _acc_args: datafusion::logical_expr::function::AccumulatorArgs,
    ) -> Result<Box<dyn Accumulator>> {
        Ok(Box::new(CustomSumAccumulator::default()))
    }
}

#[tokio::test]
async fn unsupported_aggregates_reject_in_required_and_fallback_in_prefer() -> Result<()>
{
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Utf8, true),
        Field::new("v", DataType::Int64, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("b"),
                Some("a"),
                None,
            ])),
            Arc::new(Int64Array::from(vec![Some(10), Some(20), Some(30), None])),
        ],
    )?;
    let table = Arc::new(MemTable::try_new(schema, vec![vec![batch]])?);

    let default = SessionContext::new();
    let prefer = morsel_context(2);
    let required = morsel_context(2);
    prefer
        .sql("SET datafusion.execution.morsel_mode = 'prefer'")
        .await?;
    required
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&default, &prefer, &required] {
        ctx.register_table("t", table.clone())?;
        ctx.register_udaf(AggregateUDF::from(CustomSumUdaf::new()));
    }

    for (sql, expected_reason) in [
        (
            "SELECT COUNT(DISTINCT k), SUM(DISTINCT v) FROM t",
            "DISTINCT",
        ),
        (
            "SELECT k, COUNT(DISTINCT v), SUM(DISTINCT v + 1) FROM t GROUP BY k",
            "DISTINCT",
        ),
        ("SELECT SUM(v) FILTER (WHERE v > 10) FROM t", "FILTER"),
        (
            "SELECT k, COUNT(*) FILTER (WHERE v > 10) FROM t GROUP BY k",
            "FILTER",
        ),
        ("SELECT MEDIAN(v) FROM t", "median"),
        ("SELECT k, ARRAY_AGG(v) FROM t GROUP BY k", "array_agg"),
        ("SELECT custom_sum(v) FROM t", "custom_sum"),
        ("SELECT k, custom_sum(v) FROM t GROUP BY k", "custom_sum"),
    ] {
        let err = physical(&required, sql).await.unwrap_err().to_string();
        assert!(
            err.contains("morsel_mode=required")
                && err.to_lowercase().contains(&expected_reason.to_lowercase()),
            "{sql}: expected `{expected_reason}` in: {err}"
        );

        let fallback = physical(&prefer, sql).await?;
        assert!(
            !displayable(fallback.as_ref())
                .indent(false)
                .to_string()
                .contains("MorselExec"),
            "{sql}"
        );
        let expected = physical(&default, sql).await?;
        let actual_batches = collect(fallback, prefer.task_ctx()).await?;
        let expected_batches = collect(expected, default.task_ctx()).await?;
        if sql.contains("LIMIT 1") {
            assert_eq!(
                actual_batches
                    .iter()
                    .map(RecordBatch::num_rows)
                    .sum::<usize>(),
                1,
                "{sql}"
            );
        } else {
            assert_eq!(
                sorted_rows(&actual_batches)?,
                sorted_rows(&expected_batches)?,
                "{sql}"
            );
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_sum_avg_count_cse_parity_nullable_and_non_nullable() -> Result<()> {
    let nullable_schema = Arc::new(Schema::new(vec![
        Field::new("k_i64", DataType::Int64, true),
        Field::new("k_sv1", DataType::Utf8View, true),
        Field::new("k_sv2", DataType::Utf8View, true),
        Field::new("v_i32", DataType::Int32, true),
        Field::new("v_i64", DataType::Int64, true),
        Field::new("v_f64", DataType::Float64, true),
        Field::new("v_dec15", DataType::Decimal128(15, 2), true),
        Field::new("v_dec25", DataType::Decimal128(25, 2), true),
        Field::new("v_dec26", DataType::Decimal128(26, 2), true),
        Field::new("disc", DataType::Decimal128(15, 2), true),
        Field::new("tax", DataType::Decimal128(15, 2), true),
        Field::new("gate", DataType::Int32, true),
    ]));
    let non_null_schema = Arc::new(Schema::new(
        nullable_schema
            .fields()
            .iter()
            .map(|f| Arc::new((**f).clone().with_nullable(false)))
            .collect::<Vec<_>>(),
    ));

    let sv1_vals = [
        Some("A"),
        Some("N"),
        Some("R"),
        None,
        Some("non-inlined-returnflag-value"),
    ];
    let sv2_vals = [
        Some("F"),
        Some("O"),
        Some("F"),
        Some("O"),
        Some("non-inlined-linestatus-value"),
    ];

    let mut null_parts: Vec<Vec<RecordBatch>> = vec![Vec::new(), Vec::new()];
    let mut non_null_parts: Vec<Vec<RecordBatch>> = vec![Vec::new(), Vec::new()];
    for b in 0..8usize {
        let n = 64usize;
        let base = b * n;
        let mut k_i64 = Vec::with_capacity(n);
        let mut k_sv1 = Vec::with_capacity(n);
        let mut k_sv2 = Vec::with_capacity(n);
        let mut v_i32 = Vec::with_capacity(n);
        let mut v_i64 = Vec::with_capacity(n);
        let mut v_f64 = Vec::with_capacity(n);
        let mut v_dec15 = Vec::with_capacity(n);
        let mut v_dec25 = Vec::with_capacity(n);
        let mut v_dec26 = Vec::with_capacity(n);
        let mut disc = Vec::with_capacity(n);
        let mut tax = Vec::with_capacity(n);
        let mut gate = Vec::with_capacity(n);

        let mut nn_k_i64 = Vec::with_capacity(n);
        let mut nn_k_sv1 = Vec::with_capacity(n);
        let mut nn_k_sv2 = Vec::with_capacity(n);
        let mut nn_v_i32 = Vec::with_capacity(n);
        let mut nn_v_i64 = Vec::with_capacity(n);
        let mut nn_v_f64 = Vec::with_capacity(n);
        let mut nn_v_dec15 = Vec::with_capacity(n);
        let mut nn_v_dec25 = Vec::with_capacity(n);
        let mut nn_v_dec26 = Vec::with_capacity(n);
        let mut nn_disc = Vec::with_capacity(n);
        let mut nn_tax = Vec::with_capacity(n);
        let mut nn_gate = Vec::with_capacity(n);

        for j in 0..n {
            let i = base + j;
            let grp = i % 5;
            // Make group 2 all-NULL in nullable table to test all-NULL group semantics.
            let is_val_null = grp == 2 || i.is_multiple_of(9);
            // Only emit non-inlined strings in later batches to test mid-stream
            // InlineTwoUtf8ViewGroupValues -> Generic promotion.
            let sv_idx = if b < 4 && grp == 4 { 0 } else { grp };
            k_i64.push((grp != 3).then_some(grp as i64));
            k_sv1.push(sv1_vals[sv_idx]);
            k_sv2.push(sv2_vals[sv_idx]);
            v_i32.push((!is_val_null).then_some((i as i32) * 7 - 100));
            v_i64.push((!is_val_null).then_some((i as i64) * 19 - 500));
            v_f64.push((!is_val_null).then_some((i as f64) * 0.25 - 10.5));
            v_dec15.push((!is_val_null).then_some(((i as i128) % 900 + 10) * 100 + 37));
            v_dec25.push((!is_val_null).then_some(((i as i128) % 500 + 1) * 100_000));
            v_dec26.push((!is_val_null).then_some(((i as i128) % 500 + 1) * 100_000));
            disc.push((!is_val_null).then_some((i % 10) as i128));
            tax.push((!is_val_null).then_some((i % 8) as i128));
            gate.push(Some((i % 10) as i32));

            nn_k_i64.push(grp as i64);
            nn_k_sv1.push(sv1_vals[sv_idx].unwrap_or("Z"));
            nn_k_sv2.push(sv2_vals[sv_idx].unwrap_or("Q"));
            nn_v_i32.push((i as i32) * 7 - 100);
            nn_v_i64.push((i as i64) * 19 - 500);
            nn_v_f64.push((i as f64) * 0.25 - 10.5);
            nn_v_dec15.push(((i as i128) % 900 + 10) * 100 + 37);
            nn_v_dec25.push(((i as i128) % 500 + 1) * 100_000);
            nn_v_dec26.push(((i as i128) % 500 + 1) * 100_000);
            nn_disc.push((i % 10) as i128);
            nn_tax.push((i % 8) as i128);
            nn_gate.push((i % 10) as i32);
        }

        null_parts[b % 2].push(RecordBatch::try_new(
            Arc::clone(&nullable_schema),
            vec![
                Arc::new(Int64Array::from(k_i64)),
                Arc::new(StringViewArray::from(k_sv1)),
                Arc::new(StringViewArray::from(k_sv2)),
                Arc::new(Int32Array::from(v_i32)),
                Arc::new(Int64Array::from(v_i64)),
                Arc::new(Float64Array::from(v_f64)),
                Arc::new(Decimal128Array::from(v_dec15).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(v_dec25).with_precision_and_scale(25, 2)?),
                Arc::new(Decimal128Array::from(v_dec26).with_precision_and_scale(26, 2)?),
                Arc::new(Decimal128Array::from(disc).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(tax).with_precision_and_scale(15, 2)?),
                Arc::new(Int32Array::from(gate)),
            ],
        )?);
        non_null_parts[b % 2].push(RecordBatch::try_new(
            Arc::clone(&non_null_schema),
            vec![
                Arc::new(Int64Array::from(nn_k_i64)),
                Arc::new(StringViewArray::from(nn_k_sv1)),
                Arc::new(StringViewArray::from(nn_k_sv2)),
                Arc::new(Int32Array::from(nn_v_i32)),
                Arc::new(Int64Array::from(nn_v_i64)),
                Arc::new(Float64Array::from(nn_v_f64)),
                Arc::new(
                    Decimal128Array::from(nn_v_dec15).with_precision_and_scale(15, 2)?,
                ),
                Arc::new(
                    Decimal128Array::from(nn_v_dec25).with_precision_and_scale(25, 2)?,
                ),
                Arc::new(
                    Decimal128Array::from(nn_v_dec26).with_precision_and_scale(26, 2)?,
                ),
                Arc::new(Decimal128Array::from(nn_disc).with_precision_and_scale(15, 2)?),
                Arc::new(Decimal128Array::from(nn_tax).with_precision_and_scale(15, 2)?),
                Arc::new(Int32Array::from(nn_gate)),
            ],
        )?);
    }

    let null_mem = Arc::new(MemTable::try_new(
        Arc::clone(&nullable_schema),
        null_parts.clone(),
    )?);
    let nn_mem = Arc::new(MemTable::try_new(
        Arc::clone(&non_null_schema),
        non_null_parts.clone(),
    )?);
    let empty_mem = Arc::new(MemTable::try_new(
        Arc::clone(&nullable_schema),
        vec![vec![], vec![]],
    )?);

    let null_dir = TempDir::new()?;
    write_parquet_files(&null_dir, &nullable_schema, &null_parts, 48)?;
    let nn_dir = TempDir::new()?;
    write_parquet_files(&nn_dir, &non_null_schema, &non_null_parts, 48)?;

    let queries = [
        // Ungrouped: SUM before AVG + duplicates + COUNT(*)/COUNT(col)
        "SELECT
            SUM(v_i32) AS s32, SUM(v_i32) AS s32_dup, AVG(v_i32) AS a32, AVG(v_i32) AS a32_dup, COUNT(v_i32) AS c32,
            SUM(v_i64) AS s64, AVG(v_i64) AS a64, COUNT(v_i64) AS c64,
            SUM(v_f64) AS sf, AVG(v_f64) AS af, COUNT(v_f64) AS cf,
            SUM(v_dec15) AS sd15, AVG(v_dec15) AS ad15,
            SUM(v_dec25) AS sd25, AVG(v_dec25) AS ad25,
            SUM(v_dec26) AS sd26, AVG(v_dec26) AS ad26,
            SUM(v_dec15 * disc) AS q6_rev,
            COUNT(*) AS c_star, COUNT(1) AS c_one, COUNT(2) AS c_two
         FROM t",
        // Ungrouped: AVG before SUM, without explicit COUNT(*)
        "SELECT
            AVG(v_i32) AS a32, SUM(v_i32) AS s32,
            AVG(v_i64) AS a64, SUM(v_i64) AS s64,
            AVG(v_f64) AS af, SUM(v_f64) AS sf,
            AVG(v_dec15) AS ad15, SUM(v_dec15) AS sd15,
            AVG(disc) AS adisc
         FROM t WHERE gate >= 3",
        // DirectGrouped (single Int64 key): shared SUM/AVG/COUNT + fused Decimal128 (Q15 shape)
        "SELECT
            k_i64,
            SUM(v_i32) AS s32, AVG(v_i32) AS a32, COUNT(v_i32) AS c32,
            SUM(v_i64) AS s64, AVG(v_i64) AS a64, COUNT(v_i64) AS c64,
            SUM(v_f64) AS sf, AVG(v_f64) AS af, COUNT(v_f64) AS cf,
            SUM(v_dec15) AS sd15, AVG(v_dec15) AS ad15, AVG(v_dec15) AS ad15_dup,
            SUM(v_dec15 * (1 - disc)) AS disc_rev,
            MIN(v_i64) AS lo, MIN(v_i64) AS lo_dup,
            MAX(v_i32) AS hi, MAX(v_i32) AS hi_dup,
            COUNT(*) AS c_star, COUNT(1) AS c_one
         FROM t
         WHERE gate >= 2
         GROUP BY k_i64",
        // GroupedState (2 Utf8View keys with mid-stream long-string promotion): Q1 shape + CSE
        "SELECT
            k_sv1, k_sv2,
            SUM(v_dec15) AS sum_base,
            SUM(v_dec15 * (1 - disc)) AS sum_disc,
            SUM(v_dec15 * (1 - disc) * (1 + tax)) AS sum_charge,
            AVG(v_dec15) AS avg_base,
            AVG(disc) AS avg_disc,
            SUM(v_i32) AS s32, AVG(v_i32) AS a32,
            SUM(v_i64) AS s64, AVG(v_i64) AS a64,
            SUM(v_f64) AS sf, AVG(v_f64) AS af,
            SUM(v_dec25) AS sd25, AVG(v_dec25) AS ad25,
            SUM(v_dec26) AS sd26, AVG(v_dec26) AS ad26,
            COUNT(DISTINCT v_i32) AS cd1, COUNT(DISTINCT v_i32) AS cd2,
            COUNT(*) AS cnt
         FROM t
         WHERE gate >= 1
         GROUP BY k_sv1, k_sv2",
        // Filtered-to-empty ungrouped & grouped
        "SELECT SUM(v_i32), AVG(v_i32), SUM(v_i64), AVG(v_i64), SUM(v_f64), AVG(v_f64), SUM(v_dec15), AVG(v_dec15), COUNT(*) FROM t WHERE gate > 100",
        "SELECT k_i64, SUM(v_i64), AVG(v_i64), SUM(v_dec15), AVG(v_dec15), COUNT(*) FROM t WHERE gate > 100 GROUP BY k_i64",
        "SELECT k_sv1, k_sv2, SUM(v_dec15), AVG(v_dec15), COUNT(*) FROM t WHERE gate > 100 GROUP BY k_sv1, k_sv2",
    ];

    for (label, table) in [("nullable", null_mem.clone()), ("non_null", nn_mem.clone())] {
        for workers in [1usize, 4] {
            let stock = SessionContext::new();
            let native = morsel_context(workers);
            native
                .sql("SET datafusion.execution.morsel_mode = 'required'")
                .await?;
            for ctx in [&stock, &native] {
                ctx.register_table("t", table.clone())?;
                ctx.register_table("empty_t", empty_mem.clone())?;
            }
            for sql in queries {
                assert_parity(&stock, &native, sql, "AggregateSink")
                    .await
                    .map_err(|e| {
                        DataFusionError::Execution(format!(
                            "{label} workers={workers} failed: {e}"
                        ))
                    })?;
            }
            assert_parity(
                &stock,
                &native,
                "SELECT SUM(v_i32), AVG(v_i32), SUM(v_i64), AVG(v_i64), SUM(v_f64), AVG(v_f64), SUM(v_dec15), AVG(v_dec15), COUNT(*) FROM empty_t",
                "AggregateSink",
            )
            .await?;
        }
    }

    for (label, dir) in [("nullable_pq", &null_dir), ("non_null_pq", &nn_dir)] {
        for pushdown in [false, true] {
            let mut cfg = SessionConfig::new().with_target_partitions(4);
            cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
            cfg.options_mut().execution.collect_statistics = false;
            let stock = SessionContext::new_with_config(cfg.clone());
            let native = morsel_context_with_config(4, cfg);
            native
                .sql("SET datafusion.execution.morsel_mode = 'required'")
                .await?;
            for ctx in [&stock, &native] {
                ctx.register_parquet(
                    "t",
                    dir.path().to_str().unwrap(),
                    ParquetReadOptions::default(),
                )
                .await?;
            }
            for sql in queries {
                assert_parity(&stock, &native, sql, "AggregateSink")
                    .await
                    .map_err(|e| {
                        DataFusionError::Execution(format!(
                            "{label} pushdown={pushdown} failed: {e}"
                        ))
                    })?;
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_sum_avg_overflow_and_decimal_precision_scale_parity() -> Result<()> {
    // 1. Int64 overflow (SUM wraps in i64, AVG stays non-wrapping f64) + Float64 NaN/Inf/-0.0
    //    + Decimal128(26, 2) Decimal256-sum boundary.
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_i64", DataType::Int64, true),
        Field::new("k_str", DataType::Utf8View, true),
        Field::new("v_i64", DataType::Int64, true),
        Field::new("v_f64", DataType::Float64, true),
        Field::new("v_d26", DataType::Decimal128(26, 2), true),
    ]));
    // 10^25 - 1 fits in Decimal128(26, 2); summing 2 rows stays valid in Decimal256.
    let big_d26: i128 = 9_999_999_999_999_999_999_999_999;
    let b1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                Some(2),
                Some(2),
                Some(3),
                Some(4),
            ])),
            Arc::new(StringViewArray::from(vec![
                Some("max"),
                Some("max"),
                Some("min"),
                Some("min"),
                Some("nulls"),
                Some("special"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(i64::MAX),
                Some(i64::MAX),
                Some(i64::MIN),
                Some(i64::MIN),
                None,
                Some(42),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(-0.0),
                Some(-0.0),
                Some(f64::INFINITY),
                Some(f64::NEG_INFINITY),
                None,
                Some(f64::NAN),
            ])),
            Arc::new(
                Decimal128Array::from(vec![
                    Some(big_d26),
                    Some(big_d26),
                    Some(-big_d26),
                    Some(-big_d26),
                    None,
                    Some(12345),
                ])
                .with_precision_and_scale(26, 2)?,
            ),
        ],
    )?;

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![b1]])?);
    let stock = SessionContext::new();
    let native = morsel_context(2);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", mem.clone())?;
    }

    for sql in [
        "SELECT SUM(v_i64), AVG(v_i64), COUNT(v_i64), COUNT(*) FROM t WHERE k_i64 = 1",
        "SELECT SUM(v_i64), AVG(v_i64), COUNT(v_i64), COUNT(*) FROM t WHERE k_i64 = 2",
        "SELECT k_i64, SUM(v_i64), AVG(v_i64), COUNT(v_i64), SUM(v_f64), AVG(v_f64), COUNT(*) FROM t GROUP BY k_i64",
        "SELECT k_str, SUM(v_i64), AVG(v_i64), SUM(v_f64), AVG(v_f64), SUM(v_d26), AVG(v_d26), COUNT(*) FROM t GROUP BY k_str",
    ] {
        assert_parity(&stock, &native, sql, "AggregateSink").await?;
    }

    // 2. Decimal128 AVG overflow parity (sum * 10^4 overflows i128 -> both stock and Morsel error).
    let ov_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("d", DataType::Decimal128(15, 2), false),
    ]));
    // Raw i128 near i128::MAX / 100 so sum * 10_000 overflows i128 during AVG finalize.
    let huge = i128::MAX / 100;
    let ov_batch = RecordBatch::try_new(
        Arc::clone(&ov_schema),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 1])),
            Arc::new(
                Decimal128Array::from(vec![huge, 0]).with_precision_and_scale(15, 2)?,
            ),
        ],
    )?;
    let ov_mem = Arc::new(MemTable::try_new(ov_schema, vec![vec![ov_batch]])?);
    for ctx in [&stock, &native] {
        ctx.register_table("ov", ov_mem.clone())?;
    }
    for sql in [
        "SELECT SUM(d), AVG(d), COUNT(*) FROM ov",
        "SELECT k, SUM(d), AVG(d), COUNT(*) FROM ov GROUP BY k",
    ] {
        let stock_plan = physical(&stock, sql).await?;
        let native_plan = physical(&native, sql).await?;
        let stock_err = collect(stock_plan, stock.task_ctx()).await.unwrap_err();
        let native_err = collect(native_plan, native.task_ctx()).await.unwrap_err();
        assert!(
            stock_err.to_string().contains("Overflow")
                && native_err.to_string().contains("Overflow"),
            "{sql}: stock={stock_err}, native={native_err}"
        );
    }

    // 3. Fused Decimal128 multiplication overflow parity (both stock and Morsel error).
    let mul_schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("a", DataType::Decimal128(38, 2), false),
        Field::new("b", DataType::Decimal128(38, 2), false),
    ]));
    let mul_batch = RecordBatch::try_new(
        Arc::clone(&mul_schema),
        vec![
            Arc::new(Int64Array::from(vec![1i64])),
            Arc::new(
                Decimal128Array::from(vec![10_i128.pow(25)])
                    .with_precision_and_scale(38, 2)?,
            ),
            Arc::new(
                Decimal128Array::from(vec![10_i128.pow(25)])
                    .with_precision_and_scale(38, 2)?,
            ),
        ],
    )?;
    let mul_mem = Arc::new(MemTable::try_new(mul_schema, vec![vec![mul_batch]])?);
    for ctx in [&stock, &native] {
        ctx.register_table("mul_ov", mul_mem.clone())?;
    }
    for sql in [
        "SELECT SUM(a * b) FROM mul_ov",
        "SELECT k, SUM(a * b) FROM mul_ov GROUP BY k",
    ] {
        let stock_plan = physical(&stock, sql).await?;
        let native_plan = physical(&native, sql).await?;
        assert!(
            collect(stock_plan, stock.task_ctx()).await.is_err(),
            "stock should overflow on {sql}"
        );
        assert!(
            collect(native_plan, native.task_ctx()).await.is_err(),
            "native should overflow on {sql}"
        );
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_sum_avg_count_spill_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_i64", DataType::Int64, true),
        Field::new("k_str", DataType::Utf8, true),
        Field::new("v_i32", DataType::Int32, true),
        Field::new("v_i64", DataType::Int64, true),
        Field::new("v_f64", DataType::Float64, true),
        Field::new("v_dec", DataType::Decimal128(15, 2), true),
        Field::new("disc", DataType::Decimal128(15, 2), true),
    ]));

    // 10,000 distinct groups across 4 partitions (20,000 rows) to exceed
    // RADIX_TRANSITION_GROUPS and force actual disk spills under a tight pool.
    let num_groups = 10_000usize;
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for (p, part) in partitions.iter_mut().enumerate() {
        for chunk in 0..5usize {
            let n = 1_000usize;
            let mut k_i64 = Vec::with_capacity(n);
            let mut k_str = Vec::with_capacity(n);
            let mut v_i32 = Vec::with_capacity(n);
            let mut v_i64 = Vec::with_capacity(n);
            let mut v_f64 = Vec::with_capacity(n);
            let mut v_dec = Vec::with_capacity(n);
            let mut disc = Vec::with_capacity(n);
            for j in 0..n {
                let row = (p * 5 + chunk) * n + j;
                let g = row % num_groups;
                let all_null_grp = g == 7;
                let is_null = all_null_grp || row.is_multiple_of(13);
                k_i64.push((g != 0).then_some(g as i64));
                k_str.push((g != 0).then(|| format!("grp-{g:06}")));
                v_i32.push((!is_null).then_some((g as i32) * 3 - 50));
                v_i64.push(if g == 5 {
                    Some(i64::MAX)
                } else {
                    (!is_null).then_some((g as i64) * 17 - 100)
                });
                v_f64.push((!is_null).then_some((g as f64) * 0.5));
                v_dec.push((!is_null).then_some(((g as i128) + 1) * 100 + 25));
                disc.push((!is_null).then_some((g % 10) as i128));
            }
            part.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(k_i64)),
                    Arc::new(StringArray::from(k_str)),
                    Arc::new(Int32Array::from(v_i32)),
                    Arc::new(Int64Array::from(v_i64)),
                    Arc::new(Float64Array::from(v_f64)),
                    Arc::new(
                        Decimal128Array::from(v_dec).with_precision_and_scale(15, 2)?,
                    ),
                    Arc::new(
                        Decimal128Array::from(disc).with_precision_and_scale(15, 2)?,
                    ),
                ],
            )?);
        }
    }

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);
    let stock = SessionContext::new();
    stock.register_table("t", mem.clone())?;

    let spill_queries = [
        // DirectGroupedState spill path (single Int64 key + shared Float64/Decimal128 SUM/AVG/COUNT + fused Decimal128)
        "SELECT
            k_i64,
            SUM(v_i32), COUNT(v_i32),
            SUM(v_i64), COUNT(v_i64),
            SUM(v_f64), AVG(v_f64),
            SUM(v_dec), AVG(v_dec),
            SUM(v_dec * (1 - disc)),
            COUNT(*)
         FROM t GROUP BY k_i64",
        // GroupedState spill path (single Int64 key with Int32/Int64 AVG + multi-column key + shared SUM/AVG/COUNT)
        "SELECT
            k_i64,
            SUM(v_i32), AVG(v_i32), COUNT(v_i32),
            SUM(v_i64), AVG(v_i64), COUNT(v_i64),
            SUM(v_f64), AVG(v_f64),
            SUM(v_dec), AVG(v_dec),
            COUNT(*)
         FROM t GROUP BY k_i64",
        "SELECT
            k_str, k_i64,
            SUM(v_i32), AVG(v_i32), COUNT(v_i32),
            SUM(v_i64), AVG(v_i64),
            SUM(v_f64), AVG(v_f64),
            SUM(v_dec), AVG(v_dec),
            SUM(v_dec * (1 - disc)),
            COUNT(*)
         FROM t GROUP BY k_str, k_i64",
    ];

    for sql in spill_queries {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let spill_dir = TempDir::new()?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .with_temp_file_path(spill_dir.path())
            .build_arc()?;
        let mut cfg = SessionConfig::new().with_batch_size(512);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(4).unwrap(),
            )))
            .build();
        let native = SessionContext::new_with_state(state);
        native.register_table("t", mem.clone())?;

        let stock_plan = physical(&stock, sql).await?;
        let native_plan = physical(&native, sql).await?;
        assert_eq!(native_plan.name(), "MorselExec");
        assert_eq!(native_plan.schema(), stock_plan.schema());

        let expected = collect(stock_plan, stock.task_ctx()).await?;
        let actual = collect(Arc::clone(&native_plan), native.task_ctx()).await?;
        assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");
        assert!(
            native_plan
                .metrics()
                .and_then(|m| m.spill_count())
                .unwrap_or(0)
                > 0,
            "expected spill_count > 0 on {sql}"
        );
        assert!(
            native_plan
                .metrics()
                .and_then(|m| m.spilled_bytes())
                .unwrap_or(0)
                > 0,
            "expected spilled_bytes > 0 on {sql}"
        );
        drop(native_plan);
        assert_eq!(pool.reserved(), 0, "memory leak after spill on {sql}");
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ungrouped_float64_sum_avg_exact_parity_with_stock() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("f", DataType::Float64, false),
        Field::new("f_null", DataType::Float64, true),
        Field::new("gate", DataType::Int32, false),
    ]));
    let n = 4096usize;
    let f_vals: Vec<f64> = (0..n)
        .map(|i| (i as f64) * 0.1 + 1e-7 * (i as f64).sin())
        .collect();
    let f_null_vals: Vec<Option<f64>> = (0..n)
        .map(|i| (!i.is_multiple_of(13)).then_some(f_vals[i]))
        .collect();
    let gates: Vec<i32> = (0..n).map(|i| (i % 10) as i32).collect();
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Float64Array::from(f_vals)),
            Arc::new(Float64Array::from(f_null_vals)),
            Arc::new(Int32Array::from(gates)),
        ],
    )?;

    let mem = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![batch.clone()]],
    )?);
    let dir = TempDir::new()?;
    write_parquet_files(&dir, &schema, &[vec![batch]], 4096)?;

    let queries = [
        "SELECT SUM(f) FROM t",
        "SELECT SUM(f), MIN(f) FROM t",
        "SELECT AVG(f) FROM t",
        "SELECT AVG(f), COUNT(*) FROM t",
        "SELECT SUM(f), AVG(f), COUNT(*) FROM t",
        "SELECT SUM(f), AVG(f), COUNT(*) FROM t WHERE gate >= 3",
        "SELECT SUM(f), MIN(f) FROM t WHERE gate >= 3",
        "SELECT SUM(f_null) FROM t",
        "SELECT SUM(f_null), AVG(f_null), COUNT(f_null), COUNT(*) FROM t",
        "SELECT SUM(f_null), AVG(f_null), COUNT(f_null), COUNT(*) FROM t WHERE gate >= 3",
    ];

    // Single-partition MemTable: stock and morsel process the same batch in the same order.
    let cfg = SessionConfig::new().with_target_partitions(1);
    let stock = SessionContext::new_with_config(cfg.clone());
    let native = morsel_context_with_config(1, cfg);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", mem.clone())?;
    }
    for sql in queries {
        assert_parity(&stock, &native, sql, "AggregateSink").await?;
    }

    // Parquet with pushdown_filters = false and true.
    for pushdown in [false, true] {
        let mut pq_cfg = SessionConfig::new().with_target_partitions(1);
        pq_cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        pq_cfg.options_mut().execution.collect_statistics = false;
        let stock = SessionContext::new_with_config(pq_cfg.clone());
        let native = morsel_context_with_config(1, pq_cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
        }
        for sql in queries {
            assert_parity(&stock, &native, sql, "AggregateSink").await?;
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn int64_sum_avg_above_2_to_53_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k_i64", DataType::Int64, false),
        Field::new("k_str", DataType::Utf8View, false),
        Field::new("v_i64", DataType::Int64, true),
        Field::new("v_i64_nn", DataType::Int64, false),
    ]));
    let p53: i64 = 1i64 << 53;
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1i64, 1, 1, 2, 2, 2, 3, 3, 4])),
            Arc::new(StringViewArray::from(vec![
                "g1", "g1", "g1", "g2", "g2", "g2", "g3", "g3", "g4",
            ])),
            Arc::new(Int64Array::from(vec![
                Some(p53 + 1),
                Some(p53 + 1),
                Some(p53 + 1),
                Some(p53),
                Some(1),
                Some(1),
                Some(i64::MAX),
                Some(i64::MAX),
                None,
            ])),
            Arc::new(Int64Array::from(vec![
                p53 + 1,
                p53 + 1,
                p53 + 1,
                p53,
                1,
                1,
                i64::MAX,
                i64::MAX,
                0,
            ])),
        ],
    )?;

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![batch]])?);
    let cfg = SessionConfig::new().with_target_partitions(1);
    let stock = SessionContext::new_with_config(cfg.clone());
    let native = morsel_context_with_config(1, cfg);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", mem.clone())?;
    }

    for sql in [
        "SELECT AVG(v_i64) FROM t WHERE k_i64 = 1",
        "SELECT SUM(v_i64), AVG(v_i64) FROM t WHERE k_i64 = 1",
        "SELECT SUM(v_i64), AVG(v_i64), COUNT(v_i64), COUNT(*) FROM t WHERE k_i64 = 1",
        "SELECT SUM(v_i64_nn), AVG(v_i64_nn), COUNT(*) FROM t WHERE k_i64 = 1",
        "SELECT SUM(v_i64), AVG(v_i64) FROM t WHERE k_i64 = 2",
        "SELECT SUM(v_i64), AVG(v_i64) FROM t WHERE k_i64 = 3",
        "SELECT k_i64, SUM(v_i64), AVG(v_i64), COUNT(v_i64), SUM(v_i64_nn), AVG(v_i64_nn), COUNT(*) FROM t GROUP BY k_i64",
        "SELECT k_str, SUM(v_i64), AVG(v_i64), COUNT(v_i64), SUM(v_i64_nn), AVG(v_i64_nn), COUNT(*) FROM t GROUP BY k_str",
    ] {
        assert_parity(&stock, &native, sql, "AggregateSink").await?;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn radix_chunk_direct_grouped_and_group_count_zero_slice_parity() -> Result<()> {
    // 12,000 distinct groups (> RADIX_TRANSITION_GROUPS = 4,096) across 8 batches
    // with NULL keys and NULL values exercises `RadixChunk` + `merge_partial_slice`
    // in both `DirectGrouped` and `GroupCount`.
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, true),
        Field::new("v_i64", DataType::Int64, true),
        Field::new("v_f64", DataType::Float64, true),
    ]));
    let mut parts = Vec::with_capacity(4);
    for p in 0..4i64 {
        let mut batches = Vec::with_capacity(2);
        for b in 0..2i64 {
            let base = (p * 2 + b) * 4_096;
            let ks: Vec<Option<i64>> = (0..4_096i64)
                .map(|i| {
                    let id = base + i;
                    if id % 101 == 0 {
                        None
                    } else {
                        Some(id % 12_000)
                    }
                })
                .collect();
            let vi: Vec<Option<i64>> = (0..4_096i64)
                .map(|i| {
                    let id = base + i;
                    if id % 7 == 0 {
                        None
                    } else {
                        Some((id % 500) - 250)
                    }
                })
                .collect();
            let vf: Vec<Option<f64>> = (0..4_096i64)
                .map(|i| {
                    let id = base + i;
                    if id % 11 == 0 {
                        None
                    } else {
                        Some(((id % 200) as f64) * 0.25)
                    }
                })
                .collect();
            batches.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vi)),
                    Arc::new(Float64Array::from(vf)),
                ],
            )?);
        }
        parts.push(batches);
    }

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);
    let cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(1024);
    let stock = SessionContext::new_with_config(cfg.clone());
    let native = morsel_context_with_config(4, cfg);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", mem.clone())?;
    }

    assert_parity(
        &stock,
        &native,
        "SELECT k, COUNT(*) FROM t GROUP BY k",
        "GroupCountSink",
    )
    .await?;
    assert_parity(
        &stock,
        &native,
        "SELECT k, COUNT(*), COUNT(v_i64), SUM(v_i64), MIN(v_i64), MAX(v_i64), AVG(v_f64) \
         FROM t GROUP BY k",
        "AggregateSink",
    )
    .await?;
    Ok(())
}

fn collect_owned_rows(batches: &[RecordBatch]) -> Result<Vec<OwnedRow>> {
    let Some(first) = batches.first() else {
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

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limited_distinct_sql_parity_and_early_termination() -> Result<()> {
    use std::collections::HashSet;

    // 12 Parquet files x 3 row groups each = 36 row groups, high cardinality
    // keys with NULLs, duplicates across files, and a filter column.
    let schema = Arc::new(Schema::new(vec![
        Field::new("uid", DataType::Int64, true),
        Field::new("phrase", DataType::Utf8, true),
        Field::new("bucket", DataType::Int32, false),
    ]));
    let dir = TempDir::new()?;
    let total_files = 12usize;
    let rgs_per_file = 3usize;
    let rows_per_rg = 256usize;
    let total_rgs = total_files * rgs_per_file;

    for f in 0..total_files {
        let path = dir.path().join(format!("part_{f:02}.parquet"));
        let file = File::create(&path)?;
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .build();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
        for rg in 0..rgs_per_file {
            let base = (f * rgs_per_file + rg) * rows_per_rg;
            let uids: Vec<Option<i64>> = (0..rows_per_rg)
                .map(|i| {
                    let g = base + i;
                    if g.is_multiple_of(17) {
                        None
                    } else {
                        // Mix of unique and repeated keys across row groups.
                        Some((g / 2) as i64)
                    }
                })
                .collect();
            let phrases: Vec<Option<String>> = (0..rows_per_rg)
                .map(|i| {
                    let g = base + i;
                    if g.is_multiple_of(23) {
                        None
                    } else {
                        Some(format!("phrase_{}", g % 1500))
                    }
                })
                .collect();
            let buckets: Vec<i32> =
                (0..rows_per_rg).map(|i| ((base + i) % 5) as i32).collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(uids)),
                    Arc::new(StringArray::from(phrases)),
                    Arc::new(Int32Array::from(buckets)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    // Small-cardinality table (only 4 distinct groups including NULLs) for
    // fewer-than-K and OFFSET edge cases.
    let small_schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int64, true),
        Field::new("b", DataType::Utf8, true),
    ]));
    let small_batch = RecordBatch::try_new(
        Arc::clone(&small_schema),
        vec![
            Arc::new(Int64Array::from(vec![
                Some(1),
                Some(1),
                None,
                None,
                Some(2),
                Some(2),
                Some(1),
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("x"),
                Some("y"),
                Some("y"),
                None,
                None,
                None,
                None,
            ])),
        ],
    )?;
    // 5 distinct pairs: (1,'x'), (NULL,'y'), (2,NULL), (1,NULL), (NULL,NULL)
    let small_mem = Arc::new(MemTable::try_new(
        Arc::clone(&small_schema),
        vec![vec![small_batch.clone()], vec![small_batch]],
    )?);

    // Cross-file 1-key-per-file Parquet table (20 files, 1 distinct key per file)
    // to prove cross-worker deduplication cancels early even when no single file
    // reaches K distinct keys on its own.
    let per_file_dir = TempDir::new()?;
    let per_file_schema =
        Arc::new(Schema::new(vec![Field::new("k", DataType::Int64, false)]));
    for f in 0..20usize {
        let path = per_file_dir.path().join(format!("f_{f:02}.parquet"));
        let file = File::create(&path)?;
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&per_file_schema), None)?;
        let batch = RecordBatch::try_new(
            Arc::clone(&per_file_schema),
            vec![Arc::new(Int64Array::from(vec![f as i64; 128]))],
        )?;
        writer.write(&batch)?;
        writer.close()?;
    }

    for pushdown in [false, true] {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(64);
        cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = morsel_context_with_config(4, cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;

        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "hits_t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_parquet(
                "per_file_t",
                per_file_dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_table("small_t", small_mem.clone())?;
        }

        // Full distinct oracles.
        let full_hits: HashSet<OwnedRow> = collect_owned_rows(
            &stock
                .sql("SELECT DISTINCT uid, phrase FROM hits_t")
                .await?
                .collect()
                .await?,
        )?
        .into_iter()
        .collect();
        let full_hits_filtered: HashSet<OwnedRow> = collect_owned_rows(
            &stock
                .sql("SELECT DISTINCT uid, phrase FROM hits_t WHERE bucket = 2")
                .await?
                .collect()
                .await?,
        )?
        .into_iter()
        .collect();
        let full_small: HashSet<OwnedRow> = collect_owned_rows(
            &stock
                .sql("SELECT DISTINCT a, b FROM small_t")
                .await?
                .collect()
                .await?,
        )?
        .into_iter()
        .collect();
        assert_eq!(full_small.len(), 5);

        // 1. GROUP BY ... LIMIT K and SELECT DISTINCT ... LIMIT K + OFFSET on Parquet.
        for (sql, expected_count, oracle, must_early_stop) in [
            (
                "SELECT uid, phrase FROM hits_t GROUP BY uid, phrase LIMIT 10",
                10usize,
                &full_hits,
                true,
            ),
            (
                "SELECT DISTINCT uid, phrase FROM hits_t LIMIT 10",
                10usize,
                &full_hits,
                true,
            ),
            (
                "SELECT DISTINCT uid, phrase FROM hits_t LIMIT 7 OFFSET 5",
                7usize,
                &full_hits,
                true,
            ),
            (
                "SELECT uid, phrase FROM hits_t WHERE bucket = 2 GROUP BY uid, phrase LIMIT 6",
                6usize,
                &full_hits_filtered,
                true,
            ),
            (
                "SELECT DISTINCT uid, phrase FROM hits_t LIMIT 0",
                0usize,
                &full_hits,
                true,
            ),
            (
                "SELECT uid, phrase FROM hits_t GROUP BY uid, phrase LIMIT 0 OFFSET 10",
                0usize,
                &full_hits,
                true,
            ),
        ] {
            let plan = physical(&native, sql).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            if expected_count > 0 {
                assert!(
                    display.contains("LimitedDistinctSink"),
                    "expected LimitedDistinctSink for `{sql}`, got:\n{display}"
                );
            } else {
                assert!(
                    display.contains("MorselExec:"),
                    "expected native MorselExec for `{sql}`, got:\n{display}"
                );
            }
            // Execute twice (concurrently!) to verify zero cross-run state leakage.
            let (actual, concurrent) = tokio::try_join!(
                collect(Arc::clone(&plan), native.task_ctx()),
                collect(Arc::clone(&plan), native.task_ctx()),
            )?;
            for batches in [&actual, &concurrent] {
                let rows = collect_owned_rows(batches)?;
                assert_eq!(rows.len(), expected_count, "{sql} (pushdown={pushdown})");
                let unique: HashSet<OwnedRow> = rows.into_iter().collect();
                assert_eq!(
                    unique.len(),
                    expected_count,
                    "duplicate group returned for `{sql}`"
                );
                for r in &unique {
                    assert!(oracle.contains(r), "returned row not in oracle for `{sql}`");
                }
            }
            let claimed = metric(plan.as_ref(), "parquet_morsels_claimed");
            if expected_count == 0 {
                assert_eq!(claimed, 0, "LIMIT 0 must claim 0 RGs for `{sql}`");
            } else if must_early_stop {
                // Two runs combined must still claim strictly fewer than 2 * total_rgs.
                assert!(
                    claimed < total_rgs,
                    "expected early scan cancellation (< {total_rgs} RGs across 2 runs), claimed {claimed} for `{sql}`"
                );
            }
        }

        // 2. Cross-file 1-key-per-file early cancellation.
        let pf_sql = "SELECT DISTINCT k FROM per_file_t LIMIT 5";
        let pf_plan = physical(&native, pf_sql).await?;
        let pf_batches = collect(Arc::clone(&pf_plan), native.task_ctx()).await?;
        let pf_rows = collect_owned_rows(&pf_batches)?;
        assert_eq!(pf_rows.len(), 5);
        let pf_unique: HashSet<OwnedRow> = pf_rows.into_iter().collect();
        assert_eq!(pf_unique.len(), 5);
        let pf_claimed = metric(pf_plan.as_ref(), "parquet_morsels_claimed");
        assert!(
            pf_claimed < 20,
            "expected cross-worker early cancellation (< 20 files), claimed {pf_claimed}"
        );

        // 3. Fewer-than-K distinct groups, NULL keys, OFFSET edge cases, post-projection.
        for (sql, expected_count) in [
            ("SELECT DISTINCT a, b FROM small_t LIMIT 20", 5usize),
            ("SELECT a, b FROM small_t GROUP BY a, b LIMIT 20", 5usize),
            (
                "SELECT DISTINCT a, b FROM small_t LIMIT 10 OFFSET 3",
                2usize,
            ),
            (
                "SELECT DISTINCT a, b FROM small_t LIMIT 10 OFFSET 5",
                0usize,
            ),
            (
                "SELECT DISTINCT a, b FROM small_t LIMIT 10 OFFSET 99",
                0usize,
            ),
            ("SELECT DISTINCT a, b FROM small_t LIMIT 0", 0usize),
        ] {
            let plan = physical(&native, sql).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            if sql.contains("LIMIT 0") {
                assert!(display.contains("MorselExec:"), "{display}");
            } else {
                assert!(
                    display.contains("LimitedDistinctSink"),
                    "expected LimitedDistinctSink for `{sql}`, got:\n{display}"
                );
            }
            let actual = collect(plan, native.task_ctx()).await?;
            let rows = collect_owned_rows(&actual)?;
            assert_eq!(rows.len(), expected_count, "{sql}");
            let unique: HashSet<OwnedRow> = rows.into_iter().collect();
            assert_eq!(unique.len(), expected_count, "{sql}");
            for r in &unique {
                assert!(full_small.contains(r), "row not in oracle for `{sql}`");
            }
        }

        // 4. Projection above DISTINCT + LIMIT.
        let proj_sql = "SELECT COALESCE(a, -1) + 10 AS x FROM (SELECT DISTINCT a FROM small_t) LIMIT 2";
        let proj_plan = physical(&native, proj_sql).await?;
        let proj_display = displayable(proj_plan.as_ref()).indent(false).to_string();
        assert!(
            proj_display.contains("LimitedDistinctSink"),
            "{proj_display}"
        );
        let proj_actual = collect(proj_plan, native.task_ctx()).await?;
        let proj_rows = collect_owned_rows(&proj_actual)?;
        assert_eq!(proj_rows.len(), 2);

        // 5. ORDER BY must still use TopNSink (NOT LimitedDistinctSink), and
        //    HAVING must NOT bypass Filter.
        let ord_plan =
            physical(&native, "SELECT DISTINCT a FROM small_t ORDER BY a LIMIT 2")
                .await?;
        let ord_display = displayable(ord_plan.as_ref()).indent(false).to_string();
        assert!(
            !ord_display.contains("LimitedDistinctSink")
                && ord_display.contains("TopNSink"),
            "{ord_display}"
        );
        let having_plan = physical(
            &native,
            "SELECT a FROM small_t GROUP BY a HAVING COUNT(*) > 1 LIMIT 2",
        )
        .await?;
        let having_display = displayable(having_plan.as_ref()).indent(false).to_string();
        assert!(
            !having_display.contains("LimitedDistinctSink")
                && !having_display.contains("LimitedAggregateSink"),
            "{having_display}"
        );
        let having_actual = collect(having_plan, native.task_ctx()).await?;
        assert_eq!(
            having_actual
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            2
        );
    }

    // 6. Direct `LogicalPlan::Distinct` (bypassing `ReplaceDistinctWithAggregate`).
    {
        use datafusion::logical_expr::LogicalPlanBuilder;
        let native = morsel_context(4);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        native.register_table("small_t", small_mem.clone())?;
        let table = native.table("small_t").await?;
        let lp = LogicalPlanBuilder::from(table.into_unoptimized_plan())
            .distinct()?
            .limit(1, Some(3))?
            .build()?;
        let plan = native.state().create_physical_plan(&lp).await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("LimitedDistinctSink"),
            "expected LimitedDistinctSink for LogicalPlan::Distinct, got:\n{display}"
        );
        let batches = collect(plan, native.task_ctx()).await?;
        let rows = collect_owned_rows(&batches)?;
        assert_eq!(rows.len(), 3);
        let unique: HashSet<OwnedRow> = rows.into_iter().collect();
        assert_eq!(unique.len(), 3);

        // Also test unoptimized LogicalPlan::Distinct + LIMIT 0 directly!
        let table0 = native.table("small_t").await?;
        let lp0 = LogicalPlanBuilder::from(table0.into_unoptimized_plan())
            .distinct()?
            .limit(2, Some(0))?
            .build()?;
        let plan0 = native.state().create_physical_plan(&lp0).await?;
        let batches0 = collect(plan0, native.task_ctx()).await?;
        assert_eq!(batches0.iter().map(RecordBatch::num_rows).sum::<usize>(), 0);
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limited_aggregate_frozen_group_sql_parity_and_dynamic_filter() -> Result<()> {
    use std::collections::HashMap as StdHashMap;

    // Multi-file Parquet table mimicking ClickBench q17:
    // (uid: Int64 nullable, phrase: Utf8 nullable, val: Int64 nullable, fval: Float64 nullable, gate: Int32)
    // Ensure early keys ALSO appear in late files/RGs so Phase 1 -> Phase 2
    // accumulation and dynamic IN-list pushdown are thoroughly verified!
    let schema = Arc::new(Schema::new(vec![
        Field::new("uid", DataType::Int64, true),
        Field::new("phrase", DataType::Utf8, true),
        Field::new("val", DataType::Int64, true),
        Field::new("fval", DataType::Float64, true),
        Field::new("gate", DataType::Int32, false),
    ]));
    let dir = TempDir::new()?;
    let num_files = 10usize;
    let rgs_per_file = 3usize;
    let rows_per_rg = 200usize;

    for f in 0..num_files {
        let path = dir.path().join(format!("hits_{f:02}.parquet"));
        let file = File::create(&path)?;
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(rows_per_rg))
            .build();
        let mut writer = ArrowWriter::try_new(file, Arc::clone(&schema), Some(props))?;
        for rg in 0..rgs_per_file {
            let mut uids = Vec::with_capacity(rows_per_rg);
            let mut phrases = Vec::with_capacity(rows_per_rg);
            let mut vals = Vec::with_capacity(rows_per_rg);
            let mut fvals = Vec::with_capacity(rows_per_rg);
            let mut gates = Vec::with_capacity(rows_per_rg);
            for i in 0..rows_per_rg {
                let g = (f * rgs_per_file + rg) * rows_per_rg + i;
                // First 12 keys repeat across ALL files (including NULL uid and all-NULL val!).
                if i < 12 {
                    match i {
                        0 => {
                            uids.push(None);
                            phrases.push(Some("null_uid_key".to_string()));
                            vals.push(Some(7));
                            fvals.push(Some(1.5));
                        }
                        1 => {
                            uids.push(Some(101));
                            phrases.push(None);
                            // All-NULL `val` for this group -> SUM(val) MUST be NULL, NOT 0!
                            vals.push(None);
                            fvals.push(None);
                        }
                        2 => {
                            uids.push(None);
                            phrases.push(None);
                            vals.push(Some(13));
                            fvals.push(Some(2.25));
                        }
                        k => {
                            uids.push(Some(100 + k as i64));
                            phrases.push(Some(format!("hot_{k}")));
                            vals.push(if g.is_multiple_of(3) {
                                None
                            } else {
                                Some((k * 10 + f) as i64)
                            });
                            fvals.push(Some((k as f64) * 0.5));
                        }
                    }
                } else {
                    // High-cardinality unique keys to trigger freezing quickly.
                    uids.push(Some(10_000 + g as i64));
                    phrases.push(Some(format!("cold_{}", g % 2000)));
                    vals.push(Some((g % 50) as i64));
                    fvals.push(Some((g % 25) as f64));
                }
                gates.push((g % 4) as i32);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(uids)),
                    Arc::new(StringArray::from(phrases)),
                    Arc::new(Int64Array::from(vals)),
                    Arc::new(Float64Array::from(fvals)),
                    Arc::new(Int32Array::from(gates)),
                ],
            )?;
            writer.write(&batch)?;
            writer.flush()?;
        }
        writer.close()?;
    }

    // Small table with only 3 distinct groups (< LIMIT 10) to test unfrozen finalize path.
    let small_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![Some(1), Some(1), None, Some(2)])),
            Arc::new(StringArray::from(vec![
                Some("a"),
                Some("a"),
                Some("b"),
                None,
            ])),
            Arc::new(Int64Array::from(vec![Some(10), Some(20), None, Some(5)])),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(3.0),
                None,
                Some(2.0),
            ])),
            Arc::new(Int32Array::from(vec![1, 1, 2, 2])),
        ],
    )?;
    let small_mem = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![small_batch]],
    )?);

    // Build oracle helper: map key OwnedRow (first 2 cols) -> full OwnedRow.
    let build_oracle = |batches: &[RecordBatch],
                        key_cols: usize|
     -> Result<StdHashMap<OwnedRow, OwnedRow>> {
        let mut map = StdHashMap::new();
        let Some(first) = batches.first() else {
            return Ok(map);
        };
        let all_fields: Vec<SortField> = first
            .schema()
            .fields()
            .iter()
            .map(|f| SortField::new(f.data_type().clone()))
            .collect();
        let key_fields = all_fields[..key_cols].to_vec();
        let key_conv = RowConverter::new(key_fields)?;
        let full_conv = RowConverter::new(all_fields)?;
        for b in batches {
            if b.num_rows() == 0 {
                continue;
            }
            let kr = key_conv.convert_columns(&b.columns()[..key_cols])?;
            let fr = full_conv.convert_columns(b.columns())?;
            for (k, f) in kr.iter().zip(fr.iter()) {
                map.insert(k.owned(), f.owned());
            }
        }
        Ok(map)
    };

    for pushdown in [false, true] {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(64);
        cfg.options_mut().execution.parquet.pushdown_filters = pushdown;
        let stock = SessionContext::new_with_config(cfg.clone());
        let native = morsel_context_with_config(4, cfg);
        native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;

        for ctx in [&stock, &native] {
            ctx.register_parquet(
                "hits_t",
                dir.path().to_str().unwrap(),
                ParquetReadOptions::default(),
            )
            .await?;
            ctx.register_table("small_t", small_mem.clone())?;
        }

        // Full GROUP BY oracles for q17 shape, multi-aggregate shape, and filtered shape.
        let q17_oracle = build_oracle(
            &stock
                .sql("SELECT uid, phrase, COUNT(*) FROM hits_t GROUP BY uid, phrase")
                .await?
                .collect()
                .await?,
            2,
        )?;
        let multi_oracle = build_oracle(
            &stock
                .sql(
                    "SELECT uid, phrase, COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val), AVG(val) \
                     FROM hits_t GROUP BY uid, phrase",
                )
                .await?
                .collect()
                .await?,
            2,
        )?;
        let filtered_oracle = build_oracle(
            &stock
                .sql(
                    "SELECT uid, phrase, COUNT(*), SUM(val) \
                     FROM hits_t WHERE gate >= 2 GROUP BY uid, phrase",
                )
                .await?
                .collect()
                .await?,
            2,
        )?;

        for (sql, expected_rows, oracle) in [
            (
                "SELECT uid, phrase, COUNT(*) FROM hits_t GROUP BY uid, phrase LIMIT 10",
                10usize,
                &q17_oracle,
            ),
            (
                "SELECT uid, phrase, COUNT(*) FROM hits_t GROUP BY uid, phrase LIMIT 8 OFFSET 4",
                8usize,
                &q17_oracle,
            ),
            (
                "SELECT uid, phrase, COUNT(*) FROM hits_t GROUP BY uid, phrase LIMIT 0",
                0usize,
                &q17_oracle,
            ),
            (
                "SELECT uid, phrase, COUNT(*), COUNT(val), SUM(val), MIN(val), MAX(val), AVG(val) \
                 FROM hits_t GROUP BY uid, phrase LIMIT 12",
                12usize,
                &multi_oracle,
            ),
            (
                "SELECT uid, phrase, COUNT(*), SUM(val) \
                 FROM hits_t WHERE gate >= 2 GROUP BY uid, phrase LIMIT 10",
                10usize,
                &filtered_oracle,
            ),
        ] {
            let plan = physical(&native, sql).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            if expected_rows > 0 {
                assert!(
                    display.contains("LimitedAggregateSink"),
                    "expected LimitedAggregateSink for `{sql}`, got:\n{display}"
                );
            } else {
                assert!(
                    display.contains("MorselExec:"),
                    "expected native MorselExec for `{sql}`, got:\n{display}"
                );
            }
            let (actual, concurrent) = tokio::try_join!(
                collect(Arc::clone(&plan), native.task_ctx()),
                collect(Arc::clone(&plan), native.task_ctx()),
            )?;
            for batches in [&actual, &concurrent] {
                let actual_map = build_oracle(batches, 2)?;
                let n_rows: usize = batches.iter().map(RecordBatch::num_rows).sum();
                assert_eq!(n_rows, expected_rows, "{sql} (pushdown={pushdown})");
                assert_eq!(actual_map.len(), expected_rows, "duplicate keys in `{sql}`");
                for (k, actual_full) in &actual_map {
                    let expected_full = oracle.get(k).unwrap_or_else(|| {
                        panic!(
                            "key missing from oracle for `{sql}` (pushdown={pushdown})"
                        )
                    });
                    assert_eq!(
                        actual_full, expected_full,
                        "aggregate mismatch for frozen group in `{sql}` (pushdown={pushdown})"
                    );
                }
            }
            if expected_rows == 0 {
                assert_eq!(
                    metric(plan.as_ref(), "parquet_morsels_claimed"),
                    0,
                    "LIMIT 0 must claim 0 RGs"
                );
            } else {
                assert!(
                    metric(plan.as_ref(), "frozen_group_dynamic_filters_pushed") >= 2,
                    "expected dynamic IN filter pushed on both runs for `{sql}` (pushdown={pushdown})"
                );
            }
        }

        // Disjoint-key-range 20-file x 3-RG = 60-RG Parquet table: dynamic IN
        // filter must push AND prune row groups (`parquet_morsels_claimed < 60`).
        {
            let disjoint_dir = TempDir::new()?;
            let disjoint_schema = Arc::new(Schema::new(vec![
                Field::new("uid", DataType::Int64, false),
                Field::new("phrase", DataType::Utf8, false),
            ]));
            let d_files = 20usize;
            let d_rgs_per_file = 3usize;
            let d_rows_per_rg = 128usize;
            let d_total_rgs = d_files * d_rgs_per_file;
            for f in 0..d_files {
                let path = disjoint_dir.path().join(format!("d_{f:02}.parquet"));
                let file = File::create(&path)?;
                let props = WriterProperties::builder()
                    .set_max_row_group_row_count(Some(d_rows_per_rg))
                    .build();
                let mut writer = ArrowWriter::try_new(
                    file,
                    Arc::clone(&disjoint_schema),
                    Some(props),
                )?;
                for rg in 0..d_rgs_per_file {
                    let base = ((f * d_rgs_per_file + rg) * 1000) as i64;
                    let uids: Vec<i64> =
                        (0..d_rows_per_rg).map(|i| base + (i / 2) as i64).collect();
                    let phrases: Vec<String> = (0..d_rows_per_rg)
                        .map(|i| format!("p_{}", base + (i / 2) as i64))
                        .collect();
                    let batch = RecordBatch::try_new(
                        Arc::clone(&disjoint_schema),
                        vec![
                            Arc::new(Int64Array::from(uids)),
                            Arc::new(StringArray::from(phrases)),
                        ],
                    )?;
                    writer.write(&batch)?;
                    writer.flush()?;
                }
                writer.close()?;
            }
            for ctx in [&stock, &native] {
                ctx.register_parquet(
                    "disjoint_t",
                    disjoint_dir.path().to_str().unwrap(),
                    ParquetReadOptions::default(),
                )
                .await?;
            }
            let d_oracle = build_oracle(
                &stock
                    .sql("SELECT uid, phrase, COUNT(*) FROM disjoint_t GROUP BY uid, phrase")
                    .await?
                    .collect()
                    .await?,
                2,
            )?;
            let d_sql = "SELECT uid, phrase, COUNT(*) FROM disjoint_t GROUP BY uid, phrase LIMIT 10";
            let d_plan = physical(&native, d_sql).await?;
            let d_batches = collect(Arc::clone(&d_plan), native.task_ctx()).await?;
            let d_actual = build_oracle(&d_batches, 2)?;
            assert_eq!(d_actual.len(), 10);
            for (k, v) in &d_actual {
                assert_eq!(d_oracle.get(k), Some(v));
            }
            let pushed = metric(d_plan.as_ref(), "frozen_group_dynamic_filters_pushed");
            let claimed = metric(d_plan.as_ref(), "parquet_morsels_claimed");
            assert_eq!(
                pushed, 1,
                "expected frozen_group_dynamic_filters_pushed == 1 (pushdown={pushdown})"
            );
            assert!(
                claimed < d_total_rgs,
                "expected dynamic IN filter to prune disjoint RGs (< {d_total_rgs}), claimed {claimed} (pushdown={pushdown})"
            );
        }

        // Fewer than K distinct groups (unfrozen path) + OFFSET edge cases.
        let small_oracle = build_oracle(
            &stock
                .sql("SELECT uid, phrase, COUNT(*), SUM(val), MIN(val), MAX(val) FROM small_t GROUP BY uid, phrase")
                .await?
                .collect()
                .await?,
            2,
        )?;
        assert_eq!(small_oracle.len(), 3);
        for (sql, expected_rows) in [
            (
                "SELECT uid, phrase, COUNT(*), SUM(val), MIN(val), MAX(val) FROM small_t GROUP BY uid, phrase LIMIT 10",
                3usize,
            ),
            (
                "SELECT uid, phrase, COUNT(*), SUM(val), MIN(val), MAX(val) FROM small_t GROUP BY uid, phrase LIMIT 10 OFFSET 2",
                1usize,
            ),
            (
                "SELECT uid, phrase, COUNT(*), SUM(val), MIN(val), MAX(val) FROM small_t GROUP BY uid, phrase LIMIT 10 OFFSET 5",
                0usize,
            ),
        ] {
            let plan = physical(&native, sql).await?;
            let batches = collect(plan, native.task_ctx()).await?;
            let actual_map = build_oracle(&batches, 2)?;
            assert_eq!(actual_map.len(), expected_rows, "{sql}");
            for (k, v) in &actual_map {
                assert_eq!(small_oracle.get(k), Some(v), "{sql}");
            }
        }

        // Float group key gracefully falls back to AggregateSink + Limit with exact parity.
        let float_sql = "SELECT fval, COUNT(*) FROM hits_t GROUP BY fval LIMIT 5";
        let float_plan = physical(&native, float_sql).await?;
        let float_display = displayable(float_plan.as_ref()).indent(false).to_string();
        assert!(
            !float_display.contains("LimitedAggregateSink")
                && float_display.contains("AggregateSink"),
            "{float_display}"
        );
        let float_batches = collect(float_plan, native.task_ctx()).await?;
        assert_eq!(
            float_batches
                .iter()
                .map(RecordBatch::num_rows)
                .sum::<usize>(),
            5
        );

        // HAVING must NOT be bypassed.
        let having_sql = "SELECT uid, phrase, COUNT(*) FROM hits_t GROUP BY uid, phrase HAVING COUNT(*) > 5 LIMIT 5";
        let having_plan = physical(&native, having_sql).await?;
        let having_display = displayable(having_plan.as_ref()).indent(false).to_string();
        assert!(
            !having_display.contains("LimitedAggregateSink"),
            "{having_display}"
        );
        let having_batches = collect(having_plan, native.task_ctx()).await?;
        let having_map = build_oracle(&having_batches, 2)?;
        assert_eq!(having_map.len(), 5);
        for (k, v) in &having_map {
            assert_eq!(q17_oracle.get(k), Some(v));
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn limited_aggregate_and_distinct_primitive_fast_paths_parity() -> Result<()> {
    use std::collections::{HashMap as StdHashMap, HashSet};

    // Exercises all primitive fast paths:
    // - `DirectIntDistinctLocal` (Int8, Int16, UInt16, Int32, Int64, UInt64)
    // - `GroupCountState` Phase 1 (both frozen and unfrozen)
    // - `FastPrimitiveLookup` (DenseLut + FlatHash64 + FlatHash128 across Int8,
    //   Int16, UInt16, Int32, UInt64, Date32, Timestamp, Decimal128)
    // - `try_update_indexed` for `COUNT(*)`, `SUM(Int16 -> Int64)`, `SUM(Float64)`
    let (schema, partitions) = rich_batches(false)?;
    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);
    let cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(64);
    let stock = SessionContext::new_with_config(cfg.clone());
    let native = morsel_context_with_config(4, cfg);
    native
        .sql("SET datafusion.execution.morsel_mode = 'required'")
        .await?;
    for ctx in [&stock, &native] {
        ctx.register_table("t", mem.clone())?;
    }

    let build_oracle = |batches: &[RecordBatch],
                        key_cols: usize|
     -> Result<StdHashMap<OwnedRow, OwnedRow>> {
        let mut map = StdHashMap::new();
        let Some(first) = batches.first() else {
            return Ok(map);
        };
        let all_fields: Vec<SortField> = first
            .schema()
            .fields()
            .iter()
            .map(|f| SortField::new(f.data_type().clone()))
            .collect();
        let key_conv = RowConverter::new(all_fields[..key_cols].to_vec())?;
        let full_conv = RowConverter::new(all_fields)?;
        for b in batches {
            if b.num_rows() == 0 {
                continue;
            }
            let kr = key_conv.convert_columns(&b.columns()[..key_cols])?;
            let fr = full_conv.convert_columns(b.columns())?;
            for (k, f) in kr.iter().zip(fr.iter()) {
                map.insert(k.owned(), f.owned());
            }
        }
        Ok(map)
    };

    // Single-column COUNT(*) (frozen & unfrozen), COUNT(*)+SUM(Int16/Int32/Float64),
    // and multi-column keys with Date32/Timestamp/Decimal128/UInt64 leading keys.
    for (base_sql, limit_sql, key_cols, lim) in [
        (
            "SELECT k_i8, COUNT(*) FROM t GROUP BY k_i8",
            "SELECT k_i8, COUNT(*) FROM t GROUP BY k_i8 LIMIT 3",
            1usize,
            3usize,
        ),
        (
            "SELECT k_i16, COUNT(*) FROM t GROUP BY k_i16",
            "SELECT k_i16, COUNT(*) FROM t GROUP BY k_i16 LIMIT 3",
            1,
            3,
        ),
        (
            "SELECT k_i16, COUNT(*) FROM t GROUP BY k_i16",
            "SELECT k_i16, COUNT(*) FROM t GROUP BY k_i16 LIMIT 500",
            1,
            500,
        ),
        (
            "SELECT k_u16, COUNT(*) FROM t GROUP BY k_u16",
            "SELECT k_u16, COUNT(*) FROM t GROUP BY k_u16 LIMIT 4",
            1,
            4,
        ),
        (
            "SELECT k_i32, COUNT(*), SUM(k_i16), SUM(v_f64) FROM t GROUP BY k_i32",
            "SELECT k_i32, COUNT(*), SUM(k_i16), SUM(v_f64) FROM t GROUP BY k_i32 LIMIT 4",
            1,
            4,
        ),
        (
            "SELECT k_u64, COUNT(*), SUM(v_i32) FROM t GROUP BY k_u64",
            "SELECT k_u64, COUNT(*), SUM(v_i32) FROM t GROUP BY k_u64 LIMIT 4",
            1,
            4,
        ),
        (
            "SELECT k_date, COUNT(*), SUM(v_i64) FROM t GROUP BY k_date",
            "SELECT k_date, COUNT(*), SUM(v_i64) FROM t GROUP BY k_date LIMIT 3",
            1,
            3,
        ),
        (
            "SELECT k_ts, COUNT(*), SUM(v_i64) FROM t GROUP BY k_ts",
            "SELECT k_ts, COUNT(*), SUM(v_i64) FROM t GROUP BY k_ts LIMIT 3",
            1,
            3,
        ),
        (
            "SELECT k_dec, COUNT(*), SUM(v_i64) FROM t GROUP BY k_dec",
            "SELECT k_dec, COUNT(*), SUM(v_i64) FROM t GROUP BY k_dec LIMIT 4",
            1,
            4,
        ),
        (
            "SELECT k_dec, k_str, COUNT(*), SUM(v_i32) FROM t GROUP BY k_dec, k_str",
            "SELECT k_dec, k_str, COUNT(*), SUM(v_i32) FROM t GROUP BY k_dec, k_str LIMIT 5",
            2,
            5,
        ),
        (
            "SELECT k_date, k_str, COUNT(*) FROM t GROUP BY k_date, k_str",
            "SELECT k_date, k_str, COUNT(*) FROM t GROUP BY k_date, k_str LIMIT 5",
            2,
            5,
        ),
    ] {
        let oracle =
            build_oracle(&stock.sql(base_sql).await?.collect().await?, key_cols)?;
        let expected_rows = oracle.len().min(lim);
        let plan = physical(&native, limit_sql).await?;
        let display = displayable(plan.as_ref()).indent(false).to_string();
        assert!(
            display.contains("LimitedAggregateSink"),
            "expected LimitedAggregateSink for `{limit_sql}`, got:\n{display}"
        );
        let batches = collect(plan, native.task_ctx()).await?;
        let actual = build_oracle(&batches, key_cols)?;
        assert_eq!(actual.len(), expected_rows, "{limit_sql}");
        for (k, v) in &actual {
            assert_eq!(oracle.get(k), Some(v), "mismatch for `{limit_sql}`");
        }
    }

    // Single-column integer DISTINCT fast paths (both stopping early and unfrozen).
    for col in [
        "k_i8", "k_u8", "k_i16", "k_u16", "k_i32", "k_u32", "k_i64", "k_u64",
    ] {
        let oracle: HashSet<OwnedRow> = collect_owned_rows(
            &stock
                .sql(&format!("SELECT DISTINCT {col} FROM t"))
                .await?
                .collect()
                .await?,
        )?
        .into_iter()
        .collect();
        for lim in [3usize, 1000] {
            let sql = format!("SELECT DISTINCT {col} FROM t LIMIT {lim}");
            let plan = physical(&native, &sql).await?;
            let display = displayable(plan.as_ref()).indent(false).to_string();
            assert!(display.contains("LimitedDistinctSink"), "{display}");
            let rows = collect_owned_rows(&collect(plan, native.task_ctx()).await?)?;
            let expected = oracle.len().min(lim);
            assert_eq!(rows.len(), expected, "{sql}");
            let uniq: HashSet<OwnedRow> = rows.into_iter().collect();
            assert_eq!(uniq.len(), expected, "duplicate in `{sql}`");
            for r in &uniq {
                assert!(oracle.contains(r), "row missing from oracle in `{sql}`");
            }
        }
    }

    // Regression test for `FastPrimTable::lookup_i128` / `DenseLut` truncation:
    // Decimal128(38, 0) keys {1, 2, 3} freeze into DenseLut (min=1, len=3);
    // subsequent rows with `2^64 + 1` (diff = 2^64, which truncates to 0 as
    // `usize` if cast before bounds check!) and `-(2^64) + 1` must NOT alias
    // onto slot 0! Covers both `count_into_slots` and `match_slots`.
    {
        let dec_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Decimal128(38, 0), false),
            Field::new("v", DataType::Int64, false),
        ]));
        let b1 = RecordBatch::try_new(
            Arc::clone(&dec_schema),
            vec![
                Arc::new(
                    Decimal128Array::from(vec![1i128, 2i128, 3i128])
                        .with_precision_and_scale(38, 0)?,
                ),
                Arc::new(Int64Array::from(vec![10i64, 20, 30])),
            ],
        )?;
        let wrap_pos: i128 = (1i128 << 64) + 1;
        let wrap_neg: i128 = -(1i128 << 64) + 1;
        let mut big_ks = vec![wrap_pos; 200];
        big_ks.extend(std::iter::repeat_n(wrap_neg, 50));
        let big_vs = vec![100i64; 250];
        let b2 = RecordBatch::try_new(
            Arc::clone(&dec_schema),
            vec![
                Arc::new(Decimal128Array::from(big_ks).with_precision_and_scale(38, 0)?),
                Arc::new(Int64Array::from(big_vs)),
            ],
        )?;
        let dec_mem = Arc::new(MemTable::try_new(
            Arc::clone(&dec_schema),
            vec![vec![b1, b2]],
        )?);
        let dec_cfg = SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(64);
        let dec_stock = SessionContext::new_with_config(dec_cfg.clone());
        let dec_native = morsel_context_with_config(1, dec_cfg);
        dec_native
            .sql("SET datafusion.execution.morsel_mode = 'required'")
            .await?;
        for ctx in [&dec_stock, &dec_native] {
            ctx.register_table("dec_t", dec_mem.clone())?;
        }
        // Path 1: `count_into_slots`
        let oracle_c = build_oracle(
            &dec_stock
                .sql("SELECT k, COUNT(*) FROM dec_t GROUP BY k")
                .await?
                .collect()
                .await?,
            1,
        )?;
        let actual_c = build_oracle(
            &collect(
                physical(
                    &dec_native,
                    "SELECT k, COUNT(*) FROM dec_t GROUP BY k LIMIT 3",
                )
                .await?,
                dec_native.task_ctx(),
            )
            .await?,
            1,
        )?;
        assert_eq!(actual_c.len(), 3);
        for (k, v) in &actual_c {
            assert_eq!(
                oracle_c.get(k),
                Some(v),
                "Decimal128 count_into_slots mismatch"
            );
        }
        // Path 2: `match_slots`
        let oracle_s = build_oracle(
            &dec_stock
                .sql("SELECT k, COUNT(*), SUM(v) FROM dec_t GROUP BY k")
                .await?
                .collect()
                .await?,
            1,
        )?;
        let actual_s = build_oracle(
            &collect(
                physical(
                    &dec_native,
                    "SELECT k, COUNT(*), SUM(v) FROM dec_t GROUP BY k LIMIT 3",
                )
                .await?,
                dec_native.task_ctx(),
            )
            .await?,
            1,
        )?;
        assert_eq!(actual_s.len(), 3);
        for (k, v) in &actual_s {
            assert_eq!(oracle_s.get(k), Some(v), "Decimal128 match_slots mismatch");
        }
    }

    // FastBytesLookup (Utf8 / LargeUtf8 / Utf8View) and FastTwoPrimLookup
    // (2-col primitive pairs including NULLs) parity checks.
    for (base_sql, limit_sql, key_cols, lim) in [
        (
            "SELECT k_str, COUNT(*) FROM t GROUP BY k_str",
            "SELECT k_str, COUNT(*) FROM t GROUP BY k_str LIMIT 5",
            1usize,
            5usize,
        ),
        (
            "SELECT k_lstr, COUNT(*), SUM(v_i64) FROM t GROUP BY k_lstr",
            "SELECT k_lstr, COUNT(*), SUM(v_i64) FROM t GROUP BY k_lstr LIMIT 5",
            1,
            5,
        ),
        (
            "SELECT k_sview, COUNT(*) FROM t GROUP BY k_sview",
            "SELECT k_sview, COUNT(*) FROM t GROUP BY k_sview LIMIT 5",
            1,
            5,
        ),
        (
            "SELECT k_i16, k_u16, COUNT(*) FROM t GROUP BY k_i16, k_u16",
            "SELECT k_i16, k_u16, COUNT(*) FROM t GROUP BY k_i16, k_u16 LIMIT 6",
            2,
            6,
        ),
        (
            "SELECT k_i16, k_i32, COUNT(*), SUM(v_i64), MIN(k_date) FROM t GROUP BY k_i16, k_i32",
            "SELECT k_i16, k_i32, COUNT(*), SUM(v_i64), MIN(k_date) FROM t GROUP BY k_i16, k_i32 LIMIT 6 OFFSET 2",
            2,
            6,
        ),
    ] {
        let oracle =
            build_oracle(&stock.sql(base_sql).await?.collect().await?, key_cols)?;
        let expected_rows = if limit_sql.contains("OFFSET 2") {
            oracle.len().saturating_sub(2).min(lim)
        } else {
            oracle.len().min(lim)
        };
        let plan = physical(&native, limit_sql).await?;
        let batches = collect(plan, native.task_ctx()).await?;
        let actual = build_oracle(&batches, key_cols)?;
        assert_eq!(actual.len(), expected_rows, "{limit_sql}");
        for (k, v) in &actual {
            assert_eq!(oracle.get(k), Some(v), "mismatch for `{limit_sql}`");
        }
    }

    Ok(())
}

fn assert_float_batch_parity(
    expected: &[RecordBatch],
    actual: &[RecordBatch],
    tol: f64,
    label: &str,
) -> Result<()> {
    let sort_key_rows =
        |batches: &[RecordBatch]| -> Result<Vec<(OwnedRow, Vec<ScalarValue>)>> {
            let Some(first) = batches.first() else {
                return Ok(Vec::new());
            };
            let schema = first.schema();
            let fields: Vec<SortField> = schema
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
                let converted = converter.convert_columns(batch.columns())?;
                for r in 0..batch.num_rows() {
                    let mut vals = Vec::with_capacity(batch.num_columns());
                    for c in 0..batch.num_columns() {
                        vals.push(ScalarValue::try_from_array(
                            batch.column(c).as_ref(),
                            r,
                        )?);
                    }
                    out.push((converted.row(r).owned(), vals));
                }
            }
            out.sort_by(|a, b| a.0.cmp(&b.0));
            Ok(out)
        };

    let exp = sort_key_rows(expected)?;
    let act = sort_key_rows(actual)?;
    assert_eq!(exp.len(), act.len(), "{label}: row count mismatch");
    for (row_idx, ((_, erow), (_, arow))) in exp.iter().zip(act.iter()).enumerate() {
        assert_eq!(erow.len(), arow.len(), "{label}: col count mismatch");
        for (col_idx, (ev, av)) in erow.iter().zip(arow.iter()).enumerate() {
            match (ev, av) {
                (ScalarValue::Float64(Some(e)), ScalarValue::Float64(Some(a))) => {
                    let scale = e.abs().max(a.abs()).max(1.0);
                    assert!(
                        (e - a).abs() <= tol * scale,
                        "{label}: row {row_idx} col {col_idx} float mismatch: expected={e:?}, actual={a:?}"
                    );
                }
                _ => {
                    assert_eq!(
                        ev, av,
                        "{label}: row {row_idx} col {col_idx} value mismatch"
                    );
                }
            }
        }
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stddev_and_variance_ungrouped_and_grouped_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("g", DataType::Int32, true),
        Field::new("g2", DataType::Utf8, true),
        Field::new("v_f64", DataType::Float64, true),
        Field::new("v_i32", DataType::Int32, true),
        Field::new("v_dec", DataType::Decimal128(10, 2), true),
    ]));

    // Empty table (0 rows)
    let empty_table = Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![]])?);

    // 1-row table
    let one_row_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1)])),
            Arc::new(StringArray::from(vec![Some("a")])),
            Arc::new(Float64Array::from(vec![Some(42.5)])),
            Arc::new(Int32Array::from(vec![Some(7)])),
            Arc::new(
                Decimal128Array::from(vec![Some(1234)])
                    .with_precision_and_scale(10, 2)?,
            ),
        ],
    )?;
    let one_table = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![one_row_batch]],
    )?);

    // 2-row table
    let two_row_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(1)])),
            Arc::new(StringArray::from(vec![Some("a"), Some("a")])),
            Arc::new(Float64Array::from(vec![Some(10.0), Some(20.0)])),
            Arc::new(Int32Array::from(vec![Some(10), Some(20)])),
            Arc::new(
                Decimal128Array::from(vec![Some(1000), Some(2000)])
                    .with_precision_and_scale(10, 2)?,
            ),
        ],
    )?;
    let two_table = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![two_row_batch]],
    )?);

    // All-NULL value table
    let all_null_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(1), None])),
            Arc::new(StringArray::from(vec![Some("a"), Some("a"), None])),
            Arc::new(Float64Array::from(vec![None, None, None])),
            Arc::new(Int32Array::from(vec![None, None, None])),
            Arc::new(
                Decimal128Array::from(vec![None, None, None])
                    .with_precision_and_scale(10, 2)?,
            ),
        ],
    )?;
    let all_null_table = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![all_null_batch]],
    )?);

    // Rich multi-partition table covering:
    // - group 0: 1 non-null row + NULLs -> sample NULL, pop 0.0
    // - group 1: all NULL values -> NULL for all
    // - group 2: constant values -> 0.0 for all
    // - group 3: 2 non-null rows
    // - group 4: many rows with negative + large shifted floats
    // - group NULL: multiple rows with mixed NULLs
    let mut parts = Vec::new();
    for p in 0..4usize {
        let mut gs = Vec::new();
        let mut g2s = Vec::new();
        let mut vf = Vec::new();
        let mut vi = Vec::new();
        let mut vd = Vec::new();
        if p == 0 {
            gs.push(Some(0));
            g2s.push(Some("single"));
            vf.push(Some(99.25));
            vi.push(Some(99));
            vd.push(Some(9925));
        }
        // NULL values for group 0 across other partitions
        gs.push(Some(0));
        g2s.push(Some("single"));
        vf.push(None);
        vi.push(None);
        vd.push(None);

        // Group 1: all NULL values
        gs.push(Some(1));
        g2s.push(Some("all_null"));
        vf.push(None);
        vi.push(None);
        vd.push(None);

        // Group 2: constant values
        for _ in 0..5 {
            gs.push(Some(2));
            g2s.push(Some("const"));
            vf.push(Some(7.5));
            vi.push(Some(7));
            vd.push(Some(750));
        }

        // Group 3: exactly 2 non-null rows across partitions 1 and 3
        if p == 1 || p == 3 {
            gs.push(Some(3));
            g2s.push(Some("pair"));
            let x = if p == 1 { -12.5 } else { 37.5 };
            vf.push(Some(x));
            vi.push(Some(x as i32));
            vd.push(Some((x * 100.0) as i128));
        }

        // Group 4: many rows with negative and large shifted values
        for i in 0..30i32 {
            let idx = (p as i32) * 30 + i;
            gs.push(Some(4));
            g2s.push(Some("many"));
            if idx % 7 == 0 {
                vf.push(None);
                vi.push(None);
                vd.push(None);
            } else {
                let x = 1_000_000.0 + ((idx % 19) - 9) as f64 * 1.375;
                vf.push(Some(x));
                vi.push(Some((idx % 19) - 9));
                vd.push(Some(((idx % 19) - 9) as i128 * 137));
            }
        }

        // NULL group key
        for i in 0..4i32 {
            gs.push(None);
            g2s.push(None);
            let x = ((p as i32) * 4 + i) as f64 * 3.25 - 10.0;
            vf.push(Some(x));
            vi.push(Some(i * 3 - 5));
            vd.push(Some((i as i128) * 325));
        }

        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(gs)),
                Arc::new(StringArray::from(g2s)),
                Arc::new(Float64Array::from(vf)),
                Arc::new(Int32Array::from(vi)),
                Arc::new(Decimal128Array::from(vd).with_precision_and_scale(10, 2)?),
            ],
        )?;
        parts.push(vec![batch]);
    }
    let rich_table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let stock_cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(16);
    let stock = SessionContext::new_with_config(stock_cfg);

    let mut native_cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(16);
    native_cfg.options_mut().execution.morsel_mode =
        datafusion::config::MorselMode::Required;
    let native = morsel_context_with_config(4, native_cfg);

    for ctx in [&stock, &native] {
        ctx.register_table("t_empty", Arc::clone(&empty_table) as _)?;
        ctx.register_table("t_one", Arc::clone(&one_table) as _)?;
        ctx.register_table("t_two", Arc::clone(&two_table) as _)?;
        ctx.register_table("t_null", Arc::clone(&all_null_table) as _)?;
        ctx.register_table("t", Arc::clone(&rich_table) as _)?;
    }

    let queries = [
        // Ungrouped: 0, 1, 2, all-null, and rich rows across all aliases
        "SELECT STDDEV(v_f64), STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_f64), VAR_POP(v_f64) FROM t_empty",
        "SELECT STDDEV(v_f64), STDDEV_SAMP(v_i32), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_dec), VAR_POP(v_i32) FROM t_one",
        "SELECT STDDEV(v_f64), STDDEV_SAMP(v_i32), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_dec), VAR_POP(v_i32) FROM t_two",
        "SELECT STDDEV(v_f64), STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_f64), VAR_POP(v_f64) FROM t_null",
        "SELECT STDDEV(v_f64), STDDEV_SAMP(v_i32), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_dec), VAR_POP(v_i32) FROM t",
        // Grouped: 0/1/2/const/many/all-null/NULL-group + TPC-DS q17/q39 cov pattern
        "SELECT g, COUNT(v_i32), AVG(v_i32), STDDEV(v_f64), STDDEV_SAMP(v_i32), STDDEV_POP(v_f64), VAR(v_f64), VAR_SAMP(v_dec), VAR_POP(v_i32), CASE WHEN AVG(v_i32) = 0 THEN NULL ELSE STDDEV_SAMP(v_i32) / AVG(v_i32) END AS cov FROM t GROUP BY g",
        "SELECT g, g2, STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR_SAMP(v_f64), VAR_POP(v_f64), SUM(v_i32), MIN(v_i32), MAX(v_i32) FROM t GROUP BY g, g2",
        "SELECT g, STDDEV(v_f64), VAR_POP(v_f64) FROM t_empty GROUP BY g",
        "SELECT g, STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR_SAMP(v_f64), VAR_POP(v_f64) FROM t_null GROUP BY g",
    ];

    for sql in queries {
        let stock_plan = physical(&stock, sql).await?;
        let expected = collect(stock_plan, stock.task_ctx()).await?;

        let native_plan = physical(&native, sql).await?;
        assert_eq!(
            native_plan.name(),
            "MorselExec",
            "expected MorselExec for `{sql}`, got:\n{}",
            displayable(native_plan.as_ref()).indent(true)
        );
        let actual = collect(native_plan, native.task_ctx()).await?;
        assert_float_batch_parity(&expected, &actual, 1e-10, sql)?;
    }

    // Also verify `GROUP BY ... LIMIT ...` (`LimitedAggregate` frozen-group path)
    let limit_sql = "SELECT g, STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR_POP(v_i32) FROM t GROUP BY g LIMIT 3";
    let full_oracle = stock
        .sql("SELECT g, STDDEV_SAMP(v_f64), STDDEV_POP(v_f64), VAR_POP(v_i32) FROM t GROUP BY g")
        .await?
        .collect()
        .await?;
    let limited_plan = physical(&native, limit_sql).await?;
    assert_eq!(limited_plan.name(), "MorselExec");
    let limited_batches = collect(limited_plan, native.task_ctx()).await?;
    let limited_rows: usize = limited_batches.iter().map(RecordBatch::num_rows).sum();
    assert_eq!(limited_rows, 3);
    // Verify each returned group matches the exact full oracle row.
    let mut oracle_by_g: HashMap<Option<i32>, Vec<ScalarValue>> = HashMap::new();
    for b in &full_oracle {
        let g_arr = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        for r in 0..b.num_rows() {
            let key = (!g_arr.is_null(r)).then(|| g_arr.value(r));
            let vals = (1..b.num_columns())
                .map(|c| ScalarValue::try_from_array(b.column(c).as_ref(), r))
                .collect::<Result<Vec<_>>>()?;
            oracle_by_g.insert(key, vals);
        }
    }
    for b in &limited_batches {
        let g_arr = b.column(0).as_any().downcast_ref::<Int32Array>().unwrap();
        for r in 0..b.num_rows() {
            let key = (!g_arr.is_null(r)).then(|| g_arr.value(r));
            let expected_vals = oracle_by_g
                .get(&key)
                .expect("limited group must exist in oracle");
            for (i, exp_v) in expected_vals.iter().enumerate() {
                let act_v = ScalarValue::try_from_array(b.column(i + 1).as_ref(), r)?;
                match (exp_v, &act_v) {
                    (ScalarValue::Float64(Some(e)), ScalarValue::Float64(Some(a))) => {
                        let scale = e.abs().max(a.abs()).max(1.0);
                        assert!((e - a).abs() <= 1e-12 * scale);
                    }
                    _ => assert_eq!(exp_v, &act_v),
                }
            }
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn stddev_and_variance_radix_spill_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("v", DataType::Float64, true),
    ]));

    // 40_000 distinct groups (> RADIX_TRANSITION_GROUPS) across 4 partitions,
    // with 1-row groups, 2-row groups, multi-row groups, and NULL values.
    let mut partitions = Vec::new();
    let total_rows = 100_000usize;
    let num_parts = 4usize;
    let rows_per_part = total_rows / num_parts;
    for p in 0..num_parts {
        let mut ks = Vec::with_capacity(rows_per_part);
        let mut vs = Vec::with_capacity(rows_per_part);
        for i in 0..rows_per_part {
            let global = p * rows_per_part + i;
            let k = (global % 40_000) as i64;
            ks.push(k);
            if global.is_multiple_of(11) {
                vs.push(None);
            } else {
                vs.push(Some(((global % 97) as f64) * 1.25 - 20.0));
            }
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int64Array::from(ks)),
                Arc::new(Float64Array::from(vs)),
            ],
        )?;
        partitions.push(vec![batch]);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);

    let stock = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(4096),
    );
    stock.register_table("t", Arc::clone(&table) as _)?;

    let sql = "SELECT k, COUNT(v), AVG(v), STDDEV_SAMP(v), STDDEV_POP(v), VAR_SAMP(v), VAR_POP(v) FROM t GROUP BY k";
    let expected = stock.sql(sql).await?.collect().await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
    let spill_dir = TempDir::new()?;
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .with_temp_file_path(spill_dir.path())
        .build_arc()?;
    let mut cfg = SessionConfig::new()
        .with_target_partitions(4)
        .with_batch_size(4096);
    cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Required;
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(cfg)
        .with_runtime_env(runtime)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(4).unwrap(),
        )))
        .build();
    let native = SessionContext::new_with_state(state);
    native.register_table("t", Arc::clone(&table) as _)?;

    let plan = physical(&native, sql).await?;
    assert_eq!(plan.name(), "MorselExec");
    let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
    let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
    assert!(
        spills > 0,
        "expected spill_count > 0 for stddev/variance spill"
    );
    assert_eq!(
        pool.reserved(),
        0,
        "memory leak after stddev/variance spill"
    );
    assert_float_batch_parity(&expected, &actual, 1e-11, "stddev_variance_spill")?;
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn grouping_sets_rollup_cube_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Utf8, true),
        Field::new("b", DataType::Int32, true),
        Field::new("c", DataType::Utf8, true),
        Field::new("v", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
    ]));
    let batch1 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("x"),
                Some("y"),
                None,
                Some("x"),
                None,
            ])),
            Arc::new(Int32Array::from(vec![
                Some(1),
                Some(2),
                Some(1),
                Some(1),
                None,
                None,
            ])),
            Arc::new(StringArray::from(vec![
                Some("p"),
                Some("q"),
                Some("p"),
                Some("q"),
                Some("p"),
                None,
            ])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(30),
                Some(40),
                None,
                Some(50),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.5),
                Some(2.5),
                Some(3.5),
                None,
                Some(5.5),
                Some(6.5),
            ])),
        ],
    )?;
    let batch2 = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("y"),
                None,
                Some("z"),
            ])),
            Arc::new(Int32Array::from(vec![Some(1), None, Some(2), Some(3)])),
            Arc::new(StringArray::from(vec![
                Some("q"),
                Some("p"),
                None,
                Some("r"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(15),
                Some(25),
                Some(35),
                Some(45),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
            ])),
        ],
    )?;
    let table = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![batch1], vec![batch2]],
    )?);

    let stock =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
    stock.register_table("t", Arc::clone(&table) as _)?;

    let mut cfg = SessionConfig::new().with_target_partitions(2);
    cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Required;
    let native = morsel_context_with_config(4, cfg);
    native.register_table("t", Arc::clone(&table) as _)?;

    for sql in [
        "SELECT a, b, COUNT(*), SUM(v), AVG(f) FROM t GROUP BY ROLLUP(a, b)",
        "SELECT a, b, GROUPING(a) AS ga, GROUPING(b) AS gb, GROUPING(a, b) AS gab, GROUPING(b, a) AS gba, COUNT(*), SUM(v) FROM t GROUP BY ROLLUP(a, b) ORDER BY gab, a, b",
        "SELECT a, b, c, GROUPING(a, b, c) AS gid, COUNT(*), COUNT(v), SUM(v), MIN(v), MAX(v) FROM t GROUP BY CUBE(a, b, c)",
        "SELECT a, b, GROUPING(a), GROUPING(b), SUM(v), COUNT(*) FROM t GROUP BY GROUPING SETS ((a, b), (a), (b), ())",
        "SELECT a, b, GROUPING(a, b), COUNT(*), SUM(v) FROM t GROUP BY GROUPING SETS ((a, b), (a), (a), (), ())",
        "SELECT a, b, COUNT(DISTINCT c), SUM(v) FROM t GROUP BY ROLLUP(a, b) HAVING COUNT(*) >= 1 ORDER BY a, b",
        "SELECT a, b, GROUPING(a) AS ga, SUM(v) FROM t GROUP BY CUBE(a, b) HAVING GROUPING(a) = 1 OR SUM(v) > 20",
        "SELECT a, b, c, SUM(v) FROM t GROUP BY a, ROLLUP(b, c)",
        "SELECT a, b, SUM(v) FROM t GROUP BY ROLLUP(a), ROLLUP(b)",
        "SELECT COUNT(*), SUM(v), AVG(f) FROM t GROUP BY GROUPING SETS (())",
        "SELECT COUNT(*), SUM(v) FROM t GROUP BY GROUPING SETS ((), ())",
        "SELECT a, b, GROUPING(a, b) FROM t GROUP BY ROLLUP(a, b)",
        "SELECT a || '_s' AS a2, b + 1 AS b2, GROUPING(a || '_s', b + 1), COUNT(*), SUM(v) FROM t GROUP BY ROLLUP(a || '_s', b + 1)",
        "SELECT a, b, COUNT(*), COUNT(v), SUM(v), AVG(f), SUM(f), STDDEV_SAMP(f), VAR_POP(f) FROM t GROUP BY ROLLUP(a, b) ORDER BY a, b LIMIT 5",
        "SELECT a, b, COUNT(*) FROM t GROUP BY GROUPING SETS ((a), (b)) LIMIT 3",
    ] {
        let plan = physical(&native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{sql}");
        let actual = collect(plan, native.task_ctx()).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        if sql.ends_with("LIMIT 3") {
            let actual_rows: usize = actual.iter().map(RecordBatch::num_rows).sum();
            let expected_rows: usize = expected.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(actual_rows, expected_rows, "{sql}");
        } else {
            assert_float_batch_parity(&expected, &actual, 1e-12, sql)?;
        }
    }

    // Decimal128 + shared SUM/AVG CSE (#208) + >8 grouping columns (UInt16 __grouping_id)
    // + 8 columns with duplicate (8 + 1 ordinal bit = 9 bits -> UInt16).
    let wide_schema = Arc::new(Schema::new(vec![
        Field::new("c1", DataType::Int32, true),
        Field::new("c2", DataType::Int32, true),
        Field::new("c3", DataType::Int32, true),
        Field::new("c4", DataType::Int32, true),
        Field::new("c5", DataType::Int32, true),
        Field::new("c6", DataType::Int32, true),
        Field::new("c7", DataType::Int32, true),
        Field::new("c8", DataType::Int32, true),
        Field::new("c9", DataType::Int32, true),
        Field::new("d", DataType::Decimal128(15, 2), true),
    ]));
    let wide_batch = RecordBatch::try_new(
        Arc::clone(&wide_schema),
        vec![
            Arc::new(Int32Array::from(vec![Some(1), Some(1), None])),
            Arc::new(Int32Array::from(vec![Some(2), Some(3), Some(2)])),
            Arc::new(Int32Array::from(vec![Some(3), Some(3), Some(3)])),
            Arc::new(Int32Array::from(vec![Some(4), None, Some(4)])),
            Arc::new(Int32Array::from(vec![Some(5), Some(5), Some(5)])),
            Arc::new(Int32Array::from(vec![Some(6), Some(6), Some(6)])),
            Arc::new(Int32Array::from(vec![Some(7), Some(7), Some(7)])),
            Arc::new(Int32Array::from(vec![Some(8), Some(8), Some(8)])),
            Arc::new(Int32Array::from(vec![Some(9), Some(9), Some(9)])),
            Arc::new(
                Decimal128Array::from(vec![Some(1050), Some(2075), None])
                    .with_precision_and_scale(15, 2)?,
            ),
        ],
    )?;
    let wide_table = Arc::new(MemTable::try_new(
        Arc::clone(&wide_schema),
        vec![vec![wide_batch]],
    )?);
    stock.register_table("w", Arc::clone(&wide_table) as _)?;
    native.register_table("w", Arc::clone(&wide_table) as _)?;

    for sql in [
        "SELECT c1, c2, c3, c4, c5, c6, c7, c8, c9, GROUPING(c1, c9), SUM(d), AVG(d), COUNT(*), COUNT(d) FROM w GROUP BY ROLLUP(c1, c2, c3, c4, c5, c6, c7, c8, c9)",
        "SELECT c1, c2, c3, c4, c5, c6, c7, c8, GROUPING(c1, c8), SUM(d) FROM w GROUP BY GROUPING SETS ((c1, c2, c3, c4, c5, c6, c7, c8), (c1), (c1), ())",
    ] {
        let plan = physical(&native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{sql}");
        let actual = collect(plan, native.task_ctx()).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");
    }

    // Stage CSE (#228), UNION ALL + ROLLUP (TPC-DS q05/q14/q77/q80 pattern),
    // GROUPING() inside CASE/arithmetic, and LEFT JOIN above ROLLUP.
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("da", DataType::Utf8, true),
        Field::new("tag", DataType::Int32, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(StringArray::from(vec![Some("x")])),
            Arc::new(Int32Array::from(vec![100])),
        ],
    )?;
    let dim_table = Arc::new(MemTable::try_new(
        Arc::clone(&dim_schema),
        vec![vec![dim_batch]],
    )?);
    stock.register_table("dim", Arc::clone(&dim_table) as _)?;
    native.register_table("dim", Arc::clone(&dim_table) as _)?;

    for sql in [
        "WITH r AS (SELECT a, b, GROUPING(a, b) AS g, SUM(v) AS sv FROM t GROUP BY ROLLUP(a, b))
         SELECT r1.a, r1.b, r1.g, r1.sv, r2.sv AS total_sv
         FROM r r1 JOIN r r2 ON r1.g = r2.g AND (r1.a = r2.a OR (r1.a IS NULL AND r2.a IS NULL))
         ORDER BY r1.g, r1.a, r1.b, r2.sv",
        "WITH r AS (SELECT a, b, GROUPING(a) AS ga, SUM(v) AS sv FROM t GROUP BY ROLLUP(a, b))
         SELECT r.a, r.b, r.ga, r.sv, d.tag
         FROM r LEFT JOIN dim d ON r.a = d.da
         ORDER BY r.ga, r.a, r.b",
        "SELECT channel, a, GROUPING(channel) + GROUPING(a) AS hier,
                CASE WHEN GROUPING(a) = 0 THEN channel END AS ch_if_detail,
                SUM(v) AS total_v, COUNT(*) AS cnt
         FROM (
             SELECT 'store' AS channel, a, v FROM t
             UNION ALL
             SELECT 'web' AS channel, a, v * 2 AS v FROM t
         ) u
         GROUP BY ROLLUP(channel, a)
         ORDER BY hier DESC, channel, a",
        "SELECT a, b, GROUPING(a, b), COUNT(*), SUM(v) FROM t WHERE v > 1000000 GROUP BY ROLLUP(a, b)",
    ] {
        let plan = physical(&native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{sql}");
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        let expected = stock.sql(sql).await?.collect().await?;
        assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");
        assert!(
            metric(plan.as_ref(), "aggregate_finalizations") >= 1,
            "expected aggregate_finalizations metric for {sql}"
        );
    }

    // Parquet-backed ROLLUP + selective LEFT JOIN verifies dynamic join filter pushdown
    // does not leak below grouping sets and corrupt subtotal / grand-total rows.
    let dir = TempDir::new()?;
    let fact_path = dir.path().join("fact.parquet");
    let mut writer = ArrowWriter::try_new(
        File::create(&fact_path)?,
        Arc::clone(&schema),
        Some(
            WriterProperties::builder()
                .set_max_row_group_row_count(Some(4))
                .build(),
        ),
    )?;
    let pq_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(StringArray::from(vec![
                Some("x"),
                Some("y"),
                Some("z"),
                None,
            ])),
            Arc::new(Int32Array::from(vec![Some(1), Some(2), Some(3), Some(4)])),
            Arc::new(StringArray::from(vec![
                Some("p"),
                Some("q"),
                Some("r"),
                Some("s"),
            ])),
            Arc::new(Int64Array::from(vec![
                Some(10),
                Some(20),
                Some(30),
                Some(40),
            ])),
            Arc::new(Float64Array::from(vec![
                Some(1.0),
                Some(2.0),
                Some(3.0),
                Some(4.0),
            ])),
        ],
    )?;
    writer.write(&pq_batch)?;
    writer.close()?;
    let fact_str = fact_path.to_str().unwrap();
    stock
        .register_parquet("pq_fact", fact_str, ParquetReadOptions::default())
        .await?;
    native
        .register_parquet("pq_fact", fact_str, ParquetReadOptions::default())
        .await?;

    let pq_sql = "WITH r AS (SELECT a, b, GROUPING(a) AS ga, SUM(v) AS sv FROM pq_fact GROUP BY ROLLUP(a, b))
                  SELECT r.a, r.b, r.ga, r.sv, d.tag
                  FROM r LEFT JOIN dim d ON r.a = d.da
                  ORDER BY r.ga, r.a, r.b";
    let pq_plan = physical(&native, pq_sql).await?;
    assert_eq!(pq_plan.name(), "MorselExec");
    let pq_actual = collect(pq_plan, native.task_ctx()).await?;
    let pq_expected = stock.sql(pq_sql).await?.collect().await?;
    assert_eq!(sorted_rows(&pq_actual)?, sorted_rows(&pq_expected)?);

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn grouping_sets_empty_input_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Utf8, true),
        Field::new("b", DataType::Int32, false),
        Field::new("c", DataType::Utf8, true),
        Field::new("v", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
        Field::new("d", DataType::Decimal128(15, 2), true),
    ]));
    let empty_batch = RecordBatch::new_empty(Arc::clone(&schema));
    let empty_zero_parts =
        Arc::new(MemTable::try_new(Arc::clone(&schema), vec![vec![]])?);
    let empty_two_parts = Arc::new(MemTable::try_new(
        Arc::clone(&schema),
        vec![vec![empty_batch.clone()], vec![empty_batch]],
    )?);

    let stock =
        SessionContext::new_with_config(SessionConfig::new().with_target_partitions(2));
    stock.register_table("t0", Arc::clone(&empty_zero_parts) as _)?;
    stock.register_table("t2", Arc::clone(&empty_two_parts) as _)?;

    let mut cfg = SessionConfig::new().with_target_partitions(2);
    cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Required;
    let native = morsel_context_with_config(4, cfg);
    native.register_table("t0", Arc::clone(&empty_zero_parts) as _)?;
    native.register_table("t2", Arc::clone(&empty_two_parts) as _)?;

    for tbl in ["t0", "t2"] {
        for tmpl in [
            "SELECT a, b, GROUPING(a) AS ga, GROUPING(b) AS gb, GROUPING(a, b) AS gab, COUNT(*), COUNT(v), SUM(v), AVG(f), SUM(f), AVG(d), SUM(d), MIN(v), MAX(v), STDDEV_SAMP(f), COUNT(DISTINCT c) FROM __TBL__ GROUP BY ROLLUP(a, b)",
            "SELECT a, b, GROUPING(a, b), COUNT(*), SUM(v) FROM __TBL__ GROUP BY CUBE(a, b)",
            "SELECT a, GROUPING(a), COUNT(*), SUM(v) FROM __TBL__ GROUP BY GROUPING SETS ((), (a))",
            "SELECT a, GROUPING(a), COUNT(*), SUM(v) FROM __TBL__ GROUP BY GROUPING SETS ((), (), (a))",
            "SELECT COUNT(*), COUNT(v), SUM(v), AVG(f) FROM __TBL__ GROUP BY GROUPING SETS (())",
            "SELECT COUNT(*), SUM(v) FROM __TBL__ GROUP BY GROUPING SETS ((), ())",
            "SELECT a, b, GROUPING(a, b), COUNT(*), SUM(v) FROM __TBL__ GROUP BY GROUPING SETS ((a), (b))",
            "SELECT a, b, COUNT(*), SUM(v) FROM __TBL__ GROUP BY GROUPING SETS ((a, b), (a))",
            "SELECT a, b, COUNT(*), SUM(v) FROM __TBL__ GROUP BY ROLLUP(a, b) ORDER BY a, b LIMIT 10",
            "SELECT a, b, COUNT(*) FROM __TBL__ GROUP BY ROLLUP(a, b) HAVING COUNT(*) = 0",
            "SELECT a, b, COUNT(*) FROM __TBL__ GROUP BY ROLLUP(a, b) HAVING COUNT(*) > 0",
        ] {
            let sql = tmpl.replace("__TBL__", tbl);
            let plan = physical(&native, &sql).await?;
            assert_eq!(plan.name(), "MorselExec", "{sql}");
            let actual = collect(plan, native.task_ctx()).await?;
            let expected = stock.sql(&sql).await?.collect().await?;
            assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn grouping_sets_radix_and_spill_parity() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k1", DataType::Int32, true),
        Field::new("k2", DataType::Utf8, true),
        Field::new("c", DataType::Int32, true),
        Field::new("v", DataType::Int64, true),
        Field::new("f", DataType::Float64, true),
    ]));

    // 10_000 distinct (k1, k2) pairs -> >15_000 groups under ROLLUP/CUBE
    // (exceeds RADIX_TRANSITION_GROUPS), with actual NULLs in both key columns.
    let mut partitions = Vec::new();
    let total_rows = 40_000usize;
    let num_parts = 4usize;
    let rows_per_part = total_rows / num_parts;
    for p in 0..num_parts {
        let mut k1s = Vec::with_capacity(rows_per_part);
        let mut k2s = Vec::with_capacity(rows_per_part);
        let mut cs = Vec::with_capacity(rows_per_part);
        let mut vs = Vec::with_capacity(rows_per_part);
        let mut fs = Vec::with_capacity(rows_per_part);
        for i in 0..rows_per_part {
            let g = p * rows_per_part + i;
            let k1_val = (g % 250) as i32;
            let k2_val = (g / 250) % 40;
            k1s.push((k1_val != 0).then_some(k1_val));
            k2s.push((k2_val != 0).then(|| format!("g_{k2_val:02}")));
            cs.push((!g.is_multiple_of(13)).then_some((g % 7) as i32));
            vs.push((!g.is_multiple_of(9)).then_some((g % 100) as i64 - 30));
            fs.push((!g.is_multiple_of(11)).then_some(((g % 53) as f64) * 0.5));
        }
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int32Array::from(k1s)),
                Arc::new(StringArray::from(k2s)),
                Arc::new(Int32Array::from(cs)),
                Arc::new(Int64Array::from(vs)),
                Arc::new(Float64Array::from(fs)),
            ],
        )?;
        partitions.push(vec![batch]);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);

    let stock = SessionContext::new_with_config(
        SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(4096),
    );
    stock.register_table("t", Arc::clone(&table) as _)?;

    for sql in [
        "SELECT k1, k2, GROUPING(k1) AS g1, GROUPING(k2) AS g2, GROUPING(k1, k2) AS g12, COUNT(*), COUNT(v), SUM(v), AVG(f), STDDEV_SAMP(f) FROM t GROUP BY ROLLUP(k1, k2)",
        "SELECT k1, k2, GROUPING(k1, k2) AS g12, COUNT(*), COUNT(DISTINCT c), SUM(v) FROM t GROUP BY CUBE(k1, k2)",
    ] {
        let expected = stock.sql(sql).await?.collect().await?;

        // 1. In-memory 64-way parallel radix finalization (no spilling).
        let mut mem_cfg = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(4096);
        mem_cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let native_mem = morsel_context_with_config(4, mem_cfg);
        native_mem.register_table("t", Arc::clone(&table) as _)?;
        let mem_plan = physical(&native_mem, sql).await?;
        assert_eq!(mem_plan.name(), "MorselExec", "{sql}");
        let mem_actual = collect(Arc::clone(&mem_plan), native_mem.task_ctx()).await?;
        assert_eq!(
            mem_plan
                .metrics()
                .and_then(|m| m.spill_count())
                .unwrap_or(0),
            0,
            "expected in-memory radix finalize for {sql}"
        );
        assert_float_batch_parity(&expected, &mem_actual, 1e-11, sql)?;

        // 2. Tight-memory out-of-core spilling through SpillManager.
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(512 * 1024));
        let spill_dir = TempDir::new()?;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .with_temp_file_path(spill_dir.path())
            .build_arc()?;
        let mut cfg = SessionConfig::new()
            .with_target_partitions(4)
            .with_batch_size(4096);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(4).unwrap(),
            )))
            .build();
        let native = SessionContext::new_with_state(state);
        native.register_table("t", Arc::clone(&table) as _)?;

        let plan = physical(&native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{sql}");
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        let spills = plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0);
        assert!(spills > 0, "expected spill_count > 0 for {sql}");
        assert_eq!(pool.reserved(), 0, "memory leak after spill for {sql}");
        assert_float_batch_parity(&expected, &actual, 1e-11, sql)?;
    }

    Ok(())
}

/// Wrapper around [`GreedyMemoryPool`] that records peak live reservation so
/// tests can verify deduplicated in-memory bounds as well as zero leaks.
#[derive(Debug)]
struct PeakTrackingGreedyPool {
    inner: GreedyMemoryPool,
    peak: std::sync::atomic::AtomicUsize,
}

impl PeakTrackingGreedyPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: GreedyMemoryPool::new(limit),
            peak: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn peak_reserved(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn record_peak(&self) {
        self.peak
            .fetch_max(self.inner.reserved(), std::sync::atomic::Ordering::Relaxed);
    }
}

impl std::fmt::Display for PeakTrackingGreedyPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PeakTrackingGreedyPool({})", self.inner)
    }
}

impl MemoryPool for PeakTrackingGreedyPool {
    fn name(&self) -> &str {
        "PeakTrackingGreedyPool"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
        self.record_peak();
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.inner.try_grow(reservation, additional)?;
        self.record_peak();
        Ok(())
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        self.inner.memory_limit()
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn high_cardinality_non_spilling_shared_radix_deduplication_and_bounds()
-> Result<()> {
    // 50,000 distinct ~100-byte strings (and 50,000 distinct int64 keys) repeated
    // across 16 full rounds (= 800,000 rows, ~80 MiB raw string payload alone).
    // Because each round spans 50K > PREAGG_FLUSH_GROUPS (16,384) distinct keys,
    // workers flush repeatedly across rounds. Without shared 64-way lock-striped
    // deduplication, un-merged RadixChunks would buffer ~80-100+ MiB and OOM under
    // a 28 MiB non-spilling GreedyMemoryPool; with shared deduplication, peak
    // reservation stays tightly around the ~50K-key deduplicated footprint.
    const DISTINCT_KEYS: usize = 50_000;
    const ROUNDS: usize = 16;
    const WORKERS: usize = 4;
    const BATCH_ROWS: usize = 4_096;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k_int", DataType::Int64, false),
        Field::new("s_utf8", DataType::Utf8, false),
        Field::new("s_view", DataType::Utf8View, false),
        Field::new("v", DataType::Int64, false),
    ]));

    // Build deterministic ~100-byte URL-like strings once and reuse across rounds
    // (with slight skew on the first 20 keys so ORDER BY count DESC LIMIT 10 has
    // a deterministic, unique top-10 ranking).
    let distinct_strings: Vec<String> = (0..DISTINCT_KEYS)
        .map(|k| {
            format!(
                "https://example.clickbench.invalid/category/{:04}/article/{:08}/slug-padding-for-realistic-url-length-abcdef",
                k % 1000,
                k
            )
        })
        .collect();

    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); WORKERS];
    for round in 0..ROUNDS {
        let mut cursor = 0usize;
        while cursor < DISTINCT_KEYS {
            let len = (DISTINCT_KEYS - cursor).min(BATCH_ROWS);
            let mut k_int = Vec::with_capacity(len);
            let mut s_vals = Vec::with_capacity(len);
            let mut v_vals = Vec::with_capacity(len);
            for offset in 0..len {
                let raw_k = cursor + offset;
                // Give keys 0..20 extra frequency so top-10 ordering is unique.
                let k = if raw_k.is_multiple_of(1000) && (raw_k / 1000) < 20 {
                    raw_k / 1000
                } else {
                    raw_k
                };
                k_int.push(k as i64);
                s_vals.push(distinct_strings[k].as_str());
                v_vals.push(((round + k) % 100) as i64);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(k_int)),
                    Arc::new(StringArray::from(s_vals.clone())),
                    Arc::new(StringViewArray::from(s_vals)),
                    Arc::new(Int64Array::from(v_vals)),
                ],
            )?;
            partitions[round % WORKERS].push(batch);
            cursor += len;
        }
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);

    // Reference execution with morsel_mode = 'off'.
    let mut stock_cfg = SessionConfig::new()
        .with_target_partitions(WORKERS)
        .with_batch_size(BATCH_ROWS);
    stock_cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Off;
    let stock_ctx = SessionContext::new_with_config(stock_cfg);
    stock_ctx.register_table("t", Arc::clone(&table) as _)?;

    let make_non_spilling_morsel_ctx =
        |pool: Arc<dyn MemoryPool>| -> Result<SessionContext> {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .with_disk_manager_builder(
                    DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                )
                .build_arc()?;
            let mut cfg = SessionConfig::new()
                .with_target_partitions(WORKERS)
                .with_batch_size(BATCH_ROWS);
            cfg.options_mut().execution.morsel_mode =
                datafusion::config::MorselMode::Required;
            let state = SessionStateBuilder::new_with_default_features()
                .with_config(cfg)
                .with_runtime_env(runtime)
                .with_query_planner(Arc::new(MorselQueryPlanner::new(
                    NonZeroUsize::new(WORKERS).unwrap(),
                )))
                .build();
            let ctx = SessionContext::new_with_state(state);
            ctx.register_table("t", Arc::clone(&table) as _)?;
            Ok(ctx)
        };

    // Tight budgets far smaller than raw un-merged chunk size (~80-100+ MiB for
    // strings, ~18-25+ MiB for int64 keys):
    const STRING_POOL_BUDGET: usize = 28 * 1024 * 1024;
    const INT_POOL_BUDGET: usize = 8 * 1024 * 1024;

    let cases: &[(&str, &str, usize)] = &[
        (
            "q34_utf8_single_key",
            "SELECT s_utf8, COUNT(*) AS c FROM t GROUP BY s_utf8 ORDER BY c DESC, s_utf8 ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "q34_utf8view_single_key",
            "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view ORDER BY c DESC, s_view ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "q35_utf8_multi_key",
            "SELECT 1 AS one, s_utf8, COUNT(*) AS c FROM t GROUP BY 1, s_utf8 ORDER BY c DESC, s_utf8 ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "q35_utf8view_multi_key",
            "SELECT 1 AS one, s_view, COUNT(*) AS c FROM t GROUP BY 1, s_view ORDER BY c DESC, s_view ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "general_utf8_count_sum",
            "SELECT s_utf8, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY s_utf8 ORDER BY c DESC, s_utf8 ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "general_utf8view_count_sum",
            "SELECT s_view, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY s_view ORDER BY c DESC, s_view ASC LIMIT 10",
            STRING_POOL_BUDGET,
        ),
        (
            "full_emit_utf8view_no_limit",
            "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view",
            STRING_POOL_BUDGET,
        ),
        (
            "group_count_int64",
            "SELECT k_int, COUNT(*) AS c FROM t GROUP BY k_int ORDER BY c DESC, k_int ASC LIMIT 10",
            INT_POOL_BUDGET,
        ),
        (
            "direct_grouped_int64_count_sum",
            "SELECT k_int, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY k_int ORDER BY c DESC, k_int ASC LIMIT 10",
            INT_POOL_BUDGET,
        ),
    ];

    for &(label, sql, budget) in cases {
        let expected = stock_ctx.sql(sql).await?.collect().await?;

        let pool = Arc::new(PeakTrackingGreedyPool::new(budget));
        let pool_dyn: Arc<dyn MemoryPool> = Arc::clone(&pool) as _;
        let ctx = make_non_spilling_morsel_ctx(pool_dyn)?;
        let plan = physical(&ctx, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{label}");

        let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        assert_eq!(
            plan.metrics().and_then(|m| m.spill_count()).unwrap_or(0),
            0,
            "{label}: spilling must be disabled"
        );
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            1,
            "{label}: expected lazy SharedRadixAggState activation under tight budget"
        );
        assert!(
            pool.peak_reserved() <= budget,
            "{label}: peak reserved {} exceeded budget {}",
            pool.peak_reserved(),
            budget
        );
        assert_eq!(
            pool.reserved(),
            0,
            "{label}: memory pool leaked {} bytes",
            pool.reserved()
        );
        assert_eq!(
            sorted_rows(&expected)?,
            sorted_rows(&actual)?,
            "{label}: result mismatch vs stock DataFusion"
        );
    }

    // Tiny non-spilling pool where even the deduplicated 50K groups cannot fit:
    // must return clean ResourcesExhausted with zero reservation leaks.
    for &(label, sql) in &[
        (
            "oom_utf8view",
            "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view ORDER BY c DESC LIMIT 10",
        ),
        (
            "oom_group_count",
            "SELECT k_int, COUNT(*) AS c FROM t GROUP BY k_int ORDER BY c DESC LIMIT 10",
        ),
        (
            "oom_direct_grouped",
            "SELECT k_int, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY k_int ORDER BY c DESC LIMIT 10",
        ),
    ] {
        let tiny_pool = Arc::new(PeakTrackingGreedyPool::new(512 * 1024));
        let tiny_dyn: Arc<dyn MemoryPool> = Arc::clone(&tiny_pool) as _;
        let ctx = make_non_spilling_morsel_ctx(tiny_dyn)?;
        let plan = physical(&ctx, sql).await?;
        let err = collect(Arc::clone(&plan), ctx.task_ctx())
            .await
            .expect_err(&format!("{label}: expected ResourcesExhausted"));
        assert!(
            matches!(err, DataFusionError::ResourcesExhausted(_)),
            "{label}: expected ResourcesExhausted, got: {err}"
        );
        assert_eq!(
            tiny_pool.reserved(),
            0,
            "{label}: leaked {} bytes on OOM",
            tiny_pool.reserved()
        );
    }

    // Early cancellation mid-emission on the shared-radix non-spilling path
    // must drop all remaining partition tables and release 100% of memory.
    {
        let cancel_pool = Arc::new(PeakTrackingGreedyPool::new(STRING_POOL_BUDGET));
        let cancel_dyn: Arc<dyn MemoryPool> = Arc::clone(&cancel_pool) as _;
        let ctx = make_non_spilling_morsel_ctx(cancel_dyn)?;
        let plan =
            physical(&ctx, "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view").await?;
        let mut stream = execute_stream(plan, ctx.task_ctx())?;
        let first = stream
            .next()
            .await
            .transpose()?
            .expect("expected at least one batch before cancel");
        assert!(first.num_rows() > 0);
        drop(stream);
        timeout(Duration::from_secs(5), async {
            while cancel_pool.reserved() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("timed out waiting for memory release after early cancel");
        assert_eq!(cancel_pool.reserved(), 0);
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_radix_emit_preserves_reservation_and_compacts_chunks_on_blocked_consumer()
-> Result<()> {
    use datafusion::common::utils::memory::get_record_batch_memory_size;

    const DISTINCT_KEYS: usize = 50_000;
    const ROUNDS: usize = 4;
    const POOL_LIMIT: usize = 32 * 1024 * 1024;

    let schema = Arc::new(Schema::new(vec![
        Field::new("s_utf8", DataType::Utf8, false),
        Field::new("s_view", DataType::Utf8View, false),
    ]));
    let distinct_strings: Vec<String> = (0..DISTINCT_KEYS)
        .map(|k| {
            format!(
                "https://example.clickbench.invalid/blocked-consumer/{:04}/item/{:08}/padding-to-100-bytes-abcdefgh",
                k % 1000,
                k
            )
        })
        .collect();

    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for round in 0..ROUNDS {
        let mut cursor = 0usize;
        while cursor < DISTINCT_KEYS {
            let len = (DISTINCT_KEYS - cursor).min(4_096);
            let s_vals: Vec<&str> = (cursor..cursor + len)
                .map(|k| distinct_strings[k].as_str())
                .collect();
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringArray::from(s_vals.clone())),
                    Arc::new(StringViewArray::from(s_vals)),
                ],
            )?;
            partitions[round % 4].push(batch);
            cursor += len;
        }
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);

    let make_ctx = |workers: usize,
                    batch_size: usize,
                    pool: Arc<dyn MemoryPool>|
     -> Result<SessionContext> {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            )
            .build_arc()?;
        let mut cfg = SessionConfig::new()
            .with_target_partitions(workers)
            .with_batch_size(batch_size);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(workers).unwrap(),
            )))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table("t", Arc::clone(&table) as _)?;
        Ok(ctx)
    };

    for &(label, sql) in &[
        (
            "utf8",
            "SELECT s_utf8, COUNT(*) AS c FROM t GROUP BY s_utf8",
        ),
        (
            "utf8view",
            "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view",
        ),
    ] {
        // 1. Multi-worker blocked after first chunk: pool retains live multi-MB
        //    reservation (rejecting a full 32 MiB competing reservation) and the
        //    emitted 256-row chunk is compact (does not pin a whole partition).
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(POOL_LIMIT));
        let ctx = make_ctx(4, 256, Arc::clone(&pool))?;
        let plan = physical(&ctx, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{label}");
        let mut stream = execute_stream(plan, ctx.task_ctx())?;

        let first = stream
            .next()
            .await
            .transpose()?
            .expect("expected first batch");
        assert!(first.num_rows() > 0 && first.num_rows() <= 256, "{label}");
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert!(
            pool.reserved() >= 4 * 1024 * 1024,
            "{label}: expected >= 4 MiB still reserved while blocked, got {}",
            pool.reserved()
        );
        let probe = MemoryConsumer::new("CompetingConsumer").register(&pool);
        assert!(
            matches!(
                probe.try_grow(POOL_LIMIT),
                Err(DataFusionError::ResourcesExhausted(_))
            ),
            "{label}: competing consumer must not reserve full 32 MiB while stream is blocked"
        );
        drop(probe);

        let first_mem = get_record_batch_memory_size(&first);
        assert!(
            first_mem < 64 * 1024,
            "{label}: 256-row emitted chunk retained {first_mem} bytes (expected compact < 64 KiB)"
        );

        let mut total_rows = first.num_rows();
        drop(first);
        while let Some(batch) = stream.next().await.transpose()? {
            total_rows += batch.num_rows();
        }
        assert_eq!(total_rows, DISTINCT_KEYS, "{label}");
        assert_eq!(pool.reserved(), 0, "{label}: leaked after full drain");

        // 2. Single-worker blocked mid-stream inside the VERY LAST partition
        //    (all 63 earlier partitions already dropped, >= 256 rows remaining
        //    so the final partition is guaranteed blocked in `emit_table`):
        //    `pool.reserved()` MUST still be > 0 (covering the live streaming
        //    partition batch) and the emitted 64-row chunk must be compact.
        let pool_last: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(POOL_LIMIT));
        let ctx_last = make_ctx(1, 64, Arc::clone(&pool_last))?;
        let plan_last = physical(&ctx_last, sql).await?;
        let mut stream_last = execute_stream(plan_last, ctx_last.task_ctx())?;

        let mut emitted = 0usize;
        let mut checked_final_partition = false;
        while let Some(batch) = stream_last.next().await.transpose()? {
            emitted += batch.num_rows();
            let remaining = DISTINCT_KEYS - emitted;
            if !checked_final_partition && (256..=512).contains(&remaining) {
                checked_final_partition = true;
                tokio::time::sleep(Duration::from_millis(50)).await;
                assert!(
                    pool_last.reserved() > 0,
                    "{label}: final partition dropped its reservation while still blocked streaming ({remaining} rows remaining)"
                );
                let probe =
                    MemoryConsumer::new("CompetingFinalPartition").register(&pool_last);
                assert!(
                    matches!(
                        probe.try_grow(POOL_LIMIT),
                        Err(DataFusionError::ResourcesExhausted(_))
                    ),
                    "{label}: competing consumer reserved full 32 MiB while final partition was still streaming"
                );
                drop(probe);
                let chunk_mem = get_record_batch_memory_size(&batch);
                assert!(
                    chunk_mem < 32 * 1024,
                    "{label}: 64-row emitted chunk retained {chunk_mem} bytes (expected compact < 32 KiB)"
                );
            }
        }
        assert!(
            checked_final_partition,
            "{label}: never reached final-partition blocked check"
        );
        assert_eq!(emitted, DISTINCT_KEYS, "{label}");
        assert_eq!(pool_last.reserved(), 0, "{label}: leaked after final drain");
    }

    Ok(())
}

/// Wrapper around [`GreedyMemoryPool`] that reports [`MemoryLimit::Unknown`],
/// forcing purely reactive `ResourcesExhausted` activation (disabling any
/// finite-limit proactive high-water threshold) while still enforcing the exact
/// byte budget.
#[derive(Debug)]
struct UnknownLimitGreedyPool {
    inner: PeakTrackingGreedyPool,
}

impl UnknownLimitGreedyPool {
    fn new(limit: usize) -> Self {
        Self {
            inner: PeakTrackingGreedyPool::new(limit),
        }
    }

    fn peak_reserved(&self) -> usize {
        self.inner.peak_reserved()
    }
}

impl std::fmt::Display for UnknownLimitGreedyPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UnknownLimitGreedyPool({})", self.inner)
    }
}

impl MemoryPool for UnknownLimitGreedyPool {
    fn name(&self) -> &str {
        "UnknownLimitGreedyPool"
    }

    fn grow(&self, reservation: &MemoryReservation, additional: usize) {
        self.inner.grow(reservation, additional);
    }

    fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
        self.inner.shrink(reservation, shrink);
    }

    fn try_grow(&self, reservation: &MemoryReservation, additional: usize) -> Result<()> {
        self.inner.try_grow(reservation, additional)
    }

    fn reserved(&self) -> usize {
        self.inner.reserved()
    }

    fn memory_limit(&self) -> MemoryLimit {
        MemoryLimit::Unknown
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_radix_stays_inactive_when_in_ram_and_activates_lazily_on_pressure()
-> Result<()> {
    // 25,000 distinct ~100-byte strings and int64 keys repeated across 16 rounds
    // (400,000 rows, ~40 MiB raw string payload, > RADIX_TRANSITION_GROUPS so
    // high-cardinality radix partitioning is guaranteed to engage).
    const DISTINCT_KEYS: usize = 25_000;
    const ROUNDS: usize = 16;
    const WORKERS: usize = 4;
    const BATCH_ROWS: usize = 4_096;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k_int", DataType::Int64, false),
        Field::new("s_view", DataType::Utf8View, false),
        Field::new("v", DataType::Int64, false),
    ]));

    let distinct_strings: Vec<String> = (0..DISTINCT_KEYS)
        .map(|k| {
            format!(
                "https://example.clickbench.invalid/lazy/{:04}/item/{:08}/padding-to-100-bytes-abcdefghijklm",
                k % 1000,
                k
            )
        })
        .collect();

    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); WORKERS];
    for round in 0..ROUNDS {
        let mut cursor = 0usize;
        while cursor < DISTINCT_KEYS {
            let len = (DISTINCT_KEYS - cursor).min(BATCH_ROWS);
            let mut k_int = Vec::with_capacity(len);
            let mut s_vals = Vec::with_capacity(len);
            let mut v_vals = Vec::with_capacity(len);
            for offset in 0..len {
                let raw_k = cursor + offset;
                let k = if raw_k.is_multiple_of(1000) && (raw_k / 1000) < 20 {
                    raw_k / 1000
                } else {
                    raw_k
                };
                k_int.push(k as i64);
                s_vals.push(distinct_strings[k].as_str());
                v_vals.push(((round + k) % 100) as i64);
            }
            let batch = RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(k_int)),
                    Arc::new(StringViewArray::from(s_vals)),
                    Arc::new(Int64Array::from(v_vals)),
                ],
            )?;
            partitions[round % WORKERS].push(batch);
            cursor += len;
        }
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);

    // Reference execution with morsel_mode = 'off'.
    let mut stock_cfg = SessionConfig::new()
        .with_target_partitions(WORKERS)
        .with_batch_size(BATCH_ROWS);
    stock_cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Off;
    let stock_ctx = SessionContext::new_with_config(stock_cfg);
    stock_ctx.register_table("t", Arc::clone(&table) as _)?;

    let make_non_spilling_morsel_ctx =
        |pool: Arc<dyn MemoryPool>, tbl: Arc<MemTable>| -> Result<SessionContext> {
            let runtime = RuntimeEnvBuilder::new()
                .with_memory_pool(pool)
                .with_disk_manager_builder(
                    DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                )
                .build_arc()?;
            let mut cfg = SessionConfig::new()
                .with_target_partitions(WORKERS)
                .with_batch_size(BATCH_ROWS);
            cfg.options_mut().execution.morsel_mode =
                datafusion::config::MorselMode::Required;
            let state = SessionStateBuilder::new_with_default_features()
                .with_config(cfg)
                .with_runtime_env(runtime)
                .with_query_planner(Arc::new(MorselQueryPlanner::new(
                    NonZeroUsize::new(WORKERS).unwrap(),
                )))
                .build();
            let ctx = SessionContext::new_with_state(state);
            ctx.register_table("t", tbl)?;
            Ok(ctx)
        };

    let queries: &[(&str, &str, usize)] = &[
        (
            "grouped_utf8view",
            "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view ORDER BY c DESC, s_view ASC LIMIT 10",
            18 * 1024 * 1024,
        ),
        (
            "group_count_int64",
            "SELECT k_int, COUNT(*) AS c FROM t GROUP BY k_int ORDER BY c DESC, k_int ASC LIMIT 10",
            5 * 1024 * 1024,
        ),
        (
            "direct_grouped_int64_sum",
            "SELECT k_int, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY k_int ORDER BY c DESC, k_int ASC LIMIT 10",
            6 * 1024 * 1024,
        ),
    ];

    for &(label, sql, tight_budget) in queries {
        let expected = stock_ctx.sql(sql).await?.collect().await?;

        // 1. UnboundedMemoryPool (spill disabled): MUST stay 100% lock-free
        //    (SharedRadixAggState never activated).
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let ctx =
            make_non_spilling_morsel_ctx(Arc::clone(&unbounded), Arc::clone(&table))?;
        let plan = physical(&ctx, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{label}/unbounded");
        let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            0,
            "{label}/unbounded: SharedRadixAggState must not activate on UnboundedMemoryPool"
        );
        assert_eq!(
            sorted_rows(&expected)?,
            sorted_rows(&actual)?,
            "{label}/unbounded"
        );

        // 2. Generous finite GreedyMemoryPool (256 MiB, spill disabled):
        //    mem_chunks fit comfortably, so SharedRadixAggState MUST stay inactive.
        let generous = Arc::new(PeakTrackingGreedyPool::new(256 * 1024 * 1024));
        let ctx =
            make_non_spilling_morsel_ctx(Arc::clone(&generous) as _, Arc::clone(&table))?;
        let plan = physical(&ctx, sql).await?;
        let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            0,
            "{label}/generous: SharedRadixAggState must not activate when mem_chunks fit comfortably"
        );
        assert_eq!(generous.reserved(), 0, "{label}/generous: leaked memory");
        assert_eq!(
            sorted_rows(&expected)?,
            sorted_rows(&actual)?,
            "{label}/generous"
        );

        // 3. Tight finite GreedyMemoryPool (spill disabled): MUST lazily
        //    activate SharedRadixAggState, drain mem_chunks cleanly, and stay
        //    within budget.
        let tight = Arc::new(PeakTrackingGreedyPool::new(tight_budget));
        let ctx =
            make_non_spilling_morsel_ctx(Arc::clone(&tight) as _, Arc::clone(&table))?;
        let plan = physical(&ctx, sql).await?;
        let actual = collect(Arc::clone(&plan), ctx.task_ctx())
            .await
            .unwrap_or_else(|e| panic!("{label}/tight failed: {e}"));
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            1,
            "{label}/tight: expected lazy SharedRadixAggState activation"
        );
        assert!(
            tight.peak_reserved() <= tight_budget,
            "{label}/tight: peak {} exceeded budget {}",
            tight.peak_reserved(),
            tight_budget
        );
        assert_eq!(tight.reserved(), 0, "{label}/tight: leaked memory");
        assert_eq!(
            sorted_rows(&expected)?,
            sorted_rows(&actual)?,
            "{label}/tight"
        );

        // 4. Unknown-limit bounded pool (MemoryLimit::Unknown, spill disabled):
        //    disables proactive high-water threshold so transition happens ONLY
        //    reactively on ResourcesExhausted when mem_chunks are already populated
        //    up to the ceiling. Must not spuriously OOM during transition!
        let reactive = Arc::new(UnknownLimitGreedyPool::new(tight_budget));
        let ctx =
            make_non_spilling_morsel_ctx(Arc::clone(&reactive) as _, Arc::clone(&table))?;
        let plan = physical(&ctx, sql).await?;
        let actual = collect(Arc::clone(&plan), ctx.task_ctx())
            .await
            .unwrap_or_else(|e| panic!("{label}/reactive failed: {e}"));
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            1,
            "{label}/reactive: expected reactive SharedRadixAggState activation on OOM"
        );
        assert!(
            reactive.peak_reserved() <= tight_budget,
            "{label}/reactive: peak {} exceeded budget {}",
            reactive.peak_reserved(),
            tight_budget
        );
        assert_eq!(reactive.reserved(), 0, "{label}/reactive: leaked memory");
        assert_eq!(
            sorted_rows(&expected)?,
            sorted_rows(&actual)?,
            "{label}/reactive"
        );
    }

    // 5. Skewed partitions: 3 small partitions finish early (populating
    //    `combined.radix` in the coordinator) before partition 0 builds enough
    //    pressure to activate SharedRadixAggState. The coordinator must wake up
    //    and drain `combined.radix` promptly so partition 0 does not OOM.
    {
        let mut skewed_parts: Vec<Vec<RecordBatch>> = vec![Vec::new(); WORKERS];
        for round in 0..ROUNDS {
            let target_part = if round < 3 { round + 1 } else { 0 };
            let mut cursor = 0usize;
            while cursor < DISTINCT_KEYS {
                let len = (DISTINCT_KEYS - cursor).min(BATCH_ROWS);
                let mut k_int = Vec::with_capacity(len);
                let mut s_vals = Vec::with_capacity(len);
                let mut v_vals = Vec::with_capacity(len);
                for offset in 0..len {
                    let k = cursor + offset;
                    k_int.push(k as i64);
                    s_vals.push(distinct_strings[k].as_str());
                    v_vals.push(((round + k) % 100) as i64);
                }
                let batch = RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(k_int)),
                        Arc::new(StringViewArray::from(s_vals)),
                        Arc::new(Int64Array::from(v_vals)),
                    ],
                )?;
                skewed_parts[target_part].push(batch);
                cursor += len;
            }
        }
        let skewed_table =
            Arc::new(MemTable::try_new(Arc::clone(&schema), skewed_parts)?);
        let sql = "SELECT s_view, COUNT(*) AS c FROM t GROUP BY s_view ORDER BY c DESC, s_view ASC LIMIT 10";
        let expected_skew = {
            let mut cfg = SessionConfig::new()
                .with_target_partitions(WORKERS)
                .with_batch_size(BATCH_ROWS);
            cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Off;
            let ctx = SessionContext::new_with_config(cfg);
            ctx.register_table("t", Arc::clone(&skewed_table) as _)?;
            ctx.sql(sql).await?.collect().await?
        };
        const SKEW_BUDGET: usize = 18 * 1024 * 1024;
        let skew_pool = Arc::new(PeakTrackingGreedyPool::new(SKEW_BUDGET));
        let ctx =
            make_non_spilling_morsel_ctx(Arc::clone(&skew_pool) as _, skewed_table)?;
        let plan = physical(&ctx, sql).await?;
        let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            1,
            "skewed: expected lazy SharedRadixAggState activation"
        );
        assert!(skew_pool.peak_reserved() <= SKEW_BUDGET);
        assert_eq!(skew_pool.reserved(), 0, "skewed: leaked memory");
        assert_eq!(
            sorted_rows(&expected_skew)?,
            sorted_rows(&actual)?,
            "skewed"
        );
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn high_cardinality_group_by_reuses_capacity_bypasses_preagg_presizes_phase2_and_packs_multi_int()
-> Result<()> {
    const WORKERS: usize = 2;
    const BATCH_ROWS: usize = 4_096;
    // 10 batches per worker = 40,960 rows per worker:
    // - batch 0..1 crosses RADIX_TRANSITION_GROUPS (4,096)
    // - batch 2..5 crosses PREAGG_FLUSH_GROUPS (16,384) -> triggers adaptive bypass on r >= 0.75
    // - batch 6..9 executes direct radix scatter without touching worker-local hash table!
    const BATCHES_PER_WORKER: usize = 10;

    let make_unique_table =
        |nullable: bool, inject_nulls: bool, rounds: usize| -> Result<Arc<MemTable>> {
            let schema = Arc::new(Schema::new(vec![
                Field::new("watch_id", DataType::Int64, nullable),
                Field::new("client_ip", DataType::Int32, nullable),
                Field::new("is_refresh", DataType::Int32, false),
                Field::new("res_width", DataType::Int64, false),
                Field::new("tag", DataType::Utf8, false),
            ]));
            let mut parts: Vec<Vec<RecordBatch>> = Vec::with_capacity(WORKERS);
            for w in 0..WORKERS {
                let mut batches = Vec::with_capacity(BATCHES_PER_WORKER * rounds);
                for _ in 0..rounds {
                    for b in 0..BATCHES_PER_WORKER {
                        let base = (w * BATCHES_PER_WORKER + b) * BATCH_ROWS;
                        let watch_ids: ArrayRef = if inject_nulls {
                            Arc::new(Int64Array::from_iter((0..BATCH_ROWS).map(|i| {
                                let id = (base + i) as i64;
                                if id % 1009 == 0 {
                                    None
                                } else {
                                    Some(id * 3 - 500_000)
                                }
                            })))
                        } else {
                            Arc::new(Int64Array::from_iter_values(
                                (0..BATCH_ROWS)
                                    .map(|i| ((base + i) as i64) * 3 - 500_000),
                            ))
                        };
                        let client_ips: ArrayRef = if inject_nulls {
                            Arc::new(Int32Array::from_iter((0..BATCH_ROWS).map(|i| {
                                let id = base + i;
                                if id.is_multiple_of(1511) {
                                    None
                                } else {
                                    Some(((id * 7) as i32).wrapping_sub(100_000))
                                }
                            })))
                        } else {
                            Arc::new(Int32Array::from_iter_values((0..BATCH_ROWS).map(
                                |i| (((base + i) * 7) as i32).wrapping_sub(100_000),
                            )))
                        };
                        let is_refresh: ArrayRef =
                            Arc::new(Int32Array::from_iter_values(
                                (0..BATCH_ROWS).map(|i| ((base + i) % 5) as i32),
                            ));
                        let res_width: ArrayRef = Arc::new(Int64Array::from_iter_values(
                            (0..BATCH_ROWS).map(|i| (1000 + (base + i) % 920) as i64),
                        ));
                        let tag: ArrayRef = Arc::new(StringArray::from_iter_values(
                            (0..BATCH_ROWS).map(|i| format!("t{}", (base + i) % 13)),
                        ));
                        batches.push(RecordBatch::try_new(
                            Arc::clone(&schema),
                            vec![watch_ids, client_ips, is_refresh, res_width, tag],
                        )?);
                    }
                }
                parts.push(batches);
            }
            Ok(Arc::new(MemTable::try_new(schema, parts)?))
        };

    let make_ctx = |pool: Arc<dyn MemoryPool>,
                    enable_spill: bool,
                    table: Arc<MemTable>|
     -> Result<SessionContext> {
        let mut rt_builder = RuntimeEnvBuilder::new().with_memory_pool(pool);
        if !enable_spill {
            rt_builder = rt_builder.with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            );
        }
        let runtime = rt_builder.build_arc()?;
        let mut cfg = SessionConfig::new()
            .with_target_partitions(WORKERS)
            .with_batch_size(BATCH_ROWS);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(WORKERS).unwrap(),
            )))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table("t", table)?;
        Ok(ctx)
    };

    let make_stock_ctx = |table: Arc<MemTable>| -> Result<SessionContext> {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(WORKERS)
            .with_batch_size(BATCH_ROWS);
        cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Off;
        let ctx = SessionContext::new_with_config(cfg);
        ctx.register_table("t", table)?;
        Ok(ctx)
    };

    // 1. Q33-style unique (r = 1.0) multi-int GROUP BY on non-null, nullable zero-null,
    //    and nullable with injected NULLs (testing optimistic PackedMultiInt promotion).
    let q33_sql = "SELECT watch_id, client_ip, COUNT(*) AS c, SUM(is_refresh) AS sr, \
                   AVG(res_width) AS ar, MIN(res_width) AS mn, MAX(res_width) AS mx \
                   FROM t GROUP BY watch_id, client_ip \
                   ORDER BY watch_id, client_ip LIMIT 50";
    let group_count_sql = "SELECT watch_id, COUNT(*) AS c FROM t GROUP BY watch_id ORDER BY watch_id LIMIT 50";
    let direct_grouped_sql = "SELECT watch_id, COUNT(*) AS c, SUM(res_width) AS sw FROM t \
         GROUP BY watch_id ORDER BY watch_id LIMIT 50";
    let non_bypass_sql = "SELECT watch_id, client_ip, STDDEV_SAMP(res_width) AS sd FROM t \
         GROUP BY watch_id, client_ip ORDER BY watch_id, client_ip LIMIT 50";

    for (label, nullable, inject_nulls) in [
        ("non_nullable", false, false),
        ("nullable_no_nulls", true, false),
        ("nullable_with_nulls", true, true),
    ] {
        let table = make_unique_table(nullable, inject_nulls, 1)?;
        let stock = make_stock_ctx(Arc::clone(&table))?;
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let ctx = make_ctx(Arc::clone(&unbounded), false, Arc::clone(&table))?;

        // Q33-style multi-column GROUP BY: capacity reuse + direct scatter + Phase-2 pre-sizing.
        let plan = physical(&ctx, q33_sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{label}/q33");
        let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
        let expected = stock.sql(q33_sql).await?.collect().await?;
        assert_eq!(
            sorted_rows(&actual)?,
            sorted_rows(&expected)?,
            "{label}/q33"
        );
        assert!(
            metric(plan.as_ref(), "preagg_reused_flushes") >= 1,
            "{label}/q33: expected worker-local preagg capacity reuse"
        );
        assert!(
            metric(plan.as_ref(), "direct_scatter_rows") > 0,
            "{label}/q33: expected adaptive low-dedup bypass to engage on r = 1.0"
        );
        assert!(
            metric(plan.as_ref(), "phase2_presized_partitions") > 0,
            "{label}/q33: expected Phase-2 partition pre-sizing"
        );

        // GroupCountSink on unique int64 keys: capacity reuse + direct scatter + Phase-2 pre-sizing.
        let gc_plan = physical(&ctx, group_count_sql).await?;
        assert_eq!(gc_plan.name(), "MorselExec", "{label}/gc");
        let gc_actual = collect(Arc::clone(&gc_plan), ctx.task_ctx()).await?;
        let gc_expected = stock.sql(group_count_sql).await?.collect().await?;
        assert_eq!(
            sorted_rows(&gc_actual)?,
            sorted_rows(&gc_expected)?,
            "{label}/gc"
        );
        assert!(
            metric(gc_plan.as_ref(), "preagg_reused_flushes") >= 1,
            "{label}/gc: expected capacity reuse"
        );
        assert!(
            metric(gc_plan.as_ref(), "direct_scatter_rows") > 0,
            "{label}/gc: expected adaptive bypass on r = 1.0"
        );
        assert!(
            metric(gc_plan.as_ref(), "phase2_presized_partitions") > 0,
            "{label}/gc: expected Phase-2 pre-sizing"
        );

        // DirectGroupedState on unique int64 keys with COUNT(*)/SUM: bypasses on unbounded pool.
        let dg_plan = physical(&ctx, direct_grouped_sql).await?;
        assert_eq!(dg_plan.name(), "MorselExec", "{label}/direct_grouped");
        let dg_actual = collect(Arc::clone(&dg_plan), ctx.task_ctx()).await?;
        let dg_expected = stock.sql(direct_grouped_sql).await?.collect().await?;
        assert_eq!(
            sorted_rows(&dg_actual)?,
            sorted_rows(&dg_expected)?,
            "{label}/direct_grouped"
        );
        assert!(
            metric(dg_plan.as_ref(), "preagg_reused_flushes") >= 1,
            "{label}/direct_grouped: expected capacity reuse"
        );
        assert!(
            metric(dg_plan.as_ref(), "direct_scatter_rows") > 0,
            "{label}/direct_grouped: expected adaptive bypass on r = 1.0"
        );
        assert!(
            metric(dg_plan.as_ref(), "phase2_presized_partitions") > 0,
            "{label}/direct_grouped: expected Phase-2 pre-sizing"
        );

        // Non-bypassable accumulator (STDDEV_SAMP): bypass MUST stay off, capacity still reused.
        let nb_plan = physical(&ctx, non_bypass_sql).await?;
        assert_eq!(nb_plan.name(), "MorselExec", "{label}/stddev");
        let nb_actual = collect(Arc::clone(&nb_plan), ctx.task_ctx()).await?;
        let nb_expected = stock.sql(non_bypass_sql).await?.collect().await?;
        assert_eq!(
            sorted_rows(&nb_actual)?,
            sorted_rows(&nb_expected)?,
            "{label}/stddev"
        );
        assert_eq!(
            metric(nb_plan.as_ref(), "direct_scatter_rows"),
            0,
            "{label}/stddev: STDDEV_SAMP must not raw-bypass"
        );
        assert!(
            metric(nb_plan.as_ref(), "preagg_reused_flushes") >= 1,
            "{label}/stddev: expected preagg capacity reuse"
        );
    }

    // 2. Skewed workload (r < 0.75): pre-aggregation MUST remain active (direct_scatter_rows == 0)
    //    while reusing capacity across flushes and pre-sizing Phase 2.
    {
        let schema = Arc::new(Schema::new(vec![
            Field::new("watch_id", DataType::Int64, false),
            Field::new("client_ip", DataType::Int32, false),
            Field::new("is_refresh", DataType::Int32, false),
            Field::new("res_width", DataType::Int64, false),
        ]));
        // 17,000 distinct keys repeated 4 times across each worker -> r ≈ 0.25 (< 0.75)
        // after RADIX_TRANSITION_GROUPS (4,096) and PREAGG_FLUSH_GROUPS (16,384).
        let distinct_per_worker = 17_000usize;
        let total_per_worker = distinct_per_worker * 4;
        let mut parts: Vec<Vec<RecordBatch>> = Vec::with_capacity(WORKERS);
        for w in 0..WORKERS {
            let mut batches = Vec::new();
            let mut cursor = 0usize;
            while cursor < total_per_worker {
                let len = (total_per_worker - cursor).min(BATCH_ROWS);
                let mut wids = Vec::with_capacity(len);
                let mut ips = Vec::with_capacity(len);
                let mut refr = Vec::with_capacity(len);
                let mut resw = Vec::with_capacity(len);
                for off in 0..len {
                    let row = cursor + off;
                    // Repeat each group 4 times within the flush window so r = 0.25.
                    let k = (row / 4) + w * 1_000;
                    wids.push(k as i64);
                    ips.push((k % 10_000) as i32);
                    refr.push((row % 3) as i32);
                    resw.push((800 + row % 400) as i64);
                }
                batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(wids)),
                        Arc::new(Int32Array::from(ips)),
                        Arc::new(Int32Array::from(refr)),
                        Arc::new(Int64Array::from(resw)),
                    ],
                )?);
                cursor += len;
            }
            parts.push(batches);
        }
        let skewed_table = Arc::new(MemTable::try_new(schema, parts)?);
        let stock = make_stock_ctx(Arc::clone(&skewed_table))?;
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let ctx = make_ctx(unbounded, false, Arc::clone(&skewed_table))?;

        for (label, sql) in [("skewed_q33", q33_sql), ("skewed_gc", group_count_sql)] {
            let plan = physical(&ctx, sql).await?;
            let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let expected = stock.sql(sql).await?.collect().await?;
            assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{label}");
            assert_eq!(
                metric(plan.as_ref(), "direct_scatter_rows"),
                0,
                "{label}: skewed r = 0.25 must keep worker-local pre-aggregation active"
            );
            assert!(
                metric(plan.as_ref(), "preagg_reused_flushes") >= 1,
                "{label}: expected capacity reuse across pre-agg flushes"
            );
            assert!(
                metric(plan.as_ref(), "phase2_presized_partitions") > 0,
                "{label}: expected Phase-2 pre-sizing"
            );
        }
    }

    // 3. Bounded-memory spilling + bounded-memory non-spilling SharedRadixAggState
    //    on unique multi-int (i64, i32) keys: exact parity and 0 leaked bytes.
    {
        let table = make_unique_table(false, false, 1)?;
        let stock = make_stock_ctx(Arc::clone(&table))?;
        let expected_q33 = stock.sql(q33_sql).await?.collect().await?;
        let expected_gc = stock.sql(group_count_sql).await?.collect().await?;

        // 3a. Tight GreedyMemoryPool WITH spilling enabled (2 MiB): spills cleanly.
        let spill_pool = Arc::new(PeakTrackingGreedyPool::new(2 * 1024 * 1024));
        let spill_ctx = make_ctx(Arc::clone(&spill_pool) as _, true, Arc::clone(&table))?;
        for (label, sql, expected) in [
            ("spill_q33", q33_sql, &expected_q33),
            ("spill_gc", group_count_sql, &expected_gc),
        ] {
            let plan = physical(&spill_ctx, sql).await?;
            let actual = collect(Arc::clone(&plan), spill_ctx.task_ctx()).await?;
            assert_eq!(sorted_rows(&actual)?, sorted_rows(expected)?, "{label}");
            assert_eq!(spill_pool.reserved(), 0, "{label}: leaked memory");
        }

        // 3b. Tight GreedyMemoryPool WITHOUT spilling (12 MiB) over 4 rounds of keys:
        //     mem_chunks exceed 75% of pool, lazily activating SharedRadixAggState
        //     cleanly with direct_scatter_rows == 0 and 0 leaked bytes.
        let dup_table = make_unique_table(false, false, 4)?;
        let dup_stock = make_stock_ctx(Arc::clone(&dup_table))?;
        let expected_dup_q33 = dup_stock.sql(q33_sql).await?.collect().await?;
        let shared_pool = Arc::new(PeakTrackingGreedyPool::new(12 * 1024 * 1024));
        let shared_ctx =
            make_ctx(Arc::clone(&shared_pool) as _, false, Arc::clone(&dup_table))?;
        let plan = physical(&shared_ctx, q33_sql).await?;
        let actual = collect(Arc::clone(&plan), shared_ctx.task_ctx()).await?;
        assert_eq!(
            sorted_rows(&actual)?,
            sorted_rows(&expected_dup_q33)?,
            "shared_q33"
        );
        assert_eq!(
            metric(plan.as_ref(), "shared_radix_activations"),
            1,
            "shared_q33: expected SharedRadixAggState activation under tight non-spilling pool"
        );
        assert_eq!(
            metric(plan.as_ref(), "direct_scatter_rows"),
            0,
            "shared_q33: direct scatter must stay disabled under SharedRadixAggState"
        );
        assert_eq!(shared_pool.reserved(), 0, "shared_q33: leaked memory");

        // DirectGroupedState (single-int GROUP BY with COUNT(*)/SUM) and GroupCountState
        // on a 12 MiB non-spilling bounded pool (>320K rows): even while SharedRadixAggState
        // stays attached/inactive, direct scatter MUST remain disabled (`direct_scatter_rows == 0`).
        for (label, sql) in [
            ("bounded_direct_grouped", direct_grouped_sql),
            ("bounded_group_count", group_count_sql),
        ] {
            let expected_dup = dup_stock.sql(sql).await?.collect().await?;
            let bounded_pool = Arc::new(PeakTrackingGreedyPool::new(12 * 1024 * 1024));
            let bounded_ctx = make_ctx(
                Arc::clone(&bounded_pool) as _,
                false,
                Arc::clone(&dup_table),
            )?;
            let b_plan = physical(&bounded_ctx, sql).await?;
            let b_actual = collect(Arc::clone(&b_plan), bounded_ctx.task_ctx()).await?;
            assert_eq!(
                sorted_rows(&b_actual)?,
                sorted_rows(&expected_dup)?,
                "{label}"
            );
            assert_eq!(
                metric(b_plan.as_ref(), "direct_scatter_rows"),
                0,
                "{label}: direct scatter must stay disabled under bounded non-spilling pool"
            );
            assert_eq!(bounded_pool.reserved(), 0, "{label}: leaked memory");
        }

        // 3c. Too-small non-spilling pool (1 MiB): returns ResourcesExhausted with 0 leaked bytes.
        let oom_pool = Arc::new(PeakTrackingGreedyPool::new(1024 * 1024));
        let oom_ctx = make_ctx(Arc::clone(&oom_pool) as _, false, Arc::clone(&table))?;
        let oom_plan = physical(&oom_ctx, q33_sql).await?;
        let oom_err = collect(oom_plan, oom_ctx.task_ctx())
            .await
            .expect_err("expected ResourcesExhausted on 1 MiB non-spilling pool");
        assert!(
            matches!(oom_err, DataFusionError::ResourcesExhausted(_)),
            "expected ResourcesExhausted, got {oom_err}"
        );
        assert_eq!(oom_pool.reserved(), 0, "oom_q33: leaked memory");
    }

    // 4. All packed multi-int SQL key type combinations <= 16 bytes (including dates,
    //    timestamps with timezone, signed negative/MIN/MAX values, and 3-column keys).
    {
        let ts_utc = DataType::Timestamp(TimeUnit::Microsecond, Some("UTC".into()));
        let schema = Arc::new(Schema::new(vec![
            Field::new("k_i8", DataType::Int8, false),
            Field::new("k_u16", DataType::UInt16, false),
            Field::new("k_i32", DataType::Int32, false),
            Field::new("k_i64", DataType::Int64, false),
            Field::new("k_u64", DataType::UInt64, false),
            Field::new("k_d32", DataType::Date32, false),
            Field::new("k_ts", ts_utc.clone(), false),
            Field::new("v", DataType::Int64, false),
        ]));
        let n = 6_000usize;
        let batch = RecordBatch::try_new(
            Arc::clone(&schema),
            vec![
                Arc::new(Int8Array::from_iter_values((0..n).map(|i| match i % 5 {
                    0 => i8::MIN,
                    1 => -1,
                    2 => 0,
                    3 => 42,
                    _ => i8::MAX,
                }))),
                Arc::new(UInt16Array::from_iter_values(
                    (0..n).map(|i| (i % 700) as u16),
                )),
                Arc::new(Int32Array::from_iter_values(
                    (0..n).map(|i| (i as i32) - 3_000),
                )),
                Arc::new(Int64Array::from_iter_values(
                    (0..n).map(|i| ((i as i64) - 3_000) * 1_000_000_000),
                )),
                Arc::new(UInt64Array::from_iter_values(
                    (0..n).map(|i| u64::MAX - (i as u64) * 17),
                )),
                Arc::new(Date32Array::from_iter_values(
                    (0..n).map(|i| 19_000 + (i % 365) as i32),
                )),
                Arc::new(
                    TimestampMicrosecondArray::from_iter_values(
                        (0..n).map(|i| 1_700_000_000_000_000i64 + (i % 500) as i64),
                    )
                    .with_data_type(ts_utc),
                ),
                Arc::new(Int64Array::from_iter_values((0..n).map(|i| i as i64))),
            ],
        )?;
        let table = Arc::new(MemTable::try_new(
            Arc::clone(&schema),
            vec![vec![batch.slice(0, 3_000)], vec![batch.slice(3_000, 3_000)]],
        )?);
        let stock = make_stock_ctx(Arc::clone(&table))?;
        let unbounded: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let ctx = make_ctx(unbounded, false, Arc::clone(&table))?;

        for sql in [
            "SELECT k_i8, k_u16, k_i32, COUNT(*), SUM(v) FROM t GROUP BY k_i8, k_u16, k_i32",
            "SELECT k_i32, k_d32, COUNT(*), SUM(v) FROM t GROUP BY k_i32, k_d32",
            "SELECT k_i64, k_u64, COUNT(*), SUM(v) FROM t GROUP BY k_i64, k_u64",
            "SELECT k_ts, k_d32, k_i32, COUNT(*), SUM(v) FROM t GROUP BY k_ts, k_d32, k_i32",
        ] {
            let plan = physical(&ctx, sql).await?;
            assert_eq!(plan.name(), "MorselExec", "{sql}");
            let actual = collect(plan, ctx.task_ctx()).await?;
            let expected = stock.sql(sql).await?.collect().await?;
            assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{sql}");
        }
    }

    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn phase2_presizing_uses_distinct_estimate_not_row_count_and_respects_denied_probes()
-> Result<()> {
    const WORKERS: usize = 4;
    const DISTINCT_KEYS: usize = 50_000;
    const ROUNDS_PER_WORKER: usize = 4;
    const BATCH_ROWS: usize = 4_096;
    // 4 workers * 4 rounds * 50,000 = 800,000 total rows, but only 50,000 distinct keys
    // (16x repetition across rounds & workers). Each 50,000-row round has 100% unique keys
    // within a flush window, so raw bypass fires and pushes ~800K rows into mem_chunks.
    // Phase-2 HLL pre-sizing must size tables to ~50K distinct groups, NOT ~800K rows.
    const TOTAL_ROWS: usize = WORKERS * ROUNDS_PER_WORKER * DISTINCT_KEYS;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int64, false),
        Field::new("k2", DataType::Int32, false),
        Field::new("s", DataType::Utf8View, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let distinct_strings: Vec<String> = (0..DISTINCT_KEYS)
        .map(|i| format!("key-payload-{i:08}-view"))
        .collect();

    let mut parts: Vec<Vec<RecordBatch>> = Vec::with_capacity(WORKERS);
    for w in 0..WORKERS {
        let mut batches = Vec::new();
        for r in 0..ROUNDS_PER_WORKER {
            let mut cursor = 0usize;
            while cursor < DISTINCT_KEYS {
                let len = (DISTINCT_KEYS - cursor).min(BATCH_ROWS);
                let mut ks = Vec::with_capacity(len);
                let mut k2s = Vec::with_capacity(len);
                let mut ss = Vec::with_capacity(len);
                let mut vs = Vec::with_capacity(len);
                for off in 0..len {
                    let id = cursor + off;
                    ks.push(id as i64);
                    k2s.push((id % 7) as i32);
                    ss.push(distinct_strings[id].as_str());
                    vs.push(((w + r + id) % 97) as i64);
                }
                batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(ks)),
                        Arc::new(Int32Array::from(k2s)),
                        Arc::new(StringViewArray::from(ss)),
                        Arc::new(Int64Array::from(vs)),
                    ],
                )?);
                cursor += len;
            }
        }
        parts.push(batches);
    }
    let table = Arc::new(MemTable::try_new(Arc::clone(&schema), parts)?);

    let stock_ctx = {
        let mut cfg = SessionConfig::new()
            .with_target_partitions(WORKERS)
            .with_batch_size(BATCH_ROWS);
        cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Off;
        let ctx = SessionContext::new_with_config(cfg);
        ctx.register_table("t", Arc::clone(&table) as _)?;
        ctx
    };

    let make_ctx = |pool: Arc<dyn MemoryPool>| -> Result<SessionContext> {
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(pool)
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            )
            .build_arc()?;
        let mut cfg = SessionConfig::new()
            .with_target_partitions(WORKERS)
            .with_batch_size(BATCH_ROWS);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(WORKERS).unwrap(),
            )))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table("t", Arc::clone(&table) as _)?;
        Ok(ctx)
    };

    let queries = [
        (
            "direct_grouped",
            "SELECT k, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY k ORDER BY k LIMIT 25",
        ),
        (
            "group_count",
            "SELECT k, COUNT(*) AS c FROM t GROUP BY k ORDER BY k LIMIT 25",
        ),
        (
            "packed_multi_int",
            "SELECT k, k2, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY k, k2 ORDER BY k, k2 LIMIT 25",
        ),
        (
            "utf8view",
            "SELECT s, COUNT(*) AS c FROM t GROUP BY s ORDER BY s LIMIT 25",
        ),
    ];

    let unbounded_ctx = make_ctx(Arc::new(UnboundedMemoryPool::default()))?;
    for (label, sql) in queries {
        let expected = stock_ctx.sql(sql).await?.collect().await?;
        let plan = physical(&unbounded_ctx, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{label}");
        let actual = collect(Arc::clone(&plan), unbounded_ctx.task_ctx()).await?;
        assert_eq!(sorted_rows(&actual)?, sorted_rows(&expected)?, "{label}");

        // Confirm raw bypass pushed repeated rows into mem_chunks.
        assert!(
            metric(plan.as_ref(), "direct_scatter_rows") > 0,
            "{label}: expected raw bypass to engage across 50K-key rounds"
        );
        let presized_parts = metric(plan.as_ref(), "phase2_presized_partitions");
        let presized_groups = metric(plan.as_ref(), "phase2_presized_groups");
        assert_eq!(
            presized_parts, 64,
            "{label}: expected all 64 non-empty partitions to pre-size on unbounded pool"
        );
        // Total pre-sized groups across all 64 partitions must track ~50,000 distinct
        // groups (HLL + 10% headroom), NOT ~800,000 total incoming rows!
        assert!(
            (30_000..=90_000).contains(&presized_groups),
            "{label}: phase2_presized_groups={presized_groups} should track ~{DISTINCT_KEYS} distinct groups, not {TOTAL_ROWS} rows"
        );
        assert!(
            presized_groups * 8 < TOTAL_ROWS,
            "{label}: phase2_presized_groups={presized_groups} must be far below total_rows={TOTAL_ROWS}"
        );
    }

    // Verify `phase2_presized_partitions` is NOT incremented when a tight pool
    // denies pre-sizing probes (tables fall back cleanly to capacity 0).
    {
        // 100,000 unique rows (~1,562 distinct per partition, ~64 rows per chunk
        // slice). Phase-2 pre-size probes request >= 36 KiB at `reservation.size() == 0`,
        // while incremental chunk merges and output batches start well under 32 KiB.
        const PROBE_ROWS: usize = 100_000;
        let single_schema = Arc::new(Schema::new(vec![
            Field::new("k", DataType::Int64, false),
            Field::new("v", DataType::Int64, false),
        ]));
        let mut s_batches = Vec::new();
        let mut cursor = 0usize;
        while cursor < PROBE_ROWS {
            let len = (PROBE_ROWS - cursor).min(BATCH_ROWS);
            s_batches.push(RecordBatch::try_new(
                Arc::clone(&single_schema),
                vec![
                    Arc::new(Int64Array::from_iter_values(
                        (cursor..cursor + len).map(|i| i as i64),
                    )),
                    Arc::new(Int64Array::from_iter_values(
                        (cursor..cursor + len).map(|i| (i % 10) as i64),
                    )),
                ],
            )?);
            cursor += len;
        }
        let s_table = Arc::new(MemTable::try_new(single_schema, vec![s_batches])?);

        #[derive(Debug)]
        struct DenyFinalizeProbePool {
            inner: GreedyMemoryPool,
            denied_probes: std::sync::atomic::AtomicUsize,
        }
        impl std::fmt::Display for DenyFinalizeProbePool {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                write!(f, "DenyFinalizeProbePool({})", self.inner)
            }
        }
        impl MemoryPool for DenyFinalizeProbePool {
            fn name(&self) -> &str {
                "DenyFinalizeProbePool"
            }
            fn grow(&self, reservation: &MemoryReservation, additional: usize) {
                self.inner.grow(reservation, additional)
            }
            fn shrink(&self, reservation: &MemoryReservation, shrink: usize) {
                self.inner.shrink(reservation, shrink)
            }
            fn try_grow(
                &self,
                reservation: &MemoryReservation,
                additional: usize,
            ) -> Result<()> {
                if reservation.size() == 0
                    && reservation.consumer().name().ends_with("Finalize")
                    && additional >= 32_768
                {
                    self.denied_probes
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    return Err(DataFusionError::ResourcesExhausted(
                        "simulated denied Phase-2 pre-size probe".into(),
                    ));
                }
                self.inner.try_grow(reservation, additional)
            }
            fn reserved(&self) -> usize {
                self.inner.reserved()
            }
            fn memory_limit(&self) -> MemoryLimit {
                MemoryLimit::Infinite
            }
        }

        let deny_pool = Arc::new(DenyFinalizeProbePool {
            inner: GreedyMemoryPool::new(64 * 1024 * 1024),
            denied_probes: std::sync::atomic::AtomicUsize::new(0),
        });
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&deny_pool) as _)
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
            )
            .build_arc()?;
        let mut cfg = SessionConfig::new()
            .with_target_partitions(1)
            .with_batch_size(512);
        cfg.options_mut().execution.morsel_mode =
            datafusion::config::MorselMode::Required;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(cfg)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(1).unwrap(),
            )))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table("s", Arc::clone(&s_table) as _)?;

        for sql in [
            "SELECT k, COUNT(*) AS c FROM s GROUP BY k",
            "SELECT k, COUNT(*) AS c, SUM(v) AS sv FROM s GROUP BY k",
            "SELECT k, v, COUNT(*) AS c FROM s GROUP BY k, v",
        ] {
            let before_denied = deny_pool
                .denied_probes
                .load(std::sync::atomic::Ordering::Relaxed);
            let plan = physical(&ctx, sql).await?;
            let out = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            let total_rows: usize = out.iter().map(RecordBatch::num_rows).sum();
            assert_eq!(total_rows, PROBE_ROWS, "{sql}");
            let after_denied = deny_pool
                .denied_probes
                .load(std::sync::atomic::Ordering::Relaxed);
            assert_eq!(
                after_denied - before_denied,
                64,
                "{sql}: expected all 64 partition pre-size probes to be denied"
            );
            assert_eq!(
                metric(plan.as_ref(), "phase2_presized_partitions"),
                0,
                "{sql}: denied pre-size probes must NOT increment phase2_presized_partitions"
            );
            assert_eq!(
                metric(plan.as_ref(), "phase2_presized_groups"),
                0,
                "{sql}: denied pre-size probes must NOT increment phase2_presized_groups"
            );
            assert_eq!(deny_pool.reserved(), 0, "{sql}: leaked memory");
        }
    }

    Ok(())
}

/// End-to-end verification of precomputed `u64` hash reuse across:
/// - `flush_to_radix` (`emit_with_hashes` avoiding redundant `hash_group_columns`),
/// - lock-free Phase-2 parallel radix merge (`RadixChunk::hashes` -> `intern_with_hashes`),
/// - lazy non-spilling `SharedRadixAggState` (`drain_radix_store` / `push_permuted_batch` / `push_partial_batch`),
/// - tight spillable disk spill & replay,
/// covering `Utf8View` (90-byte URLs + inline + NULLs), `BinaryView`, multi-column
/// `GroupValuesColumn`, `TwoUtf8View` promotion, and `SELECT DISTINCT`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn utf8view_precomputed_hash_reuse_radix_shared_and_spill_parity() -> Result<()> {
    use arrow::array::BinaryViewArray;
    use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::execution::session_state::SessionStateBuilder;
    use datafusion::morsel::MorselQueryPlanner;
    use datafusion::prelude::SessionConfig;
    use std::num::NonZeroUsize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("url", DataType::Utf8View, true),
        Field::new("short_s", DataType::Utf8View, true),
        Field::new("bin", DataType::BinaryView, true),
        Field::new("k", DataType::Int64, true),
        Field::new("v", DataType::Int64, false),
    ]));

    // 14,000 distinct groups across 4 partitions (28,000 rows) — exceeds
    // `RADIX_TRANSITION_GROUPS` (4,096) and `PREAGG_FLUSH_BYTES` (4 MiB for
    // 90-byte URLs) to exercise multiple `flush_to_radix` cycles, Phase-2
    // parallel radix merge, `SharedRadixAggState`, and disk spill.
    const NUM_GROUPS: usize = 14_000;
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 4];
    for (p, part) in partitions.iter_mut().enumerate() {
        for chunk in 0..12usize {
            let n = 1_000usize;
            let mut urls = Vec::with_capacity(n);
            let mut short_s = Vec::with_capacity(n);
            let mut bins = Vec::with_capacity(n);
            let mut ks = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            for j in 0..n {
                let row = (p * 12 + chunk) * n + j;
                let g = row % NUM_GROUPS;
                if g == 0 {
                    urls.push(None);
                    short_s.push(None);
                    bins.push(None);
                    ks.push(None);
                } else if g.is_multiple_of(17) {
                    // Mix in <=12-byte inline views alongside 90-byte URLs
                    urls.push(Some(format!("u{g:05}")));
                    short_s.push(Some(format!("s{}", g % 64)));
                    bins.push(Some(format!("b{g:05}").into_bytes()));
                    ks.push(Some((g % 97) as i64));
                } else {
                    urls.push(Some(format!(
                        "https://clickbench.example.org/events/page/{g:07}/detail?utm_source=morsel&idx={}",
                        g % 251
                    )));
                    short_s.push(Some(format!("tag_{}", g % 32)));
                    bins.push(Some(
                        format!("binary_payload_for_group_{g:07}_exceeding_twelve_bytes")
                            .into_bytes(),
                    ));
                    ks.push(Some((g % 97) as i64));
                }
                vs.push((g % 100) as i64 + 1);
            }
            part.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(StringViewArray::from(urls)),
                    Arc::new(StringViewArray::from(short_s)),
                    Arc::new(BinaryViewArray::from(
                        bins.iter()
                            .map(|b| b.as_deref())
                            .collect::<Vec<Option<&[u8]>>>(),
                    )),
                    Arc::new(Int64Array::from(ks)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?);
        }
    }

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);
    let stock = SessionContext::new();
    stock.register_table("t", mem.clone())?;

    let queries = [
        // Single Utf8View -> GroupValuesBytesView
        "SELECT url, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY url",
        // Single BinaryView -> GroupValuesBytesView
        "SELECT bin, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY bin",
        // Multi-column (Utf8View, Int64) -> GroupValuesColumn
        "SELECT url, k, COUNT(*) AS c, SUM(v) AS sv FROM t GROUP BY url, k",
        // Two Utf8View columns with >12-byte strings -> TwoUtf8View promotion to GroupValuesColumn
        "SELECT url, short_s, COUNT(*) AS c FROM t GROUP BY url, short_s",
        // DISTINCT Utf8View -> DistinctRadixMerger with GroupValuesBytesView
        "SELECT DISTINCT url FROM t",
    ];

    let mut expected_results = Vec::with_capacity(queries.len());
    for sql in &queries {
        let out = stock.sql(sql).await?.collect().await?;
        expected_results.push(sorted_rows(&out)?);
    }

    let build_ctx =
        |pool: Arc<dyn MemoryPool>, enable_spill: bool| -> Result<SessionContext> {
            let mut rt = RuntimeEnvBuilder::new().with_memory_pool(pool);
            if !enable_spill {
                rt = rt.with_disk_manager_builder(
                    DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
                );
            }
            let runtime = rt.build_arc()?;
            let mut cfg = SessionConfig::new()
                .with_target_partitions(4)
                .with_batch_size(1024);
            cfg.options_mut().execution.morsel_mode =
                datafusion::config::MorselMode::Required;
            let state = SessionStateBuilder::new_with_default_features()
                .with_config(cfg)
                .with_runtime_env(runtime)
                .with_query_planner(Arc::new(MorselQueryPlanner::new(
                    NonZeroUsize::new(4).unwrap(),
                )))
                .build();
            let ctx = SessionContext::new_with_state(state);
            ctx.register_table("t", mem.clone())?;
            Ok(ctx)
        };

    // 1. In-memory parallel Phase-2 radix merge (UnboundedMemoryPool)
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
        let ctx = build_ctx(Arc::clone(&pool), false)?;
        for (sql, expected) in queries.iter().zip(&expected_results) {
            let plan = physical(&ctx, sql).await?;
            assert_eq!(plan.name(), "MorselExec", "unbounded: {sql}");
            let actual = collect(plan, ctx.task_ctx()).await?;
            assert_eq!(&sorted_rows(&actual)?, expected, "unbounded: {sql}");
            assert_eq!(pool.reserved(), 0, "unbounded leaked memory: {sql}");
        }
    }

    // 2. Non-spilling bounded GreedyMemoryPool (triggers SharedRadixAggState)
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(5 * 1024 * 1024));
        let ctx = build_ctx(Arc::clone(&pool), false)?;
        for (idx, (sql, expected)) in queries.iter().zip(&expected_results).enumerate() {
            let plan = physical(&ctx, sql).await?;
            assert_eq!(plan.name(), "MorselExec", "shared_radix: {sql}");
            let actual = collect(Arc::clone(&plan), ctx.task_ctx()).await?;
            assert_eq!(&sorted_rows(&actual)?, expected, "shared_radix: {sql}");
            // Queries 0..4 are `GROUP BY` queries backed by `SharedRadixAggState`;
            // verify shared radix actually activated under the 5 MiB pool.
            if idx < 4 {
                assert!(
                    metric(plan.as_ref(), "shared_radix_activations") >= 1,
                    "shared_radix did not activate under 5 MiB pool: {sql}"
                );
            }
            assert_eq!(pool.reserved(), 0, "shared_radix leaked memory: {sql}");
        }
    }

    // 3. Tight spillable GreedyMemoryPool (triggers disk spill & replay)
    {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(2 * 1024 * 1024));
        let ctx = build_ctx(Arc::clone(&pool), true)?;
        for (sql, expected) in queries.iter().zip(&expected_results) {
            let plan = physical(&ctx, sql).await?;
            assert_eq!(plan.name(), "MorselExec", "spilled: {sql}");
            let actual = collect(plan, ctx.task_ctx()).await?;
            assert_eq!(&sorted_rows(&actual)?, expected, "spilled: {sql}");
            assert_eq!(pool.reserved(), 0, "spilled leaked memory: {sql}");
        }
    }

    Ok(())
}

/// Regression test for issue #279 review feedback:
/// - Non-null and nullable `(Int64, Int32)` `GROUP BY` (`PackedMultiInt`) and
///   inline `(Utf8View, Utf8View)` (`TwoUtf8View`) must NOT store unused `u64`
///   hashes in `RadixChunk` (`radix_hashed_chunks == 0`).
/// - Single `Utf8View` `GROUP BY` (`GroupValuesBytesView`) and promoted
///   `GroupValuesColumn` MUST store precomputed `u64` hashes in `RadixChunk`
///   (`radix_hashed_chunks >= 1`).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn radix_chunk_hashes_skipped_for_packed_multi_int_and_inline_two_utf8view_stored_for_utf8view()
-> Result<()> {
    use datafusion::execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion::execution::memory_pool::{
        GreedyMemoryPool, MemoryPool, UnboundedMemoryPool,
    };
    use datafusion::execution::runtime_env::RuntimeEnvBuilder;
    use datafusion::execution::session_state::SessionStateBuilder;
    use datafusion::morsel::MorselQueryPlanner;
    use datafusion::prelude::SessionConfig;
    use std::num::NonZeroUsize;

    let schema = Arc::new(Schema::new(vec![
        Field::new("a_nn", DataType::Int64, false),
        Field::new("b_nn", DataType::Int32, false),
        Field::new("a_null", DataType::Int64, true),
        Field::new("b_null", DataType::Int32, true),
        Field::new("s1_inline", DataType::Utf8View, false),
        Field::new("s2_inline", DataType::Utf8View, false),
        Field::new("url", DataType::Utf8View, true),
        Field::new("v", DataType::Int64, false),
    ]));

    // 10,000 distinct groups across 2 partitions (20,000 rows) -> exceeds
    // `RADIX_TRANSITION_GROUPS` (4,096) so every query flushes into radix chunks.
    const NUM_GROUPS: usize = 10_000;
    let mut partitions: Vec<Vec<RecordBatch>> = vec![Vec::new(); 2];
    for (p, part) in partitions.iter_mut().enumerate() {
        for chunk in 0..10usize {
            let n = 1_000usize;
            let mut a_nn = Vec::with_capacity(n);
            let mut b_nn = Vec::with_capacity(n);
            let mut a_null = Vec::with_capacity(n);
            let mut b_null = Vec::with_capacity(n);
            let mut s1 = Vec::with_capacity(n);
            let mut s2 = Vec::with_capacity(n);
            let mut urls = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            for j in 0..n {
                let row = (p * 10 + chunk) * n + j;
                let g = row % NUM_GROUPS;
                a_nn.push(g as i64);
                b_nn.push((g * 3) as i32);
                a_null.push(Some(g as i64));
                b_null.push(Some((g * 3) as i32));
                s1.push(format!("k{g:05}"));
                s2.push(format!("v{:04}", g % 1000));
                urls.push(Some(format!(
                    "https://clickbench.example.org/watch?id={g:07}&src=radix"
                )));
                vs.push((g % 50) as i64 + 1);
            }
            part.push(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int64Array::from(a_nn)),
                    Arc::new(Int32Array::from(b_nn)),
                    Arc::new(Int64Array::from(a_null)),
                    Arc::new(Int32Array::from(b_null)),
                    Arc::new(StringViewArray::from(s1)),
                    Arc::new(StringViewArray::from(s2)),
                    Arc::new(StringViewArray::from(urls)),
                    Arc::new(Int64Array::from(vs)),
                ],
            )?);
        }
    }

    let mem = Arc::new(MemTable::try_new(Arc::clone(&schema), partitions)?);
    let stock = SessionContext::new();
    stock.register_table("t", mem.clone())?;

    let pool: Arc<dyn MemoryPool> = Arc::new(UnboundedMemoryPool::default());
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&pool))
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()?;
    let mut cfg = SessionConfig::new()
        .with_target_partitions(2)
        .with_batch_size(1024);
    cfg.options_mut().execution.morsel_mode = datafusion::config::MorselMode::Required;
    let state = SessionStateBuilder::new_with_default_features()
        .with_config(cfg)
        .with_runtime_env(runtime)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(2).unwrap(),
        )))
        .build();
    let native = SessionContext::new_with_state(state);
    native.register_table("t", mem.clone())?;

    let cases: &[(&str, bool)] = &[
        // Non-null (Int64, Int32) -> PackedMultiInt: must NOT store hashes
        (
            "SELECT a_nn, b_nn, SUM(v) FROM t GROUP BY a_nn, b_nn",
            false,
        ),
        // Nullable (Int64, Int32) -> optimistic PackedMultiInt: must NOT store hashes
        (
            "SELECT a_null, b_null, SUM(v) FROM t GROUP BY a_null, b_null",
            false,
        ),
        // Inline (Utf8View, Utf8View) -> TwoUtf8View: must NOT store hashes
        (
            "SELECT s1_inline, s2_inline, SUM(v) FROM t GROUP BY s1_inline, s2_inline",
            false,
        ),
        // Single Utf8View -> GroupValuesBytesView: MUST store hashes
        ("SELECT url, SUM(v) FROM t GROUP BY url", true),
        // Multi-column (Utf8View, Int64) -> GroupValuesColumn: MUST store hashes
        ("SELECT url, a_nn, SUM(v) FROM t GROUP BY url, a_nn", true),
    ];

    for &(sql, expect_hashed_chunks) in cases {
        let expected = sorted_rows(&stock.sql(sql).await?.collect().await?)?;
        let plan = physical(&native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "{sql}");
        let actual = collect(Arc::clone(&plan), native.task_ctx()).await?;
        assert_eq!(sorted_rows(&actual)?, expected, "{sql}");
        assert!(
            metric(plan.as_ref(), "preagg_reused_flushes") >= 1,
            "{sql}: expected radix flushes to occur"
        );
        let hashed_chunks = metric(plan.as_ref(), "radix_hashed_chunks");
        if expect_hashed_chunks {
            assert!(
                hashed_chunks >= 1,
                "{sql}: expected radix chunks to store precomputed hashes, got {hashed_chunks}"
            );
        } else {
            assert_eq!(
                hashed_chunks, 0,
                "{sql}: expected radix chunks to skip storing unused hashes, got {hashed_chunks}"
            );
        }
        assert_eq!(pool.reserved(), 0, "{sql}: leaked memory");
    }

    // Also exercise SharedRadixAggState (`uses_precomputed_hashes`) and DISTINCT
    // parity on non-null (Int64, Int32) and Utf8View under a tight non-spilling pool.
    let tight_pool: Arc<dyn MemoryPool> =
        Arc::new(GreedyMemoryPool::new(4 * 1024 * 1024));
    let tight_rt = RuntimeEnvBuilder::new()
        .with_memory_pool(Arc::clone(&tight_pool))
        .with_disk_manager_builder(
            DiskManagerBuilder::default().with_mode(DiskManagerMode::Disabled),
        )
        .build_arc()?;
    let mut tight_cfg = SessionConfig::new()
        .with_target_partitions(2)
        .with_batch_size(1024);
    tight_cfg.options_mut().execution.morsel_mode =
        datafusion::config::MorselMode::Required;
    let tight_state = SessionStateBuilder::new_with_default_features()
        .with_config(tight_cfg)
        .with_runtime_env(tight_rt)
        .with_query_planner(Arc::new(MorselQueryPlanner::new(
            NonZeroUsize::new(2).unwrap(),
        )))
        .build();
    let tight_native = SessionContext::new_with_state(tight_state);
    tight_native.register_table("t", mem)?;

    for sql in [
        "SELECT a_nn, b_nn, SUM(v) FROM t GROUP BY a_nn, b_nn",
        "SELECT DISTINCT a_nn, b_nn FROM t",
        "SELECT DISTINCT url FROM t",
    ] {
        let expected = sorted_rows(&stock.sql(sql).await?.collect().await?)?;
        let plan = physical(&tight_native, sql).await?;
        assert_eq!(plan.name(), "MorselExec", "tight: {sql}");
        let actual = collect(plan, tight_native.task_ctx()).await?;
        assert_eq!(sorted_rows(&actual)?, expected, "tight: {sql}");
        assert_eq!(tight_pool.reserved(), 0, "tight leaked memory: {sql}");
    }

    Ok(())
}
