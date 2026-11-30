// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::num::NonZeroUsize;
use std::ops::Range;
use std::time::Duration;

use arrow::array::{Int32Array, RecordBatch};
use bytes::Bytes;
use datafusion_common::ScalarValue;
use datafusion_datasource::file_groups::FileGroup;
use datafusion_datasource::file_scan_config::FileScanConfigBuilder;
use datafusion_datasource_parquet::{
    DefaultParquetFileReaderFactory, ParquetFileReaderFactory,
};
use datafusion_execution::object_store::ObjectStoreUrl;
use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};
use datafusion_physical_plan::metrics::MetricsSet;
use futures::{FutureExt, StreamExt, future::BoxFuture};
use object_store::{ObjectStore, ObjectStoreExt, memory::InMemory};
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ArrowReaderOptions;
use parquet::arrow::async_reader::AsyncFileReader;
use parquet::errors::{ParquetError, Result as ParquetResult};
use parquet::file::metadata::ParquetMetaData;
use parquet::file::properties::WriterProperties;
use rstest::rstest;
use tokio::sync::{mpsc, oneshot};
use tokio::time::timeout;

use super::*;
use crate::morsel::{
    CountSink, MorselExec, MorselMetrics, Operator, Pipeline, PipelineRun, Sink, Source,
};

const GROUPS: usize = 8;
const WORKERS: usize = 2;
const SINK_CAPACITY: usize = 1;
const DEADLINE: Duration = Duration::from_secs(10);
const QUIET: Duration = Duration::from_millis(50);

fn metric_total(report: &MetricsSet, name: &str) -> usize {
    report
        .iter()
        .filter(|m| m.value().name() == name)
        .map(|m| m.value().as_usize())
        .sum()
}

type Request = oneshot::Sender<ParquetResult<()>>;

#[derive(Debug)]
struct Gates {
    requests: mpsc::UnboundedSender<Request>,
    opened: AtomicUsize,
    active: AtomicUsize,
}

struct InFlight<'a>(&'a AtomicUsize);

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct GatedFactory {
    inner: DefaultParquetFileReaderFactory,
    gates: Arc<Gates>,
}

impl ParquetFileReaderFactory for GatedFactory {
    fn create_reader(
        &self,
        partition: usize,
        file: PartitionedFile,
        hint: Option<usize>,
        metrics: &ExecutionPlanMetricsSet,
    ) -> Result<Box<dyn AsyncFileReader + Send>> {
        self.gates.opened.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(GatedReader {
            reader: self.inner.create_reader(partition, file, hint, metrics)?,
            gates: Arc::clone(&self.gates),
        }))
    }
}

struct GatedReader {
    reader: Box<dyn AsyncFileReader + Send>,
    gates: Arc<Gates>,
}

impl AsyncFileReader for GatedReader {
    fn get_bytes(&mut self, range: Range<u64>) -> BoxFuture<'_, ParquetResult<Bytes>> {
        self.reader.get_bytes(range)
    }

    fn get_metadata<'a>(
        &'a mut self,
        options: Option<&'a ArrowReaderOptions>,
    ) -> BoxFuture<'a, ParquetResult<Arc<ParquetMetaData>>> {
        self.reader.get_metadata(options)
    }

    fn get_byte_ranges(
        &mut self,
        ranges: Vec<Range<u64>>,
    ) -> BoxFuture<'_, ParquetResult<Vec<Bytes>>> {
        async move {
            self.gates.active.fetch_add(1, Ordering::SeqCst);
            let _active = InFlight(&self.gates.active);
            let (release, wait) = oneshot::channel();
            self.gates.requests.send(release).unwrap();
            wait.await.unwrap()?;
            self.reader.get_byte_ranges(ranges).await
        }
        .boxed()
    }
}

struct ControlledScan {
    plan: MorselExec,
    context: Arc<TaskContext>,
    requests: mpsc::UnboundedReceiver<Request>,
    gates: Arc<Gates>,
    measurement: Arc<MorselMetrics>,
    group_bytes: usize,
}

impl ControlledScan {
    async fn new(num_files: usize, workers: usize, count: bool) -> Result<Self> {
        let batch = RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from_iter_values(0..GROUPS as i32)) as _,
        )])?;
        let mut bytes = Vec::new();
        let props = WriterProperties::builder()
            .set_max_row_group_row_count(Some(1))
            .build();
        let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(props))?;
        writer.write(&batch)?;
        let metadata = writer.close()?;
        let group_bytes = metadata.row_group(0).compressed_size();
        assert!(
            metadata
                .row_groups()
                .iter()
                .all(|group| group.compressed_size() == group_bytes)
        );
        let bytes = Bytes::from(bytes);
        let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
        let mut files = Vec::new();
        for file in 0..num_files {
            let file =
                PartitionedFile::new(format!("{file}.parquet"), bytes.len() as u64);
            store
                .put(&file.object_meta.location, bytes.clone().into())
                .await?;
            files.push(file);
        }
        let (send, requests) = mpsc::unbounded_channel();
        let gates = Arc::new(Gates {
            requests: send,
            opened: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
        });
        let parquet = ParquetSource::new(batch.schema())
            .with_parquet_file_reader_factory(Arc::new(GatedFactory {
                inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
                gates: Arc::clone(&gates),
            }));
        let metrics = parquet.metrics().clone();
        let context = Arc::new(TaskContext::default());
        let url = ObjectStoreUrl::parse("memory://morsel")?;
        context
            .runtime_env()
            .register_object_store(url.as_ref(), store);
        let config = FileScanConfigBuilder::new(url, Arc::new(parquet))
            .with_file_groups(vec![FileGroup::new(files)])
            .build();
        let files = config.file_groups[0].files().to_vec().into();
        let schema = config.projected_schema()?;
        let (sink, output_schema) = if count {
            let output_schema = Arc::new(arrow::datatypes::Schema::new(vec![
                arrow::datatypes::Field::new(
                    "n",
                    arrow::datatypes::DataType::Int64,
                    false,
                ),
            ]));
            (
                Sink::Count {
                    sink: CountSink::new(Arc::clone(&output_schema)),
                    result_operators: vec![],
                    post_sort: None,
                },
                output_schema,
            )
        } else {
            (Sink::Result, Arc::clone(&schema))
        };
        let plan = MorselExec::new(
            Pipeline {
                source: Source::Parquet(ParquetScan {
                    table: "test".into(),
                    schema,
                    config: Some(Box::new(config)),
                    files,
                    pushdown_filters: false,
                    bulk_scan_plan: None,
                    dynamic_join_filters: Vec::new(),
                    universal_shared_filter_ids: Vec::new(),
                    dynamic_topn_filter: None,
                    dynamic_frozen_group_filter: None,
                    metrics,
                }),
                operators: vec![],
                workers: NonZeroUsize::new(workers).unwrap(),
                sink,
                sink_capacity: SINK_CAPACITY,
            },
            output_schema,
        );
        Ok(Self {
            plan,
            context,
            requests,
            gates,
            measurement: Arc::default(),
            group_bytes: group_bytes as usize,
        })
    }

    fn start(&self, measure: bool) -> PipelineRun {
        Arc::clone(&self.plan.pipeline).start(
            Arc::clone(&self.context),
            self.plan.metrics.clone(),
            measure.then(|| RunMetrics::start(Arc::clone(&self.measurement))),
        )
    }

    async fn report(&self, measure: bool) -> Option<MetricsSet> {
        if !measure {
            assert!(self.measurement.take_runs().is_empty());
            return None;
        }
        timeout(DEADLINE, async {
            loop {
                let mut reports = self.measurement.take_runs();
                if let Some(report) = reports.pop() {
                    assert!(reports.is_empty());
                    return Some(report);
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("metrics were not finalized")
    }

    async fn request(&mut self) -> Request {
        timeout(DEADLINE, self.requests.recv())
            .await
            .expect("data I/O never started")
            .unwrap()
    }

    fn metric(&self, name: &str) -> usize {
        self.plan
            .metrics
            .clone_inner()
            .sum_by_name(name)
            .map_or(0, |value| value.as_usize())
    }

    async fn wait_stopped(&self) {
        // No opened readers should still own gates; only the scan and factory.
        timeout(DEADLINE, async {
            while Arc::strong_count(&self.plan.pipeline) != 1
                || self.gates.active.load(Ordering::SeqCst) != 0
                || Arc::strong_count(&self.gates) != 2
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("worker or data I/O task did not stop");
    }
}

#[rstest]
#[case::unmeasured(false)]
#[case::measured(true)]
#[tokio::test]
async fn shared_workers_claim_one_stock_groups_readers_with_bounded_backpressure(
    #[case] measure: bool,
) -> Result<()> {
    let mut scan = ControlledScan::new(1, WORKERS, false).await?;
    let mut run = scan.start(measure);
    let ready_capacity = WORKERS;
    let capacity = SINK_CAPACITY + WORKERS + ready_capacity;
    for _ in 0..capacity {
        scan.request().await.send(Ok(())).unwrap();
    }
    // Even with the sink, workers and ready queue full, the lane should start
    // the next row-group read without waiting for a ready-queue permit.
    scan.request().await.send(Ok(())).unwrap();
    // The completed reader now waits for space; the lane cannot fetch another.
    assert!(timeout(QUIET, scan.requests.recv()).await.is_err());
    assert_eq!(run.rx.len(), SINK_CAPACITY);
    assert_eq!(
        scan.metric("parquet_morsels_claimed"),
        SINK_CAPACITY + WORKERS
    );
    assert_eq!(scan.gates.opened.load(Ordering::SeqCst), 1);
    assert_eq!(scan.gates.active.load(Ordering::SeqCst), 0);

    let ((mut rows, peak_batch_bytes), ()) = timeout(DEADLINE, async {
        tokio::try_join!(
            async {
                let mut rows = Vec::new();
                let mut peak_batch_bytes = 0;
                while let Some(batch) = run.next().await? {
                    let array = batch
                        .column(0)
                        .as_any()
                        .downcast_ref::<Int32Array>()
                        .unwrap();
                    rows.extend_from_slice(array.values());
                    peak_batch_bytes =
                        peak_batch_bytes.max(array.values().inner().capacity());
                }
                Ok::<_, datafusion_common::DataFusionError>((rows, peak_batch_bytes))
            },
            async {
                for _ in (capacity + 1)..GROUPS {
                    scan.request().await.send(Ok(())).unwrap();
                }
                Ok(())
            }
        )
    })
    .await
    .expect("did not drain after resuming the sink")?;
    rows.sort_unstable();
    assert_eq!(rows, (0..GROUPS as i32).collect::<Vec<_>>());
    assert_eq!(scan.metric("parquet_morsels_claimed"), GROUPS);
    drop(run);
    let Some(report) = scan.report(measure).await else {
        return Ok(());
    };
    let metric = |name| report.sum_by_name(name).unwrap().as_usize();
    assert_eq!(metric("morsels_claimed"), GROUPS);
    assert_eq!(metric("morsels_completed"), GROUPS);
    for worker in ["0", "1"] {
        let value = |name| {
            report
                .iter()
                .find(|m| {
                    m.value().name() == name
                        && m.labels()
                            .iter()
                            .any(|l| l.name() == "worker" && l.value() == worker)
                })
                .unwrap()
                .value()
                .as_usize()
        };
        let claimed = value("morsels_claimed");
        assert!(claimed > 0);
        assert_eq!(claimed, value("morsels_completed"));
        assert!(value("morsel_decode_work") > 0);
        assert!(value("morsel_process_work") > 0);
    }
    assert!(metric("morsel_output_wait") >= (QUIET / 2).as_nanos() as usize);
    assert_eq!(metric("morsel_peak_ready_depth"), ready_capacity);
    assert_eq!(
        metric("morsel_peak_ready_compressed_bytes_estimate"),
        ready_capacity * scan.group_bytes
    );
    assert_eq!(metric("morsel_peak_output_depth"), SINK_CAPACITY);
    assert_eq!(metric("morsel_peak_output_arrow_bytes"), peak_batch_bytes);
    Ok(())
}

#[rstest]
#[case::unmeasured(false)]
#[case::measured(true)]
#[tokio::test]
async fn pending_data_io_prevents_finalization_and_is_cancelled_on_drop(
    #[case] measure: bool,
) -> Result<()> {
    let mut scan = ControlledScan::new(1, WORKERS, true).await?;
    let mut run = scan.start(measure);
    let first = scan.request().await;
    assert_eq!(scan.metric("parquet_morsels_claimed"), 0);
    first.send(Ok(())).unwrap();
    let mut second = scan.request().await;
    assert!(timeout(QUIET, run.next()).await.is_err());
    assert_eq!(scan.metric("parquet_morsels_claimed"), 1);
    assert_eq!(scan.metric("count_finalizations"), 0);
    drop(run);
    timeout(DEADLINE, second.closed())
        .await
        .expect("pending I/O not cancelled");
    scan.wait_stopped().await;
    assert_eq!(scan.metric("count_finalizations"), 0);
    let Some(report) = scan.report(measure).await else {
        return Ok(());
    };
    let metric = |name| metric_total(&report, name);
    assert_eq!(metric("morsels_claimed"), 1);
    assert_eq!(metric("morsels_completed"), 1);
    assert!(metric("morsel_pending_io") >= (QUIET / 2).as_nanos() as usize);
    assert!(metric("morsel_ready_wait") >= (QUIET / 2).as_nanos() as usize);
    assert_eq!(metric("morsel_output_wait"), 0);
    assert_eq!(metric("morsel_peak_output_depth"), 0);
    Ok(())
}

#[rstest]
#[case::unmeasured(WORKERS, WORKERS, false)]
#[case::eight_workers(8, 8, true)]
#[case::capped(24, 16, true)]
#[tokio::test]
async fn bounded_pending_io_releases_peers_on_error_without_finalizing(
    #[case] workers: usize,
    #[case] lanes: usize,
    #[case] measure: bool,
) -> Result<()> {
    let mut scan = ControlledScan::new(lanes + 2, workers, true).await?;
    let mut run = scan.start(measure);
    let mut pending = Vec::new();
    for _ in 0..lanes {
        pending.push(scan.request().await);
    }
    assert!(timeout(QUIET, scan.requests.recv()).await.is_err());
    assert_eq!(scan.gates.opened.load(Ordering::SeqCst), lanes);
    assert_eq!(scan.gates.active.load(Ordering::SeqCst), lanes);
    pending
        .pop()
        .unwrap()
        .send(Err(ParquetError::General("gated data read failed".into())))
        .unwrap();
    let error = timeout(DEADLINE, run.next())
        .await
        .expect("I/O error was not reported")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("gated data read failed") && error.contains(".parquet"),
        "{error}"
    );
    for mut request in pending {
        timeout(DEADLINE, request.closed())
            .await
            .expect("peer I/O not cancelled");
    }
    drop(run);
    scan.wait_stopped().await;
    assert_eq!(scan.metric("count_finalizations"), 0);
    let Some(report) = scan.report(measure).await else {
        return Ok(());
    };
    let metric = |name| metric_total(&report, name);
    assert!(metric("morsel_pending_io") > 0);
    assert!(metric("morsel_ready_wait") > 0);
    for name in [
        "morsels_claimed",
        "morsels_completed",
        "morsel_decode_work",
        "morsel_process_work",
        "morsel_output_wait",
    ] {
        assert_eq!(metric(name), 0, "{name}");
    }
    Ok(())
}

#[rstest]
#[case::unmeasured(false)]
#[case::measured(true)]
#[tokio::test]
async fn io_error_aborts_peers_even_with_full_result_and_ready_queues(
    #[case] measure: bool,
) -> Result<()> {
    let mut scan = ControlledScan::new(2, WORKERS, false).await?;
    let mut run = scan.start(measure);
    let held = scan.request().await;
    // One file is stalled in I/O and the other fills both queues and parks
    // with one more reader waiting to publish.
    for _ in 0..=SINK_CAPACITY + 2 * WORKERS {
        scan.request().await.send(Ok(())).unwrap();
    }
    assert!(timeout(QUIET, scan.requests.recv()).await.is_err());
    assert_eq!(run.rx.len(), SINK_CAPACITY);
    held.send(Err(ParquetError::General(
        "test I/O error with full sink".into(),
    )))
    .unwrap();
    scan.wait_stopped().await;
    assert_eq!(run.rx.len(), SINK_CAPACITY);
    let error = run.next().await.unwrap_err().to_string();
    assert!(error.contains("test I/O error with full sink"), "{error}");
    drop(run);
    let Some(report) = scan.report(measure).await else {
        return Ok(());
    };
    let metric = |name| metric_total(&report, name);
    assert_eq!(metric("morsels_claimed"), SINK_CAPACITY + WORKERS);
    assert_eq!(metric("morsels_completed"), SINK_CAPACITY);
    assert!(metric("morsel_output_wait") >= (QUIET / 2).as_nanos() as usize);
    Ok(())
}

#[tokio::test]
async fn worker_error_cancels_in_flight_parquet_lanes() -> Result<()> {
    let mut scan = ControlledScan::new(2, WORKERS, true).await?;
    Arc::get_mut(&mut scan.plan.pipeline)
        .unwrap()
        .operators
        .push(Operator::Filter {
            predicate: Arc::new(Literal::new(ScalarValue::Int32(Some(1)))),
            projection: Some(vec![]),
        });
    let mut run = scan.start(true);
    let first = scan.request().await;
    let mut peer = scan.request().await;
    first.send(Ok(())).unwrap();
    let error = timeout(DEADLINE, run.next())
        .await
        .expect("worker error was not reported")
        .unwrap_err()
        .to_string();
    assert!(error.contains("non-boolean predicates"), "{error}");
    timeout(DEADLINE, peer.closed())
        .await
        .expect("peer I/O not cancelled on worker error");
    drop(run);
    scan.wait_stopped().await;
    assert_eq!(scan.metric("count_finalizations"), 0);
    let report = scan.report(true).await.unwrap();
    assert_eq!(metric_total(&report, "morsels_claimed"), 1);
    assert_eq!(metric_total(&report, "morsels_completed"), 0);
    Ok(())
}

#[tokio::test]
async fn stock_morsel_drives_data_io_when_polled() -> Result<()> {
    let mut scan = ControlledScan::new(1, WORKERS, false).await?;
    let Source::Parquet(source) = &scan.plan.pipeline.source else {
        unreachable!()
    };
    let config = source.config.as_ref().unwrap();
    let store = scan
        .context
        .runtime_env()
        .object_store(&config.object_store_url)?;
    let morselizer = config
        .file_source()
        .with_batch_size(1)
        .create_morselizer(store, config, 0)?;
    let mut planner = morselizer.plan_file(source.files[0].clone())?;
    let mut stream = timeout(DEADLINE, async {
        loop {
            let mut plan = planner
                .plan()?
                .expect("stock scan unexpectedly pruned the file");
            if let Some(morsel) = plan.take_morsels().pop() {
                return Ok::<_, datafusion_common::DataFusionError>(morsel.into_stream());
            }
            planner = if let Some(io) = plan.take_pending_planner() {
                io.await?
            } else {
                plan.take_ready_planners().pop().unwrap()
            };
        }
    })
    .await
    .expect("stock planning did not complete")?;
    assert!(scan.requests.try_recv().is_err());
    let mut batch = stream.next();
    assert!(futures::poll!(&mut batch).is_pending());
    scan.request().await.send(Ok(())).unwrap();
    assert_eq!(
        timeout(DEADLINE, batch).await.unwrap().unwrap()?.num_rows(),
        1
    );
    Ok(())
}

#[tokio::test]
async fn pushdown_skips_phase2_for_unmatched_rg_and_cancels_pending_phase2_io()
-> Result<()> {
    // RG 0 has one match for `gate % 10 = 5` (requires Phase-1 gate + Phase-2 payload);
    // RG 1 has zero matches (stats cannot prune modulo; Phase-2 payload must be skipped).
    let batch = RecordBatch::try_from_iter([
        ("gate", Arc::new(Int32Array::from(vec![5, 6, 1, 2])) as _),
        (
            "payload",
            Arc::new(Int32Array::from(vec![100, 200, 300, 400])) as _,
        ),
    ])?;
    let mut bytes = Vec::new();
    let props = WriterProperties::builder()
        .set_max_row_group_row_count(Some(2))
        .build();
    let mut writer = ArrowWriter::try_new(&mut bytes, batch.schema(), Some(props))?;
    writer.write(&batch)?;
    writer.close()?;
    let bytes = Bytes::from(bytes);
    let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
    let file = PartitionedFile::new("filtered.parquet".to_string(), bytes.len() as u64);
    store.put(&file.object_meta.location, bytes.into()).await?;

    // Predicate: `gate % 10 = 5`
    let predicate: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::new(BinaryExpr::new(
            Arc::new(Column::new("gate", 0)),
            datafusion_expr::Operator::Modulo,
            Arc::new(Literal::new(ScalarValue::Int32(Some(10)))),
        )),
        datafusion_expr::Operator::Eq,
        Arc::new(Literal::new(ScalarValue::Int32(Some(5)))),
    ));

    struct FilteredGatedScan {
        plan: MorselExec,
        context: Arc<TaskContext>,
        requests: mpsc::UnboundedReceiver<Request>,
        gates: Arc<Gates>,
    }

    let make_scan = |count: bool| -> Result<FilteredGatedScan> {
        let (send, requests) = mpsc::unbounded_channel();
        let gates = Arc::new(Gates {
            requests: send,
            opened: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
        });
        let parquet = ParquetSource::new(batch.schema())
            .with_predicate(Arc::clone(&predicate))
            .with_pushdown_filters(true)
            .with_parquet_file_reader_factory(Arc::new(GatedFactory {
                inner: DefaultParquetFileReaderFactory::new(Arc::clone(&store)),
                gates: Arc::clone(&gates),
            }));
        let metrics = parquet.metrics().clone();
        let context = Arc::new(TaskContext::default());
        let url = ObjectStoreUrl::parse("memory://morsel-pushdown")?;
        context
            .runtime_env()
            .register_object_store(url.as_ref(), Arc::clone(&store));
        let config = FileScanConfigBuilder::new(url, Arc::new(parquet))
            .with_file_groups(vec![FileGroup::new(vec![file.clone()])])
            .with_projection_indices(Some(vec![1]))?
            .build();
        let files = config.file_groups[0].files().to_vec().into();
        let schema = config.projected_schema()?;
        let (sink, output_schema) = if count {
            let output_schema = Arc::new(arrow::datatypes::Schema::new(vec![
                arrow::datatypes::Field::new(
                    "n",
                    arrow::datatypes::DataType::Int64,
                    false,
                ),
            ]));
            (
                Sink::Count {
                    sink: CountSink::new(Arc::clone(&output_schema)),
                    result_operators: vec![],
                    post_sort: None,
                },
                output_schema,
            )
        } else {
            (Sink::Result, Arc::clone(&schema))
        };
        let plan = MorselExec::new(
            Pipeline {
                source: Source::Parquet(ParquetScan {
                    table: "filtered".into(),
                    schema,
                    config: Some(Box::new(config)),
                    files,
                    pushdown_filters: true,
                    bulk_scan_plan: None,
                    dynamic_join_filters: Vec::new(),
                    universal_shared_filter_ids: Vec::new(),
                    dynamic_topn_filter: None,
                    dynamic_frozen_group_filter: None,
                    metrics,
                }),
                operators: vec![],
                workers: NonZeroUsize::new(1).unwrap(),
                sink,
                sink_capacity: SINK_CAPACITY,
            },
            output_schema,
        );
        Ok(FilteredGatedScan {
            plan,
            context,
            requests,
            gates,
        })
    };

    // Part 1: verify exact I/O count (2 Phase-1 + 1 Phase-2 = 3; RG 1 skips Phase-2),
    // single claim/completion per row group, and measured I/O + ready bytes.
    {
        let FilteredGatedScan {
            plan,
            context,
            mut requests,
            gates,
        } = make_scan(false)?;
        let measurement = Arc::new(MorselMetrics::default());
        let mut run = Arc::clone(&plan.pipeline).start(
            Arc::clone(&context),
            plan.metrics.clone(),
            Some(RunMetrics::start(Arc::clone(&measurement))),
        );
        let (rows, io_count) = timeout(DEADLINE, async {
            let mut io_count = 0usize;
            let (rows, ()) = tokio::try_join!(
                async {
                    let mut out = Vec::new();
                    while let Some(batch) = run.next().await? {
                        let arr = batch
                            .column(0)
                            .as_any()
                            .downcast_ref::<Int32Array>()
                            .unwrap();
                        out.extend_from_slice(arr.values());
                    }
                    Ok::<_, datafusion_common::DataFusionError>(out)
                },
                async {
                    for _ in 0..3 {
                        let req = requests.recv().await.unwrap();
                        io_count += 1;
                        req.send(Ok(())).unwrap();
                    }
                    assert!(timeout(QUIET, requests.recv()).await.is_err());
                    Ok(())
                }
            )?;
            Ok::<_, datafusion_common::DataFusionError>((rows, io_count))
        })
        .await
        .expect("filtered scan did not finish")?;
        assert_eq!(rows, vec![100]);
        assert_eq!(io_count, 3);
        assert_eq!(gates.opened.load(Ordering::SeqCst), 1);
        let m = plan.metrics.clone_inner();
        assert_eq!(
            m.sum_by_name("parquet_morsels_claimed").unwrap().as_usize(),
            2
        );
        assert_eq!(m.sum_by_name("pushdown_rows_pruned").unwrap().as_usize(), 3);
        assert_eq!(
            m.sum_by_name("pushdown_rows_matched").unwrap().as_usize(),
            1
        );
        drop(run);
        let report = timeout(DEADLINE, async {
            loop {
                let mut reports = measurement.take_runs();
                if let Some(report) = reports.pop() {
                    return report;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("metrics were not finalized");
        assert_eq!(metric_total(&report, "morsels_claimed"), 2);
        assert_eq!(metric_total(&report, "morsels_completed"), 2);
        assert!(metric_total(&report, "morsel_pending_io") > 0);
        assert!(metric_total(&report, "morsel_decode_work") > 0);
        assert!(metric_total(&report, "morsel_peak_ready_compressed_bytes_estimate") > 0);
    }

    // Part 2: drop stream while Phase-2 I/O is pending on the I/O lane; verify cancellation.
    {
        let FilteredGatedScan {
            plan,
            context,
            mut requests,
            gates,
        } = make_scan(true)?;
        let mut run = Arc::clone(&plan.pipeline).start(
            Arc::clone(&context),
            plan.metrics.clone(),
            None,
        );
        // Request 1 is Phase-1 (gate) for RG 0; releasing it lets the worker run
        // RowFilter and submit Phase-2 (payload) back to the I/O lane (Request 2).
        let req1 = timeout(DEADLINE, requests.recv()).await.unwrap().unwrap();
        req1.send(Ok(())).unwrap();
        let mut req2 = timeout(DEADLINE, requests.recv()).await.unwrap().unwrap();
        assert!(timeout(QUIET, run.next()).await.is_err());
        drop(run);
        timeout(DEADLINE, req2.closed())
            .await
            .expect("pending Phase-2 I/O was not cancelled on drop");
        timeout(DEADLINE, async {
            while Arc::strong_count(&plan.pipeline) != 1
                || gates.active.load(Ordering::SeqCst) != 0
                || Arc::strong_count(&gates) != 2
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("tasks did not stop after cancellation");
        assert_eq!(
            plan.metrics
                .clone_inner()
                .sum_by_name("count_finalizations")
                .map_or(0, |v| v.as_usize()),
            0
        );
    }
    Ok(())
}

#[test]
fn extract_col_range_bound_canonicalizes_and_filters_ops() {
    use datafusion_common::ScalarValue;
    use datafusion_expr::Operator as ExprOperator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};

    let col_k: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let col_m: Arc<dyn PhysicalExpr> = Arc::new(Column::new("m", 1));
    let lit_10: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Int64(Some(10))));

    // Direct `k >= 10` and `k <= 10`
    let ge: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_k),
        ExprOperator::GtEq,
        Arc::clone(&lit_10),
    ));
    let le: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_k),
        ExprOperator::LtEq,
        Arc::clone(&lit_10),
    ));
    assert_eq!(
        extract_col_range_bound(&ge),
        Some((
            "k".to_owned(),
            ExprOperator::GtEq,
            ScalarValue::Int64(Some(10))
        ))
    );
    assert_eq!(
        extract_col_range_bound(&le),
        Some((
            "k".to_owned(),
            ExprOperator::LtEq,
            ScalarValue::Int64(Some(10))
        ))
    );

    // Reversed `10 <= k` -> `k >= 10` and `10 >= k` -> `k <= 10`
    let rev_ge: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&lit_10),
        ExprOperator::LtEq,
        Arc::clone(&col_k),
    ));
    let rev_le: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&lit_10),
        ExprOperator::GtEq,
        Arc::clone(&col_k),
    ));
    assert_eq!(
        extract_col_range_bound(&rev_ge),
        Some((
            "k".to_owned(),
            ExprOperator::GtEq,
            ScalarValue::Int64(Some(10))
        ))
    );
    assert_eq!(
        extract_col_range_bound(&rev_le),
        Some((
            "k".to_owned(),
            ExprOperator::LtEq,
            ScalarValue::Int64(Some(10))
        ))
    );

    // Non-GtEq/LtEq operators and col-to-col comparisons return None
    for op in [
        ExprOperator::Eq,
        ExprOperator::NotEq,
        ExprOperator::Lt,
        ExprOperator::Gt,
    ] {
        let e: Arc<dyn PhysicalExpr> =
            Arc::new(BinaryExpr::new(Arc::clone(&col_k), op, Arc::clone(&lit_10)));
        assert_eq!(extract_col_range_bound(&e), None);
    }
    let col_cmp: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_k),
        ExprOperator::GtEq,
        Arc::clone(&col_m),
    ));
    assert_eq!(extract_col_range_bound(&col_cmp), None);
}

#[test]
fn build_redundant_dynamic_range_skip_guards_static_and_bloom_invariants() {
    use super::super::hash_join::KeyKind;
    use super::super::join_filter::{JoinBloomFilterExpr, SplitBlockBloomFilter};
    use datafusion_common::{NullEquality, ScalarValue};
    use datafusion_expr::Operator as ExprOperator;
    use datafusion_physical_expr::expressions::{BinaryExpr, Column, Literal};

    let col_k: Arc<dyn PhysicalExpr> = Arc::new(Column::new("k", 0));
    let col_m: Arc<dyn PhysicalExpr> = Arc::new(Column::new("m", 1));
    let mk_bound = |col: &Arc<dyn PhysicalExpr>, op: ExprOperator, v: i64| {
        Arc::new(BinaryExpr::new(
            Arc::clone(col),
            op,
            Arc::new(Literal::new(ScalarValue::Int64(Some(v)))),
        )) as Arc<dyn PhysicalExpr>
    };
    let mk_rev_bound = |v: i64, op: ExprOperator, col: &Arc<dyn PhysicalExpr>| {
        Arc::new(BinaryExpr::new(
            Arc::new(Literal::new(ScalarValue::Int64(Some(v)))),
            op,
            Arc::clone(col),
        )) as Arc<dyn PhysicalExpr>
    };

    let bloom_filter = Arc::new(SplitBlockBloomFilter::with_blocks(64));
    let single_bloom: Arc<dyn PhysicalExpr> =
        Arc::new(JoinBloomFilterExpr::new_for_test(
            vec![Arc::clone(&col_k)],
            KeyKind::Int64,
            NullEquality::NullEqualsNothing,
            Arc::clone(&bloom_filter),
        ));
    let multi_bloom: Arc<dyn PhysicalExpr> = Arc::new(JoinBloomFilterExpr::new_for_test(
        vec![Arc::clone(&col_k), Arc::clone(&col_m)],
        KeyKind::Int64Pair,
        NullEquality::NullEqualsNothing,
        Arc::clone(&bloom_filter),
    ));
    let null_eq_bloom: Arc<dyn PhysicalExpr> =
        Arc::new(JoinBloomFilterExpr::new_for_test(
            vec![Arc::clone(&col_k)],
            KeyKind::Int64,
            NullEquality::NullEqualsNull,
            Arc::clone(&bloom_filter),
        ));

    let dyn_lo = mk_bound(&col_k, ExprOperator::GtEq, 10);
    let dyn_hi = mk_bound(&col_k, ExprOperator::LtEq, 100);
    let dyn_other_col = mk_bound(&col_m, ExprOperator::GtEq, 1);

    // 1. Without a single-column NullEqualsNothing Bloom -> returns None.
    assert!(
        build_redundant_dynamic_range_skip(
            &[Arc::clone(&dyn_lo), Arc::clone(&dyn_hi)],
            &[],
        )
        .is_none()
    );
    assert!(
        build_redundant_dynamic_range_skip(
            &[
                Arc::clone(&dyn_lo),
                Arc::clone(&dyn_hi),
                Arc::clone(&multi_bloom),
            ],
            &[],
        )
        .is_none()
    );
    assert!(
        build_redundant_dynamic_range_skip(
            &[
                Arc::clone(&dyn_lo),
                Arc::clone(&dyn_hi),
                Arc::clone(&null_eq_bloom),
            ],
            &[],
        )
        .is_none()
    );

    // 2. With single-column NullEqualsNothing Bloom + static `10 <= k` (reversed
    //    literal form matching dynamic min) and static `k <= 50`:
    //    - Dynamic `k <= 100` (and reversed `100 >= k`) IS skipped.
    //    - Static `10 <= k` AND dynamic `k >= 10` are NOT skipped (static protects it).
    //    - Static `k <= 50`, unrelated col `m >= 1`, and Bloom expr are NOT skipped.
    let static_rev_lo = mk_rev_bound(10, ExprOperator::LtEq, &col_k);
    let static_hi = mk_bound(&col_k, ExprOperator::LtEq, 50);
    let skip = build_redundant_dynamic_range_skip(
        &[
            Arc::clone(&dyn_lo),
            Arc::clone(&dyn_hi),
            Arc::clone(&dyn_other_col),
            Arc::clone(&single_bloom),
        ],
        &[Arc::clone(&static_rev_lo), Arc::clone(&static_hi)],
    )
    .expect("expected skip predicate for dynamic hi");

    assert!(skip(&dyn_hi), "redundant dynamic k <= 100 should skip");
    assert!(
        skip(&mk_rev_bound(100, ExprOperator::GtEq, &col_k)),
        "reversed redundant dynamic 100 >= k should skip"
    );
    assert!(
        !skip(&static_rev_lo),
        "static reversed bound 10 <= k must never be skipped"
    );
    assert!(
        !skip(&dyn_lo),
        "bound matching static 10 <= k must never be skipped"
    );
    assert!(
        !skip(&static_hi),
        "static bound k <= 50 must never be skipped"
    );
    assert!(
        !skip(&dyn_other_col),
        "bound on non-Bloom column m must never be skipped"
    );
    assert!(
        !skip(&single_bloom),
        "Bloom expression itself must never be skipped"
    );

    // 3. When all dynamic bounds on the Bloom column match static bounds -> None.
    let static_rev_hi = mk_rev_bound(100, ExprOperator::GtEq, &col_k);
    assert!(
        build_redundant_dynamic_range_skip(
            &[
                Arc::clone(&dyn_lo),
                Arc::clone(&dyn_hi),
                Arc::clone(&single_bloom),
            ],
            &[Arc::clone(&static_rev_lo), Arc::clone(&static_rev_hi)],
        )
        .is_none()
    );
}

#[test]
fn is_small_single_file_build_requires_known_bounded_row_count() {
    use arrow::datatypes::{Field, Schema};
    use datafusion_common::Statistics;
    use datafusion_common::stats::Precision;

    let schema = Arc::new(Schema::new(vec![Field::new(
        "id",
        arrow::datatypes::DataType::Int64,
        false,
    )]));
    let url = ObjectStoreUrl::parse("memory://small-build").unwrap();
    let mk_scan = |num_files: usize, file_bytes: u64, num_rows: Precision<usize>| {
        let files: Vec<PartitionedFile> = (0..num_files)
            .map(|i| PartitionedFile::new(format!("f{i}.parquet"), file_bytes))
            .collect();
        let parquet = ParquetSource::new(Arc::clone(&schema));
        let mut stats = Statistics::new_unknown(&schema);
        stats.num_rows = num_rows;
        let config = FileScanConfigBuilder::new(url.clone(), Arc::new(parquet))
            .with_file_groups(vec![FileGroup::new(files.clone())])
            .with_statistics(stats)
            .build();
        ParquetScan {
            table: "t".into(),
            schema: Arc::clone(&schema),
            config: Some(Box::new(config)),
            files: files.into(),
            pushdown_filters: false,
            bulk_scan_plan: None,
            dynamic_join_filters: Vec::new(),
            universal_shared_filter_ids: Vec::new(),
            dynamic_topn_filter: None,
            dynamic_frozen_group_filter: None,
            metrics: ExecutionPlanMetricsSet::new(),
        }
    };

    let workers = NonZeroUsize::new(8).unwrap();

    // Missing row stats (e.g. collect_statistics = false) must NOT be treated
    // as a small 1-worker build.
    let absent = mk_scan(1, 1024, Precision::Absent);
    assert!(!absent.is_small_single_file_build());
    assert_eq!(absent.effective_build_workers(workers), workers);

    // Known row count <= 131,072 and <= 8 MiB single file -> small build (1 worker).
    let small_exact = mk_scan(1, 2 * 1024 * 1024, Precision::Exact(50_000));
    assert!(small_exact.is_small_single_file_build());
    assert_eq!(
        small_exact.effective_build_workers(workers),
        NonZeroUsize::MIN
    );

    let small_inexact = mk_scan(1, 2 * 1024 * 1024, Precision::Inexact(131_072));
    assert!(small_inexact.is_small_single_file_build());

    // Over row limit, over size limit, or multi-file -> not a small single-file build.
    assert!(
        !mk_scan(1, 2 * 1024 * 1024, Precision::Exact(131_073))
            .is_small_single_file_build()
    );
    assert!(
        !mk_scan(1, 9 * 1024 * 1024, Precision::Exact(50_000))
            .is_small_single_file_build()
    );
    assert!(!mk_scan(2, 1024, Precision::Exact(50_000)).is_small_single_file_build());
}

#[test]
fn validate_dag_rejects_external_dynamic_join_filter_on_shared_stage() {
    use crate::morsel::dag::{StageId, StageSource, StageSpec, validate_dag};
    use crate::morsel::planner::EstimatedCardinality;

    let schema = Arc::new(arrow::datatypes::Schema::new(vec![
        arrow::datatypes::Field::new("k", arrow::datatypes::DataType::Int64, false),
    ]));
    // Simulate a downstream consumer's dynamic join filter (filter_id=42)
    // illegally leaking onto a 2-consumer shared stage.
    let pq_scan = ParquetScan {
        table: "fact".into(),
        schema: Arc::clone(&schema),
        config: None,
        files: Arc::from([]),
        pushdown_filters: true,
        bulk_scan_plan: None,
        dynamic_join_filters: vec![JoinFilterBinding {
            filter_id: 42,
            probe_key_exprs: vec![Some(Arc::new(Column::new("k", 0)))],
            all_keys_bound: true,
        }],
        universal_shared_filter_ids: Vec::new(),
        dynamic_topn_filter: None,
        dynamic_frozen_group_filter: None,
        metrics: ExecutionPlanMetricsSet::new(),
    };

    let est = EstimatedCardinality::exact(10, 80);
    let shared_stage = StageSpec {
        id: StageId(0),
        label: "cse_0".into(),
        pipeline: Arc::new(Pipeline {
            source: Source::Parquet(pq_scan),
            operators: vec![],
            workers: NonZeroUsize::new(2).unwrap(),
            sink: Sink::Result,
            sink_capacity: 2,
        }),
        output_schema: Arc::clone(&schema),
        estimate: est,
        col_domains: vec![None],
        is_heuristic_estimate: false,
        dependencies: vec![],
        spill_budget_bytes: None,
    };
    let consumer_stage = StageSpec {
        id: StageId(1),
        label: "consumer_1".into(),
        pipeline: Arc::new(Pipeline {
            source: Source::Stage(StageSource {
                stage_id: StageId(0),
                schema: Arc::clone(&schema),
                ordered: false,
            }),
            operators: vec![],
            workers: NonZeroUsize::new(2).unwrap(),
            sink: Sink::Result,
            sink_capacity: 2,
        }),
        output_schema: Arc::clone(&schema),
        estimate: est,
        col_domains: vec![None],
        is_heuristic_estimate: false,
        dependencies: vec![StageId(0)],
        spill_budget_bytes: None,
    };
    let root = Pipeline {
        source: Source::Stage(StageSource {
            stage_id: StageId(0),
            schema: Arc::clone(&schema),
            ordered: false,
        }),
        operators: vec![],
        workers: NonZeroUsize::new(2).unwrap(),
        sink: Sink::Result,
        sink_capacity: 2,
    };

    let err = validate_dag(&[shared_stage, consumer_stage], None, &root).unwrap_err();
    assert!(
        err.to_string()
            .contains("must not receive external dynamic join filter 42"),
        "expected external dynamic filter rejection on shared stage, got: {err}"
    );
}
