// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use super::*;

use std::sync::Weak;
use std::time::Duration;

use arrow::array::Int32Array;
use arrow::datatypes::{Field, FieldRef, Schema};
use datafusion_common::cast::{as_int32_array, as_int64_array};
use datafusion_common::{ScalarValue, exec_err};
use datafusion_expr::logical_plan::{Filter, TableScanBuilder};
use datafusion_expr::{ColumnarValue, Volatility, create_udf, lit};
use datafusion_physical_expr::ScalarFunctionExpr;
use datafusion_physical_expr::expressions::{Column, Literal};
use rstest::rstest;
use tokio::sync::Semaphore;
use tokio::task::Id;
use tokio::time::timeout;

use crate::datasource::provider_as_source;
use crate::execution::SessionStateBuilder;
use datafusion_execution::memory_pool::{GreedyMemoryPool, MemoryPool};
use datafusion_execution::runtime_env::RuntimeEnvBuilder;

const INPUT_BATCHES: usize = 4 * BATCHES_PER_MORSEL + 1;
const WORKERS: usize = 2;
const DEADLINE: Duration = Duration::from_secs(10);
type Observations = mpsc::UnboundedReceiver<(i32, Option<Id>)>;

fn task_with_batch_size(size: usize) -> Arc<TaskContext> {
    let config = crate::prelude::SessionConfig::new().with_batch_size(size);
    Arc::new(TaskContext::default().with_session_config(config))
}

fn observed_pipeline(fail_on: Option<usize>) -> Result<(Pipeline, Observations)> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let batches = (0..INPUT_BATCHES)
        .map(|i| {
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![Arc::new(Int32Array::from(vec![i as i32]))],
            )
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (observed, observations) = mpsc::unbounded_channel();
    let evaluated = AtomicUsize::new(0);
    let observe = create_udf(
        "observe",
        vec![DataType::Int32],
        DataType::Boolean,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(ids) = &args[0] else {
                unreachable!()
            };
            let id = as_int32_array(ids.as_ref())?.value(0);
            let count = evaluated.fetch_add(1, Ordering::Relaxed) + 1;
            observed.send((id, tokio::task::try_id())).unwrap();
            if fail_on == Some(count) {
                return exec_err!("test morsel failure");
            }
            Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
        }),
    );
    let predicate = ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new("id", 0))],
        &schema,
        Arc::default(),
    )?;
    Ok((
        Pipeline {
            source: Source::Memory(MemorySource {
                table: "test".to_owned(),
                batches,
                projection: None,
                schema,
            }),
            operators: vec![Operator::Filter {
                predicate: Arc::new(predicate),
                projection: None,
            }],
            workers: NonZeroUsize::new(WORKERS).unwrap(),
            sink: Sink::Result,
            sink_capacity: result_capacity(NonZeroUsize::new(WORKERS).unwrap()),
        },
        observations,
    ))
}

fn observed_plan(fail_on: Option<usize>) -> Result<(MorselExec, Observations)> {
    let (pipeline, observations) = observed_pipeline(fail_on)?;
    let schema = Arc::clone(pipeline.source.schema());
    Ok((MorselExec::new(pipeline, schema), observations))
}

fn inline_plan(fail_on: Option<usize>) -> Result<(MorselExec, Observations)> {
    let (mut pipeline, observations) = observed_pipeline(fail_on)?;
    pipeline.workers = NonZeroUsize::MIN;
    let schema = Arc::clone(pipeline.source.schema());
    Ok((MorselExec::new(pipeline, schema), observations))
}

#[derive(Debug)]
pub(super) struct FinalizeGate {
    entered: mpsc::UnboundedSender<()>,
    resume: Arc<Semaphore>,
}

impl FinalizeGate {
    pub(super) async fn wait(&self) {
        self.entered.send(()).unwrap();
        self.resume.acquire().await.unwrap().forget();
    }
}

struct ObservedCount {
    plan: MorselExec,
    scans: Observations,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    results: mpsc::UnboundedReceiver<i64>,
}

fn observed_count(fail_on: Option<usize>) -> Result<ObservedCount> {
    let (mut pipeline, scans) = observed_pipeline(fail_on)?;
    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::Int64,
        false,
    )]));
    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    let mut sink = CountSink::new(Arc::clone(&schema));
    sink.finalize_gate = Some(FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    });
    let (started, results) = mpsc::unbounded_channel();
    let observe = create_udf(
        "observe_count",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(count) = &args[0] else {
                unreachable!()
            };
            started.send(as_int64_array(count)?.value(0)).unwrap();
            Ok(args[0].clone())
        }),
    );
    let expr = ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new("count", 0))],
        &schema,
        Arc::default(),
    )?;
    let projector = ProjectionExprs::new([ProjectionExpr::new(Arc::new(expr), "count")])
        .make_projector(&schema)?;
    let output_schema = Arc::clone(projector.output_schema());
    pipeline.sink = Sink::Count {
        sink,
        result_operators: vec![Operator::Projection(projector)],
        post_sort: None,
    };
    Ok(ObservedCount {
        plan: MorselExec::new(pipeline, output_schema),
        scans,
        finalizing,
        resume,
        results,
    })
}

async fn observe_n(observations: &mut Observations, n: usize) -> Vec<(i32, Option<Id>)> {
    timeout(DEADLINE, async {
        let mut seen = Vec::new();
        for _ in 0..n {
            seen.push(observations.recv().await.unwrap());
        }
        seen
    })
    .await
    .expect("workers did not evaluate the expected number of batches")
}

async fn assert_workers_stopped(pipeline: &Weak<Pipeline>) {
    timeout(DEADLINE, async {
        while pipeline.strong_count() != 0 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("pipeline still held by worker tasks");
}

#[test]
fn execute_does_not_need_a_runtime_before_poll() -> Result<()> {
    let (plan, mut observations) = observed_plan(None)?;
    let stream = plan.execute(0, Arc::default())?;
    drop(plan);
    assert!(matches!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    ));
    drop(stream);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn single_worker_stream_is_lazy_and_does_not_run_ahead() -> Result<()> {
    let (plan, mut observations) = inline_plan(None)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, task_with_batch_size(1))?;
    drop(plan);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    );

    let std::task::Poll::Ready(Some(batch)) = futures::poll!(stream.next()) else {
        panic!("the consumer's first poll should produce an in-memory batch inline");
    };
    assert_eq!(as_int32_array(batch?.column(0))?.values().as_ref(), &[0]);
    assert_eq!(observations.try_recv().unwrap().0, 0);
    tokio::task::yield_now().await;
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    );
    drop(stream);
    assert_eq!(pipeline.strong_count(), 0);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn detailed_metrics_are_opt_in_and_isolated_on_reused_plans() -> Result<()> {
    let (plan, _scans) = inline_plan(None)?;
    let collector = Arc::new(MorselMetrics::default());
    let cfg = crate::prelude::SessionConfig::new()
        .with_batch_size(1)
        .with_extension(Arc::clone(&collector));
    let ctx = Arc::new(TaskContext::default().with_session_config(cfg));

    let mut cancelled = plan.execute(0, Arc::clone(&ctx))?;
    let mut complete = plan.execute(0, Arc::clone(&ctx))?;
    let never_polled = plan.execute(0, ctx)?;
    drop(never_polled);
    assert!(collector.take_runs().is_empty());
    assert_eq!(cancelled.next().await.unwrap()?.num_rows(), 1);
    assert_eq!(complete.next().await.unwrap()?.num_rows(), 1);
    drop(cancelled);
    let cancelled = collector.take_runs();
    assert_eq!(cancelled.len(), 1);
    let value = |report: &MetricsSet, name| {
        report
            .iter()
            .find(|m| m.value().name() == name)
            .unwrap()
            .value()
            .as_usize()
    };
    assert_eq!(value(&cancelled[0], "morsels_claimed"), 1);
    assert_eq!(value(&cancelled[0], "morsels_completed"), 0);
    assert_eq!(value(&cancelled[0], "morsel_peak_output_depth"), 0);
    assert_eq!(value(&cancelled[0], "morsel_output_wait"), 0);

    let mut rows = 1;
    while let Some(batch) = complete.next().await {
        rows += batch?.num_rows();
    }
    assert_eq!(rows, INPUT_BATCHES);
    let complete = collector.take_runs();
    assert_eq!(complete.len(), 1);
    let expected = INPUT_BATCHES.div_ceil(BATCHES_PER_MORSEL);
    assert_eq!(value(&complete[0], "morsels_claimed"), expected);
    assert_eq!(value(&complete[0], "morsels_completed"), expected);
    assert_eq!(value(&complete[0], "morsel_ready_wait"), 0);
    assert_eq!(value(&complete[0], "morsel_output_wait"), 0);
    assert_eq!(value(&complete[0], "morsel_decode_work"), 0);
    assert!(value(&complete[0], "morsel_process_work") > 0);

    let mut disabled = plan.execute(0, Arc::default())?;
    while let Some(batch) = disabled.next().await {
        batch?;
    }
    assert!(collector.take_runs().is_empty());
    assert!(
        plan.metrics()
            .unwrap()
            .sum_by_name("morsels_claimed")
            .is_none()
    );
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn concurrent_worker_runs_report_separate_queue_and_work_totals() -> Result<()> {
    use datafusion_physical_plan::common::collect;

    let (plan, _scans) = observed_plan(None)?;
    let collector = Arc::new(MorselMetrics::default());
    let cfg = crate::prelude::SessionConfig::new()
        .with_batch_size(2)
        .with_extension(Arc::clone(&collector));
    let ctx = Arc::new(TaskContext::default().with_session_config(cfg));
    let first = plan.execute(0, Arc::clone(&ctx))?;
    let second = plan.execute(0, ctx)?;
    let (first, second) = timeout(DEADLINE, async {
        tokio::try_join!(collect(first), collect(second))
    })
    .await
    .expect("concurrent runs did not finish")?;
    for batches in [first, second] {
        assert_eq!(
            batches.iter().map(RecordBatch::num_rows).sum::<usize>(),
            INPUT_BATCHES
        );
    }
    let reports = collector.take_runs();
    assert_eq!(reports.len(), 2);
    for report in reports {
        let metric = |name| report.sum_by_name(name).unwrap().as_usize();
        let expected = INPUT_BATCHES.div_ceil(BATCHES_PER_MORSEL);
        assert_eq!(metric("morsels_claimed"), expected);
        assert_eq!(metric("morsels_completed"), expected);
        assert!(
            (1..=plan.pipeline.sink_capacity)
                .contains(&metric("morsel_peak_output_depth"))
        );
    }
    Ok(())
}

#[tokio::test]
async fn single_worker_stream_allows_other_query_progress() -> Result<()> {
    // Exercise both repeated Ready polls and an all-rejected scan whose first
    // call to next() would otherwise consume the whole input.
    for reject_all in [false, true] {
        let (mut long, mut scans) = observed_pipeline(None)?;
        long.workers = NonZeroUsize::MIN;
        if reject_all {
            long.operators.push(Operator::Filter {
                predicate: Arc::new(Literal::new(ScalarValue::Boolean(Some(false)))),
                projection: None,
            });
        }
        let schema = Arc::clone(long.source.schema());
        let long = MorselExec::new(long, schema);
        let (short, _scans) = inline_plan(None)?;
        let mut long_stream =
            long.execute(0, task_with_batch_size(2 * BATCHES_PER_MORSEL))?;
        let mut short_stream = short.execute(0, task_with_batch_size(1))?;
        let (long_result, short_result) = timeout(DEADLINE, async {
            tokio::join!(
                biased;
                async {
                    let mut rows = 0;
                    while let Some(batch) = long_stream.next().await {
                        rows += batch?.num_rows();
                    }
                    Ok::<_, datafusion_common::DataFusionError>(rows)
                },
                async {
                    let batch = short_stream.next().await.unwrap()?;
                    let scanned = std::iter::from_fn(|| scans.try_recv().ok()).count();
                    assert_eq!(scanned, BATCHES_PER_MORSEL);
                    Ok::<_, datafusion_common::DataFusionError>(batch)
                },
            )
        })
        .await
        .expect("queries did not make progress");
        assert_eq!(long_result?, if reject_all { 0 } else { INPUT_BATCHES });
        assert_eq!(short_result?.num_rows(), 1);
    }
    Ok(())
}

#[rstest]
#[case::unmeasured(false)]
#[case::measured(true)]
#[tokio::test]
async fn single_worker_stream_error_terminates_without_reading_more_input(
    #[case] measure: bool,
) -> Result<()> {
    let (plan, mut observations) = inline_plan(Some(2))?;
    let collector = Arc::new(MorselMetrics::default());
    let ctx = if measure {
        let cfg = crate::prelude::SessionConfig::new()
            .with_batch_size(1)
            .with_extension(Arc::clone(&collector));
        Arc::new(TaskContext::default().with_session_config(cfg))
    } else {
        task_with_batch_size(1)
    };
    let mut stream = plan.execute(0, ctx)?;
    assert_eq!(stream.next().await.unwrap()?.num_rows(), 1);
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("test morsel failure"), "{error}");
    assert!(stream.next().await.is_none());
    assert_eq!(observations.try_recv().unwrap().0, 0);
    assert_eq!(observations.try_recv().unwrap().0, 1);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    );
    let reports = collector.take_runs();
    assert_eq!(reports.len(), usize::from(measure));
    if let [report] = reports.as_slice() {
        let count = |name| report.sum_by_name(name).unwrap().as_usize();
        assert_eq!(count("morsels_claimed"), 1);
        assert_eq!(count("morsels_completed"), 0);
    }
    Ok(())
}

#[test]
fn result_channel_capacity_is_capped() {
    assert_eq!(result_capacity(NonZeroUsize::MIN), 2);
    assert_eq!(result_capacity(NonZeroUsize::new(8).unwrap()), 16);
    assert_eq!(result_capacity(NonZeroUsize::MAX), MAX_RESULT_CAPACITY);
}

#[test]
fn large_filtered_batch_bypasses_the_coalescer() -> Result<()> {
    let batch = RecordBatch::try_from_iter([(
        "id",
        Arc::new(Int32Array::from_iter_values(0..6)) as _,
    )])?;
    let operators = [Operator::Filter {
        predicate: Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
        projection: None,
    }];
    let mut buffer = ResultBuffer::new(&operators, 10, false);
    buffer.push_from(&operators, 0, batch.clone())?;
    let output = buffer.next(&operators, false)?.unwrap();
    assert!(Arc::ptr_eq(batch.column(0), output.column(0)));
    assert!(buffer.next(&operators, true)?.is_none());
    Ok(())
}

#[tokio::test]
async fn dropping_inline_stream_discards_partial_batch() -> Result<()> {
    let (plan, mut observations) = inline_plan(None)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, task_with_batch_size(2 * BATCHES_PER_MORSEL))?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    observe_n(&mut observations, BATCHES_PER_MORSEL).await;
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    );
    drop(stream);
    assert_eq!(pipeline.strong_count(), 0);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn workers_coalesce_disjoint_ranges_and_backpressure_bounds_the_queue() -> Result<()>
{
    let (plan, mut observations) = observed_plan(None)?;
    let target = 2;
    let capacity = plan.pipeline.sink_capacity;
    let mut run =
        plan.pipeline
            .start(task_with_batch_size(target), plan.metrics.clone(), None);
    // Each output consumes two single-row inputs. Without consumption, workers
    // fill the channel and then each park at their next send, without reading ahead.
    let mut seen = observe_n(&mut observations, (capacity + WORKERS) * target).await;
    assert_eq!(run.rx.len(), capacity);
    assert_eq!(run.rx.capacity(), 0);
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Empty)
    );

    let mut output = Vec::new();
    timeout(DEADLINE, async {
        while let Some(batch) = run.next().await? {
            output.push(as_int32_array(batch.column(0))?.values().to_vec());
        }
        Ok::<_, datafusion_common::DataFusionError>(())
    })
    .await
    .expect("pipeline did not drain")?;
    assert_eq!(output.len(), INPUT_BATCHES.div_ceil(target));
    assert!(
        output[..output.len() - 1]
            .iter()
            .all(|ids| ids.len() == target)
    );
    assert_eq!(output.last().unwrap().len(), 1);
    let mut rows: Vec<_> = output.iter().flatten().copied().collect();
    rows.sort_unstable();
    assert_eq!(rows, (0..INPUT_BATCHES as i32).collect::<Vec<_>>());

    while let Ok(claim) = observations.try_recv() {
        seen.push(claim);
    }
    seen.sort_unstable_by_key(|&(id, _)| id);
    assert_eq!(
        seen.iter().map(|&(id, _)| id).collect::<Vec<_>>(),
        (0..INPUT_BATCHES as i32).collect::<Vec<_>>()
    );
    assert_ne!(seen[0].1, seen[BATCHES_PER_MORSEL].1);
    for range in seen.chunks(BATCHES_PER_MORSEL) {
        assert!(range.iter().all(|&(_, worker)| worker == range[0].1));
    }
    for batch in output {
        assert!(
            batch
                .iter()
                .all(|&id| seen[id as usize].1 == seen[batch[0] as usize].1)
        );
    }
    Ok(())
}

#[tokio::test]
async fn dropping_stream_cancels_workers_parked_on_the_full_sink() -> Result<()> {
    let (plan, mut observations) = observed_plan(None)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let capacity = plan.pipeline.sink_capacity;
    let mut stream = plan.execute(0, task_with_batch_size(2))?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    observe_n(&mut observations, (capacity + WORKERS) * 2).await;
    drop(stream);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn worker_error_cancels_peers_without_polling_the_full_sink() -> Result<()> {
    let workers = NonZeroUsize::new(WORKERS).unwrap();
    let fail_on = (result_capacity(workers) + WORKERS) * 2;
    let (plan, mut observations) = observed_plan(Some(fail_on))?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, task_with_batch_size(2))?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    observe_n(&mut observations, fail_on).await;
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        observations.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("test morsel failure"), "{error}");
    assert!(stream.next().await.is_none());
    Ok(())
}

#[tokio::test]
async fn worker_error_discards_other_workers_eof_tails() -> Result<()> {
    let (mut pipeline, mut observations) = observed_pipeline(None)?;
    let schema = Arc::clone(pipeline.source.schema());
    let projected = Arc::new(AtomicUsize::new(0));
    let observe = create_udf(
        "observe_eof_tail",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Volatile,
        Arc::new({
            let projected = Arc::clone(&projected);
            move |args| {
                let ColumnarValue::Array(ids) = &args[0] else {
                    unreachable!()
                };
                assert!(ids.len() >= BATCHES_PER_MORSEL);
                if projected.fetch_add(1, Ordering::Relaxed) > 0 {
                    return exec_err!("test EOF projection failure");
                }
                Ok(args[0].clone())
            }
        }),
    );
    let expr = ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new("id", 0))],
        &schema,
        Arc::default(),
    )?;
    let projector = ProjectionExprs::new([ProjectionExpr::new(Arc::new(expr), "id")])
        .make_projector(&schema)?;
    pipeline.operators.push(Operator::Projection(projector));
    let pipeline = Arc::new(pipeline);
    let weak = Arc::downgrade(&pipeline);
    // Every worker has fewer rows than this target, so projection runs only at EOF.
    let mut run = pipeline.start(
        task_with_batch_size(2 * INPUT_BATCHES),
        Default::default(),
        None,
    );
    observe_n(&mut observations, INPUT_BATCHES).await;
    assert_workers_stopped(&weak).await;
    assert_eq!(projected.load(Ordering::Relaxed), WORKERS);
    assert!(
        run.rx.is_empty(),
        "an EOF tail was queued despite a worker error"
    );
    let error = run.next().await.unwrap_err().to_string();
    assert!(error.contains("test EOF projection failure"), "{error}");
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn memory_count_mask_is_selected_for_lowered_sql() -> Result<()> {
    let ctx = crate::prelude::SessionContext::new();
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([(
            "id",
            Arc::new(Int32Array::from(vec![1, -1])) as _,
        )])?,
    )?;
    let logical = ctx
        .sql("SELECT COUNT(*) FROM t WHERE id > 0")
        .await?
        .into_optimized_plan()?;
    let planner = MorselQueryPlanner::new(NonZeroUsize::MIN);
    let Lowering::Native(mut plan) = planner.try_lower(&logical, &ctx.state()).await?
    else {
        panic!("expected native count plan for {logical:?}");
    };
    let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
    assert!(matches!(pipeline.sink, Sink::Count { .. }));
    let [Operator::Filter { .. }, Operator::Projection(projector)] =
        pipeline.operators.as_slice()
    else {
        panic!(
            "expected Filter followed by Projection: {:?}",
            pipeline.operators
        );
    };
    assert!(projector.projection().as_ref().is_empty());
    assert!(pipeline.memory_count_filter().is_some());

    pipeline.operators.insert(
        1,
        Operator::Filter {
            predicate: Arc::new(Literal::new(ScalarValue::Boolean(Some(false)))),
            projection: None,
        },
    );
    assert!(pipeline.memory_count_filter().is_none());
    Ok(())
}

// ScalarFunctionExpr rejects the wrong length before the runtime sees the mask.
#[derive(Debug, PartialEq, Eq, Hash)]
struct OversizedMask;

impl fmt::Display for OversizedMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "OversizedMask")
    }
}

impl PhysicalExpr for OversizedMask {
    fn fmt_sql(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }

    fn return_field(&self, _schema: &Schema) -> Result<FieldRef> {
        Ok(Arc::new(Field::new("mask", DataType::Boolean, false)))
    }

    fn evaluate(&self, batch: &RecordBatch) -> Result<ColumnarValue> {
        Ok(ColumnarValue::Array(Arc::new(BooleanArray::from(vec![
            true;
            batch.num_rows() + 1
        ]))))
    }

    fn children(&self) -> Vec<&Arc<dyn PhysicalExpr>> {
        vec![]
    }

    fn with_new_children(
        self: Arc<Self>,
        children: Vec<Arc<dyn PhysicalExpr>>,
    ) -> Result<Arc<dyn PhysicalExpr>> {
        assert!(children.is_empty());
        Ok(self)
    }
}

fn oversized_mask_pipeline(projection: Option<Vec<usize>>) -> Result<Pipeline> {
    let (mut pipeline, _observations) = observed_pipeline(None)?;
    pipeline.workers = NonZeroUsize::MIN;
    pipeline.operators = vec![Operator::Filter {
        predicate: Arc::new(OversizedMask),
        projection,
    }];
    Ok(pipeline)
}

async fn assert_oversized_mask_error(
    pipeline: Pipeline,
    schema: SchemaRef,
) -> Result<()> {
    let plan = MorselExec::new(pipeline, schema);
    let mut stream = plan.execute(0, Arc::default())?;
    let error = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(
        error.to_string().contains(
            "Filter predicate of length 2 is larger than target array of length 1"
        ),
        "{error}"
    );
    assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
    Ok(())
}

#[tokio::test]
async fn projected_filter_rejects_oversized_physical_mask() -> Result<()> {
    let mut pipeline = oversized_mask_pipeline(Some(vec![]))?;
    let projector = ProjectionExprs::new([ProjectionExpr::new(
        Arc::new(Literal::new(ScalarValue::Int32(Some(42)))),
        "constant",
    )])
    .make_projector(&Schema::empty())?;
    let schema = Arc::clone(projector.output_schema());
    pipeline.operators.push(Operator::Projection(projector));
    assert_oversized_mask_error(pipeline, schema).await
}

#[tokio::test]
async fn count_mask_rejects_oversized_physical_mask() -> Result<()> {
    let mut pipeline = oversized_mask_pipeline(None)?;
    assert!(pipeline.memory_count_filter().is_some());
    let schema = Arc::new(Schema::new(vec![Field::new(
        "count",
        DataType::Int64,
        false,
    )]));
    pipeline.sink = Sink::Count {
        sink: CountSink::new(Arc::clone(&schema)),
        result_operators: vec![],
        post_sort: None,
    };
    assert_oversized_mask_error(pipeline, schema).await
}

#[tokio::test]
async fn count_result_waits_for_finalization_after_all_workers_finish() -> Result<()> {
    let ObservedCount {
        plan,
        mut scans,
        mut finalizing,
        resume,
        mut results,
    } = observed_count(None)?;
    let mut stream = plan.execute(0, Arc::default())?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    let seen = observe_n(&mut scans, INPUT_BATCHES).await;
    assert!(seen.iter().any(|&(_, worker)| worker != seen[0].1));
    assert_eq!(results.try_recv(), Err(mpsc::error::TryRecvError::Empty));
    assert!(futures::poll!(stream.next()).is_pending());

    resume.add_permits(1);
    let batch = timeout(DEADLINE, stream.next()).await.unwrap().unwrap()?;
    assert_eq!(
        as_int64_array(batch.column(0))?.values().as_ref(),
        &[INPUT_BATCHES as i64]
    );
    assert_eq!(results.try_recv(), Ok(INPUT_BATCHES as i64));
    assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn dropping_count_before_finalization_never_starts_result() -> Result<()> {
    let ObservedCount {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_count(None)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, Arc::default())?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    drop(stream);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn count_worker_error_skips_finalization_and_result() -> Result<()> {
    let ObservedCount {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_count(Some(3))?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, Arc::default())?;
    drop(plan);
    let error = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(error.to_string().contains("test morsel failure"), "{error}");
    assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn admitted_plan_reports_lowering_errors() -> Result<()> {
    let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
    let table = Arc::new(MemTable::try_new(schema, vec![vec![]])?);
    let scan = TableScanBuilder::new("items", provider_as_source(table)).build()?;
    let mut filter = Filter::try_new(lit(true), Arc::new(LogicalPlan::TableScan(scan)))?;
    filter.predicate = lit(42);
    let planner = MorselQueryPlanner::new(NonZeroUsize::MIN);
    let mut state = SessionStateBuilder::new_with_default_features().build();
    for mode in [MorselMode::Off, MorselMode::Prefer, MorselMode::Required] {
        state.config_mut().options_mut().execution.morsel_mode = mode;
        let planner: &dyn QueryPlanner = if mode == MorselMode::Off {
            &planner
        } else {
            state.query_planner().as_ref()
        };
        let error = planner
            .create_physical_plan(&LogicalPlan::Filter(filter.clone()), &state)
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("Morsel filter predicate must return Boolean"),
            "{error}"
        );
    }
    Ok(())
}

struct ObservedGroupCount {
    plan: MorselExec,
    scans: Observations,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    results: mpsc::UnboundedReceiver<usize>,
}

fn task_with_pool_and_batch_size(
    pool: Arc<dyn MemoryPool>,
    batch_size: usize,
) -> Result<Arc<TaskContext>> {
    let runtime = RuntimeEnvBuilder::new()
        .with_memory_pool(pool)
        .build_arc()?;
    let config = crate::prelude::SessionConfig::new().with_batch_size(batch_size);
    Ok(Arc::new(
        TaskContext::default()
            .with_session_config(config)
            .with_runtime(runtime),
    ))
}

fn observed_group_count(fail_on: Option<usize>) -> Result<ObservedGroupCount> {
    let (mut pipeline, scans) = observed_pipeline(fail_on)?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("count", DataType::Int64, false),
    ]));
    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    let mut sink =
        GroupCountSink::new(Arc::clone(&schema), 0, IntKeyType::Int32, "id".into());
    sink.finalize_gate = Some(FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    });
    let (started, results) = mpsc::unbounded_channel();
    let observe = create_udf(
        "observe_group_count",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(counts) = &args[0] else {
                unreachable!()
            };
            started.send(counts.len()).unwrap();
            Ok(args[0].clone())
        }),
    );
    let expr = ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new("count", 1))],
        &schema,
        Arc::default(),
    )?;
    let projector = ProjectionExprs::new([
        ProjectionExpr::new(Arc::new(Column::new("id", 0)), "id"),
        ProjectionExpr::new(Arc::new(expr), "count"),
    ])
    .make_projector(&schema)?;
    let output_schema = Arc::clone(projector.output_schema());
    pipeline.sink = Sink::GroupCount {
        sink,
        result_operators: vec![Operator::Projection(projector)],
        post_sort: None,
    };
    pipeline.sink_capacity = GROUP_COUNT_RESULT_CAPACITY;
    Ok(ObservedGroupCount {
        plan: MorselExec::new(pipeline, output_schema),
        scans,
        finalizing,
        resume,
        results,
    })
}

#[tokio::test]
async fn group_count_result_waits_for_finalization_emits_bounded_batches_and_cleans_up()
-> Result<()> {
    let ObservedGroupCount {
        plan,
        mut scans,
        mut finalizing,
        resume,
        mut results,
    } = observed_group_count(None)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let mut stream = plan.execute(0, ctx)?;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    let seen = observe_n(&mut scans, INPUT_BATCHES).await;
    assert!(seen.iter().any(|&(_, worker)| worker != seen[0].1));
    assert_eq!(results.try_recv(), Err(mpsc::error::TryRecvError::Empty));
    assert!(
        pool.reserved() > 0,
        "expected combined group table memory reservation while parked before finalize"
    );
    assert!(futures::poll!(stream.next()).is_pending());

    resume.add_permits(1);
    let mut keys = Vec::new();
    let mut batch_sizes = Vec::new();
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        let batch = batch?;
        assert!(batch.num_rows() <= 4);
        batch_sizes.push(batch.num_rows());
        let ids = as_int32_array(batch.column(0))?;
        let counts = as_int64_array(batch.column(1))?;
        assert!(counts.values().iter().all(|&c| c == 1));
        keys.extend(ids.values().iter().copied());
    }
    keys.sort_unstable();
    assert_eq!(keys, (0..INPUT_BATCHES as i32).collect::<Vec<_>>());
    assert_eq!(batch_sizes.len(), INPUT_BATCHES.div_ceil(4));
    assert_eq!(
        plan.metrics()
            .unwrap()
            .sum_by_name("group_count_finalizations")
            .unwrap()
            .as_usize(),
        1
    );
    drop(plan);
    assert_eq!(pool.reserved(), 0);
    let mut observed_result_rows = 0;
    while let Ok(rows) = results.try_recv() {
        observed_result_rows += rows;
    }
    assert_eq!(observed_result_rows, INPUT_BATCHES);
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn dropping_group_count_before_finalization_never_starts_result_and_frees_memory()
-> Result<()> {
    let ObservedGroupCount {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_group_count(None)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    assert!(pool.reserved() > 0);
    drop(stream);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("group_count_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn dropping_group_count_mid_emission_frees_all_memory() -> Result<()> {
    let ObservedGroupCount {
        plan,
        mut finalizing,
        resume,
        scans: _scans,
        results: _results,
    } = observed_group_count(None)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 2)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    resume.add_permits(1);
    let first = timeout(DEADLINE, stream.next()).await.unwrap().unwrap()?;
    assert_eq!(first.num_rows(), 2);
    drop(stream);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[tokio::test]
async fn group_count_worker_error_skips_finalization_and_frees_memory() -> Result<()> {
    let ObservedGroupCount {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_group_count(Some(3))?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    let error = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(error.to_string().contains("test morsel failure"), "{error}");
    assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("group_count_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(stream);
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[tokio::test]
async fn group_count_mask_rejects_oversized_physical_mask() -> Result<()> {
    let mut pipeline = oversized_mask_pipeline(None)?;
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("count", DataType::Int64, false),
    ]));
    pipeline.sink = Sink::GroupCount {
        sink: GroupCountSink::new(Arc::clone(&schema), 0, IntKeyType::Int32, "id".into()),
        result_operators: vec![],
        post_sort: None,
    };
    assert!(matches!(
        pipeline.group_count_strategy(0),
        GroupCountStrategy::DirectMask { key_index: 0, .. }
    ));
    assert_oversized_mask_error(pipeline, schema).await
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn group_count_strategy_selection_for_lowered_sql() -> Result<()> {
    let ctx = crate::prelude::SessionContext::new();
    ctx.register_batch(
        "t",
        RecordBatch::try_from_iter([
            ("k", Arc::new(Int32Array::from(vec![1, 2])) as _),
            ("v", Arc::new(Int32Array::from(vec![10, -5])) as _),
        ])?,
    )?;
    let planner = MorselQueryPlanner::new(NonZeroUsize::new(2).unwrap());

    let unfiltered = ctx
        .sql("SELECT k, COUNT(*) FROM t GROUP BY k")
        .await?
        .into_optimized_plan()?;
    let Lowering::Native(plan) = planner.try_lower(&unfiltered, &ctx.state()).await?
    else {
        panic!("expected native group count plan");
    };
    assert!(matches!(
        plan.pipeline.group_count_strategy(0),
        GroupCountStrategy::DirectColumn(0)
    ));

    let filtered = ctx
        .sql("SELECT k, COUNT(*) FROM t WHERE v > 0 GROUP BY k")
        .await?
        .into_optimized_plan()?;
    let Lowering::Native(mut plan) = planner.try_lower(&filtered, &ctx.state()).await?
    else {
        panic!("expected native filtered group count plan");
    };
    assert!(matches!(
        plan.pipeline.group_count_strategy(0),
        GroupCountStrategy::DirectMask { key_index: 0, .. }
    ));
    let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
    pipeline.operators.insert(
        1,
        Operator::Filter {
            predicate: Arc::new(Literal::new(ScalarValue::Boolean(Some(true)))),
            projection: None,
        },
    );
    assert!(matches!(
        pipeline.group_count_strategy(0),
        GroupCountStrategy::General(0)
    ));
    Ok(())
}

#[cfg(feature = "sql")]
struct ObservedAggregate {
    plan: MorselExec,
    scans: Observations,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    results: mpsc::UnboundedReceiver<usize>,
}

#[cfg(feature = "sql")]
async fn observed_aggregate(
    grouped: bool,
    fail_on: Option<usize>,
) -> Result<ObservedAggregate> {
    let (mut pipeline, scans) = observed_pipeline(fail_on)?;
    let input_schema = Arc::clone(pipeline.source.schema());
    let ctx = crate::prelude::SessionContext::new();
    let mem = Arc::new(MemTable::try_new(Arc::clone(&input_schema), vec![vec![]])?);
    ctx.register_table("t", mem)?;
    let sql = if grouped {
        "SELECT id, SUM(id) AS s FROM t GROUP BY id"
    } else {
        "SELECT SUM(id) AS s, MIN(id) AS lo, MAX(id) AS hi FROM t"
    };
    let logical = ctx.sql(sql).await?.into_optimized_plan()?;
    let agg_node = match &logical {
        LogicalPlan::Projection(p) => match p.input.as_ref() {
            LogicalPlan::Aggregate(a) => a,
            other => panic!("unexpected plan: {other:?}"),
        },
        LogicalPlan::Aggregate(a) => a,
        other => panic!("unexpected plan: {other:?}"),
    };
    let mut sink = AggregateSink::try_new(agg_node, &input_schema, &ctx.state())?
        .expect("valid aggregate sink");
    let agg_schema = Arc::clone(sink.schema());
    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    sink.finalize_gate = Some(FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    });

    let sum_col_index = usize::from(grouped);
    let (started, results) = mpsc::unbounded_channel();
    let observe = create_udf(
        "observe_agg",
        vec![DataType::Int64],
        DataType::Int64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(sums) = &args[0] else {
                unreachable!()
            };
            started.send(sums.len()).unwrap();
            Ok(ColumnarValue::Array(Arc::clone(sums)))
        }),
    );
    let observe_expr = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new(
            agg_schema.field(sum_col_index).name(),
            sum_col_index,
        ))],
        &agg_schema,
        Arc::default(),
    )?);
    let projector = ProjectionExprs::new([ProjectionExpr::new(observe_expr, "s")])
        .make_projector(&agg_schema)?;
    let result_schema = Arc::clone(projector.output_schema());
    pipeline.sink = Sink::Aggregate {
        sink,
        result_operators: vec![Operator::Projection(projector)],
        post_sort: None,
    };
    pipeline.sink_capacity = AGGREGATE_RESULT_CAPACITY;
    Ok(ObservedAggregate {
        plan: MorselExec::new(pipeline, result_schema),
        scans,
        finalizing,
        resume,
        results,
    })
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn aggregate_result_waits_for_finalization_emits_bounded_batches_and_cleans_up()
-> Result<()> {
    for grouped in [false, true] {
        let ObservedAggregate {
            plan,
            mut scans,
            mut finalizing,
            resume,
            mut results,
        } = observed_aggregate(grouped, None).await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        assert!(futures::poll!(stream.next()).is_pending());
        assert_eq!(
            timeout(DEADLINE, finalizing.recv()).await.unwrap(),
            Some(())
        );
        let seen = observe_n(&mut scans, INPUT_BATCHES).await;
        assert_eq!(seen.len(), INPUT_BATCHES);
        assert_eq!(
            results.try_recv(),
            Err(mpsc::error::TryRecvError::Empty),
            "grouped={grouped}: result pipeline started before finalization"
        );
        if grouped {
            assert!(pool.reserved() > 0);
        }

        resume.add_permits(1);
        let mut total_rows = 0;
        let mut total_sum = 0i64;
        let mut batches = 0;
        while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
            let batch = batch?;
            assert!(batch.num_rows() <= 4);
            total_rows += batch.num_rows();
            total_sum += as_int64_array(batch.column(0))?
                .values()
                .iter()
                .sum::<i64>();
            batches += 1;
        }
        let expected_rows = if grouped { INPUT_BATCHES } else { 1 };
        let expected_sum: i64 = (0..INPUT_BATCHES as i64).sum();
        assert_eq!(total_rows, expected_rows, "grouped={grouped}");
        assert_eq!(total_sum, expected_sum, "grouped={grouped}");
        if grouped {
            assert_eq!(batches, INPUT_BATCHES.div_ceil(4));
        } else {
            assert_eq!(batches, 1);
        }
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("aggregate_finalizations"))
                .map_or(0, |v| v.as_usize()),
            1
        );
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn dropping_aggregate_before_finalization_never_starts_result_and_frees_memory()
-> Result<()> {
    for grouped in [false, true] {
        let ObservedAggregate {
            plan,
            mut finalizing,
            mut results,
            scans: _scans,
            ..
        } = observed_aggregate(grouped, None).await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        assert!(futures::poll!(stream.next()).is_pending());
        assert_eq!(
            timeout(DEADLINE, finalizing.recv()).await.unwrap(),
            Some(())
        );
        drop(stream);
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("aggregate_finalizations"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            finalizing.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
        assert_eq!(
            results.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn dropping_grouped_aggregate_mid_emission_frees_all_memory() -> Result<()> {
    let ObservedAggregate {
        plan,
        mut finalizing,
        resume,
        scans: _scans,
        results: _results,
    } = observed_aggregate(true, None).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 2)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    drop(plan);
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    resume.add_permits(1);
    let first = timeout(DEADLINE, stream.next()).await.unwrap().unwrap()?;
    assert_eq!(first.num_rows(), 2);
    drop(stream);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn aggregate_worker_error_skips_finalization_and_frees_memory() -> Result<()> {
    for grouped in [false, true] {
        let ObservedAggregate {
            plan,
            mut finalizing,
            mut results,
            scans: _scans,
            ..
        } = observed_aggregate(grouped, Some(3)).await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let error = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(error.to_string().contains("test morsel failure"), "{error}");
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        assert_eq!(pool.reserved(), 0);
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("aggregate_finalizations"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(
            finalizing.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
        assert_eq!(
            results.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
    }
    Ok(())
}

#[cfg(feature = "sql")]
struct ObservedJoin {
    plan: MorselExec,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    build_scans: Observations,
    probe_scans: Observations,
}

#[cfg(feature = "sql")]
async fn observed_hash_join(
    build_batches: Vec<RecordBatch>,
    probe_batches: Vec<RecordBatch>,
    sql: &str,
    build_fail_on: Option<usize>,
    probe_fail_on: Option<usize>,
    attach_gate: bool,
) -> Result<ObservedJoin> {
    let build_schema = build_batches
        .first()
        .map(RecordBatch::schema)
        .unwrap_or_else(|| {
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int32, true),
                Field::new("bv", DataType::Int32, false),
            ]))
        });
    let probe_schema = probe_batches
        .first()
        .map(RecordBatch::schema)
        .unwrap_or_else(|| {
            Arc::new(Schema::new(vec![
                Field::new("k", DataType::Int32, true),
                Field::new("pv", DataType::Int32, false),
            ]))
        });
    let build_table = Arc::new(MemTable::try_new(build_schema, vec![build_batches])?);
    let probe_table = Arc::new(MemTable::try_new(probe_schema, vec![probe_batches])?);

    let (build_tx, build_scans) = mpsc::unbounded_channel();
    let (probe_tx, probe_scans) = mpsc::unbounded_channel();

    let make_observe_udf = |name: &str,
                            tx: mpsc::UnboundedSender<(i32, Option<Id>)>,
                            fail_on: Option<usize>| {
        let count = AtomicUsize::new(0);
        create_udf(
            name,
            vec![DataType::Int32],
            DataType::Boolean,
            Volatility::Volatile,
            Arc::new(move |args| {
                let ColumnarValue::Array(vals) = &args[0] else {
                    unreachable!()
                };
                let first = as_int32_array(vals.as_ref())?.value(0);
                let step = count.fetch_add(1, Ordering::Relaxed) + 1;
                let _ = tx.send((first, tokio::task::try_id()));
                if fail_on == Some(step) {
                    return exec_err!("test join worker failure");
                }
                Ok(ColumnarValue::Scalar(ScalarValue::Boolean(Some(true))))
            }),
        )
    };

    let ctx = crate::prelude::SessionContext::new();
    ctx.register_table("build_t", build_table)?;
    ctx.register_table("probe_t", probe_table)?;
    ctx.register_udf(make_observe_udf("observe_build", build_tx, build_fail_on));
    ctx.register_udf(make_observe_udf("observe_probe", probe_tx, probe_fail_on));

    let logical = ctx.sql(sql).await?.into_optimized_plan()?;
    let planner = MorselQueryPlanner::new(NonZeroUsize::new(WORKERS).unwrap());
    let Lowering::Native(mut plan) = planner.try_lower(&logical, &ctx.state()).await?
    else {
        panic!("expected native morsel hash join plan for {sql}: {logical:?}");
    };

    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    if attach_gate {
        let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
        let probe = pipeline
            .operators
            .iter_mut()
            .find_map(|op| match op {
                Operator::HashProbe(p) => Some(Arc::get_mut(p).unwrap()),
                _ => None,
            })
            .expect("expected HashProbe operator");
        let bp = Arc::get_mut(&mut probe.build_pipeline).unwrap();
        let Sink::HashJoinBuild(build_sink) = &mut bp.sink else {
            panic!("expected HashJoinBuild sink");
        };
        Arc::get_mut(build_sink).unwrap().finalize_gate = Some(FinalizeGate {
            entered,
            resume: Arc::clone(&resume),
        });
    }

    Ok(ObservedJoin {
        plan,
        finalizing,
        resume,
        build_scans,
        probe_scans,
    })
}

#[cfg(feature = "sql")]
fn join_test_batches(
    val_col: &str,
    keys_per_batch: &[Vec<Option<i32>>],
) -> Result<Vec<RecordBatch>> {
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, true),
        Field::new(val_col, DataType::Int32, false),
    ]));
    let mut seq = 0i32;
    keys_per_batch
        .iter()
        .map(|keys| {
            let vals: Vec<i32> = keys
                .iter()
                .map(|_| {
                    let v = seq;
                    seq += 1;
                    v
                })
                .collect();
            Ok(RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(keys.clone())),
                    Arc::new(Int32Array::from(vals)),
                ],
            )?)
        })
        .collect()
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_probe_cannot_start_before_build_finalization() -> Result<()> {
    // 4 build batches (4 rows) vs 10 probe batches (20 rows) so build_t is chosen as build.
    let build_batches = join_test_batches(
        "bv",
        &[vec![Some(1)], vec![Some(2)], vec![Some(3)], vec![Some(4)]],
    )?;
    let probe_keys: Vec<Vec<Option<i32>>> =
        (0..10).map(|i| vec![Some((i % 5) + 1), Some(2)]).collect();
    let probe_batches = join_test_batches("pv", &probe_keys)?;
    let sql = "SELECT probe_t.k, build_t.bv, probe_t.pv \
               FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
               WHERE observe_build(build_t.bv) AND observe_probe(probe_t.pv)";

    let ObservedJoin {
        plan,
        mut finalizing,
        resume,
        mut build_scans,
        mut probe_scans,
    } = observed_hash_join(build_batches, probe_batches, sql, None, None, true).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;

    // Start execution: build finishes scanning and pauses at finalize gate.
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    // All 4 build batches were observed, build has NOT finalized yet, and probe
    // MUST NOT have evaluated a single batch.
    let mut build_observed = 0;
    while build_scans.try_recv().is_ok() {
        build_observed += 1;
    }
    assert_eq!(build_observed, 4);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("join_build_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    assert_eq!(
        probe_scans.try_recv(),
        Err(mpsc::error::TryRecvError::Empty),
        "probe started before build finalization!"
    );

    // Release build finalization and drain output.
    resume.add_permits(1);
    let mut total_rows = 0usize;
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        total_rows += batch?.num_rows();
    }
    // Probe has 10 rows with k=2 (all match) + 8 rows with k in {1,2,3,4} (match) + 2 rows with k=5 (no match) = 18.
    assert_eq!(total_rows, 18);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("join_build_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1
    );
    let mut probe_observed = 0;
    while probe_scans.try_recv().is_ok() {
        probe_observed += 1;
    }
    assert_eq!(probe_observed, 10);
    drop(stream);
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_empty_build_short_circuits_probe_across_sinks() -> Result<()> {
    let probe_keys: Vec<Vec<Option<i32>>> =
        (0..12).map(|i| vec![Some(i), Some(i + 1)]).collect();

    // Test three empty-build causes: empty table, filtered-out build, and all-NULL build keys.
    let build_cases = [
        ("empty_table", vec![]),
        (
            "filtered_out",
            join_test_batches("bv", &[vec![Some(1)], vec![Some(2)]])?,
        ),
        (
            "all_null_keys",
            join_test_batches("bv", &[vec![None, None], vec![None]])?,
        ),
    ];

    for (case_name, build_batches) in build_cases {
        let extra_build_pred = if case_name == "filtered_out" {
            " AND build_t.bv < 0"
        } else {
            ""
        };
        let probe_batches = join_test_batches("pv", &probe_keys)?;
        let queries = [
            (
                "result",
                format!(
                    "SELECT probe_t.k, build_t.bv \
                     FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
                     WHERE observe_probe(probe_t.pv){extra_build_pred}"
                ),
            ),
            (
                "count",
                format!(
                    "SELECT COUNT(*) AS n \
                     FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
                     WHERE observe_probe(probe_t.pv){extra_build_pred}"
                ),
            ),
            (
                "group_count",
                format!(
                    "SELECT probe_t.k, COUNT(*) AS n \
                     FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
                     WHERE observe_probe(probe_t.pv){extra_build_pred} \
                     GROUP BY probe_t.k"
                ),
            ),
            (
                "ungrouped_sum",
                format!(
                    "SELECT SUM(probe_t.pv) AS s \
                     FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
                     WHERE observe_probe(probe_t.pv){extra_build_pred}"
                ),
            ),
        ];

        for (sink_name, sql) in queries {
            let ObservedJoin {
                plan,
                mut probe_scans,
                ..
            } = observed_hash_join(
                build_batches.clone(),
                probe_batches.clone(),
                &sql,
                None,
                None,
                false,
            )
            .await?;

            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
            let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
            let pipeline = Arc::downgrade(&plan.pipeline);
            let mut stream = plan.execute(0, ctx)?;
            let mut out = Vec::new();
            while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
                out.push(batch?);
            }

            // Probe MUST have been short-circuited: zero probe batches observed!
            assert_eq!(
                probe_scans.try_recv(),
                Err(mpsc::error::TryRecvError::Empty),
                "case={case_name} sink={sink_name}: probe should never have scanned"
            );
            assert_eq!(
                plan.metrics()
                    .and_then(|m| m.sum_by_name("join_empty_build_short_circuits"))
                    .map_or(0, |v| v.as_usize()),
                1,
                "case={case_name} sink={sink_name}"
            );

            match sink_name {
                "result" | "group_count" => {
                    let rows: usize = out.iter().map(RecordBatch::num_rows).sum();
                    assert_eq!(rows, 0, "case={case_name} sink={sink_name}");
                }
                "count" => {
                    assert_eq!(out.len(), 1);
                    assert_eq!(as_int64_array(out[0].column(0))?.value(0), 0);
                }
                "ungrouped_sum" => {
                    assert_eq!(out.len(), 1);
                    assert!(out[0].column(0).is_null(0));
                }
                _ => unreachable!(),
            }

            drop(stream);
            drop(plan);
            assert_workers_stopped(&pipeline).await;
            assert_eq!(pool.reserved(), 0);
        }
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_mid_build_drop_stops_workers_skips_probe_and_frees_memory()
-> Result<()> {
    let build_batches = join_test_batches(
        "bv",
        &[vec![Some(1)], vec![Some(2)], vec![Some(3)], vec![Some(4)]],
    )?;
    let probe_batches = join_test_batches(
        "pv",
        &(0..10).map(|i| vec![Some(i % 4 + 1)]).collect::<Vec<_>>(),
    )?;
    let sql = "SELECT probe_t.k, build_t.bv \
               FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
               WHERE observe_probe(probe_t.pv)";

    let ObservedJoin {
        plan,
        mut finalizing,
        mut probe_scans,
        ..
    } = observed_hash_join(build_batches, probe_batches, sql, None, None, true).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;

    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    // Build has reserved memory before finalization.
    assert!(pool.reserved() > 0);
    drop(stream);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("join_build_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        probe_scans.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_mid_probe_drop_on_high_fanout_stops_workers_and_frees_memory()
-> Result<()> {
    // 20 duplicate build rows for k=1 × 40 probe rows for k=1 => 800 matched rows,
    // chunked at batch_size=4 (200 output batches), well above channel capacity.
    let build_batches = join_test_batches("bv", &[vec![Some(1); 20]])?;
    let probe_batches = join_test_batches("pv", &vec![vec![Some(1); 10]; 4])?;
    let sql = "SELECT probe_t.k, build_t.bv, probe_t.pv \
               FROM probe_t JOIN build_t ON probe_t.k = build_t.k";

    let ObservedJoin { plan, .. } =
        observed_hash_join(build_batches, probe_batches, sql, None, None, false).await?;

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    drop(plan);

    let first = timeout(DEADLINE, stream.next()).await.unwrap().unwrap()?;
    assert_eq!(first.num_rows(), 4);
    drop(stream);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_mid_build_and_mid_probe_errors_stop_peers_and_free_memory()
-> Result<()> {
    let build_batches =
        join_test_batches("bv", &(0..8).map(|i| vec![Some(i)]).collect::<Vec<_>>())?;
    let probe_batches = join_test_batches(
        "pv",
        &(0..16).map(|i| vec![Some(i % 8)]).collect::<Vec<_>>(),
    )?;
    let sql = "SELECT probe_t.k, build_t.bv, probe_t.pv \
               FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
               WHERE observe_build(build_t.bv) AND observe_probe(probe_t.pv)";

    // 1. Mid-build error: skips finalization, never starts probe, frees all memory.
    {
        let ObservedJoin {
            plan,
            mut probe_scans,
            ..
        } = observed_hash_join(
            build_batches.clone(),
            probe_batches.clone(),
            sql,
            Some(3),
            None,
            false,
        )
        .await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let err = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            err.to_string().contains("test join worker failure"),
            "{err}"
        );
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_finalizations"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        assert_eq!(pool.reserved(), 0);
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(
            probe_scans.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
    }

    // 2. Mid-probe error: stops peer probe workers and drops finalized build table.
    {
        let ObservedJoin { plan, .. } =
            observed_hash_join(build_batches, probe_batches, sql, None, Some(3), false)
                .await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let mut saw_error = false;
        while let Some(item) = timeout(DEADLINE, stream.next()).await.unwrap() {
            if let Err(err) = item {
                assert!(
                    err.to_string().contains("test join worker failure"),
                    "{err}"
                );
                saw_error = true;
                break;
            }
        }
        assert!(saw_error, "expected mid-probe error");
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        assert_eq!(pool.reserved(), 0);
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn hash_join_memory_limit_failure_during_build_and_finalize_frees_all_memory()
-> Result<()> {
    // 256 build rows across 4 batches (~8 KiB build state, ~16+ KiB finalize peak).
    let build_keys: Vec<Vec<Option<i32>>> = (0..4)
        .map(|b| (0..64).map(|i| Some(b * 64 + i)).collect())
        .collect();
    let probe_keys: Vec<Vec<Option<i32>>> = (0..10)
        .map(|b| (0..64).map(|i| Some((b * 64 + i) % 256)).collect())
        .collect();
    let build_batches = join_test_batches("bv", &build_keys)?;
    let probe_batches = join_test_batches("pv", &probe_keys)?;
    let sql = "SELECT probe_t.k, build_t.bv, probe_t.pv \
               FROM probe_t JOIN build_t ON probe_t.k = build_t.k \
               WHERE observe_probe(probe_t.pv)";

    // Test very tight limit (fails during build accumulation), intermediate limit
    // (fits accumulation, fails at finalize peak), and near-finalize limit.
    for limit_bytes in [256usize, 4096usize, 5120usize] {
        let ObservedJoin {
            plan,
            mut probe_scans,
            ..
        } = observed_hash_join(
            build_batches.clone(),
            probe_batches.clone(),
            sql,
            None,
            None,
            false,
        )
        .await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit_bytes));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 64)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let err = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(
                err,
                datafusion_common::DataFusionError::ResourcesExhausted(_)
            ),
            "limit={limit_bytes}: expected ResourcesExhausted, got {err}"
        );
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_finalizations"))
                .map_or(0, |v| v.as_usize()),
            0,
            "limit={limit_bytes}"
        );
        assert_eq!(pool.reserved(), 0, "limit={limit_bytes}");
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(
            probe_scans.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected),
            "limit={limit_bytes}: probe must not start after build OOM"
        );
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn outer_and_anti_build_emission_child_pipeline_waits_for_probe_completion()
-> Result<()> {
    // 4 build rows (keys 1, 2, 3, NULL) vs 10 probe batches (20 rows, keys 1 and 2 only).
    // Keys 3 and NULL on build are unmatched and MUST be emitted by the child pipeline
    // strictly AFTER all 10 probe batches complete.
    let build_batches = join_test_batches(
        "bv",
        &[vec![Some(1)], vec![Some(2)], vec![Some(3)], vec![None]],
    )?;
    let probe_keys: Vec<Vec<Option<i32>>> =
        (0..10).map(|i| vec![Some((i % 2) + 1), Some(99)]).collect();
    let probe_batches = join_test_batches("pv", &probe_keys)?;

    let cases = [
        (
            "right_outer",
            "SELECT probe_t.k, build_t.bv, probe_t.pv \
             FROM (SELECT k, pv FROM probe_t WHERE observe_probe(pv)) probe_t \
             RIGHT OUTER JOIN build_t ON probe_t.k = build_t.k",
            12usize, // 10 matched + 2 unmatched build (key 3, NULL)
        ),
        (
            "full_outer",
            "SELECT probe_t.k, build_t.bv, probe_t.pv \
             FROM (SELECT k, pv FROM probe_t WHERE observe_probe(pv)) probe_t \
             FULL OUTER JOIN build_t ON probe_t.k = build_t.k",
            22usize, // 10 matched + 10 unmatched probe (key 99) + 2 unmatched build
        ),
        (
            "build_anti",
            "SELECT build_t.k, build_t.bv \
             FROM build_t \
             WHERE NOT EXISTS ( \
                 SELECT 1 FROM (SELECT k, pv FROM probe_t WHERE observe_probe(pv)) probe_t \
                 WHERE probe_t.k = build_t.k \
             )",
            2usize, // unmatched build rows (key 3, NULL)
        ),
        (
            "build_semi",
            "SELECT build_t.k, build_t.bv \
             FROM build_t \
             WHERE EXISTS ( \
                 SELECT 1 FROM (SELECT k, pv FROM probe_t WHERE observe_probe(pv)) probe_t \
                 WHERE probe_t.k = build_t.k \
             )",
            2usize, // matched build rows (key 1, key 2)
        ),
    ];

    for (label, sql, expected_rows) in cases {
        let ObservedJoin {
            mut plan,
            mut probe_scans,
            ..
        } = observed_hash_join(
            build_batches.clone(),
            probe_batches.clone(),
            sql,
            None,
            None,
            false,
        )
        .await?;

        let (entered, mut emit_entered) = mpsc::unbounded_channel();
        let resume = Arc::new(Semaphore::new(0));
        {
            let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
            let probe = pipeline
                .operators
                .iter_mut()
                .find_map(|op| match op {
                    Operator::HashProbe(p) => Some(Arc::get_mut(p).unwrap()),
                    _ => None,
                })
                .expect("expected HashProbe operator");
            assert!(
                probe.needs_build_emission(),
                "{label}: expected build-emission child pipeline"
            );
            probe.build_emit_gate = Some(FinalizeGate {
                entered,
                resume: Arc::clone(&resume),
            });
        }

        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;

        // Drain probe output concurrently until the build-emission child pipeline reaches its gate.
        let mut rows = 0usize;
        timeout(DEADLINE, async {
            loop {
                tokio::select! {
                    biased;
                    sig = emit_entered.recv() => {
                        assert_eq!(sig, Some(()), "{label}: gate closed early");
                        break;
                    }
                    item = stream.next() => {
                        let batch = item
                            .expect("stream ended before build emission gate")?;
                        rows += batch.num_rows();
                    }
                }
            }
            Ok::<(), datafusion_common::DataFusionError>(())
        })
        .await
        .unwrap()?;

        // Every probe batch MUST have been observed before build emission starts!
        let mut probe_observed = 0usize;
        while probe_scans.try_recv().is_ok() {
            probe_observed += 1;
        }
        assert_eq!(
            probe_observed, 10,
            "{label}: build-emission child pipeline started before all probe batches finished"
        );
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_emission_pipelines"))
                .map_or(0, |v| v.as_usize()),
            0,
            "{label}: build emission metric incremented while gated"
        );

        // Release child pipeline gate and collect remaining unmatched/matched build rows.
        resume.add_permits(1);
        while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
            rows += batch?.num_rows();
        }
        assert_eq!(rows, expected_rows, "{label}: total output rows mismatch");
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_emission_pipelines"))
                .map_or(0, |v| v.as_usize()),
            1,
            "{label}: expected exactly 1 build-emission child pipeline"
        );

        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0, "{label}: memory leaked");
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn outer_join_drop_at_build_emit_gate_and_mid_probe_error_clean_up() -> Result<()> {
    let build_batches = join_test_batches(
        "bv",
        &[vec![Some(1)], vec![Some(2)], vec![Some(3)], vec![None]],
    )?;
    let probe_keys: Vec<Vec<Option<i32>>> =
        (0..8).map(|i| vec![Some((i % 2) + 1), Some(99)]).collect();
    let probe_batches = join_test_batches("pv", &probe_keys)?;
    let sql = "SELECT probe_t.k, build_t.bv, probe_t.pv \
               FROM (SELECT k, pv FROM probe_t WHERE observe_probe(pv)) probe_t \
               RIGHT OUTER JOIN build_t ON probe_t.k = build_t.k";

    // 1. Drop stream while paused at build_emit_gate: child pipeline never runs and memory frees.
    {
        let ObservedJoin { mut plan, .. } = observed_hash_join(
            build_batches.clone(),
            probe_batches.clone(),
            sql,
            None,
            None,
            false,
        )
        .await?;
        let (entered, mut emit_entered) = mpsc::unbounded_channel();
        let resume = Arc::new(Semaphore::new(0));
        {
            let pipeline = Arc::get_mut(&mut plan.pipeline).unwrap();
            let probe = pipeline
                .operators
                .iter_mut()
                .find_map(|op| match op {
                    Operator::HashProbe(p) => Some(Arc::get_mut(p).unwrap()),
                    _ => None,
                })
                .unwrap();
            probe.build_emit_gate = Some(FinalizeGate {
                entered,
                resume: Arc::clone(&resume),
            });
        }
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;

        timeout(DEADLINE, async {
            loop {
                tokio::select! {
                    biased;
                    sig = emit_entered.recv() => {
                        assert_eq!(sig, Some(()));
                        break;
                    }
                    item = stream.next() => {
                        let _ = item.expect("stream ended before gate")?;
                    }
                }
            }
            Ok::<(), datafusion_common::DataFusionError>(())
        })
        .await
        .unwrap()?;

        drop(stream);
        resume.add_permits(1);
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_emission_pipelines"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Mid-probe error aborts peers, never starts build-emission child pipeline, and frees memory.
    {
        let ObservedJoin { plan, .. } =
            observed_hash_join(build_batches, probe_batches, sql, None, Some(3), false)
                .await?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let mut saw_err = false;
        while let Some(item) = timeout(DEADLINE, stream.next()).await.unwrap() {
            if let Err(err) = item {
                assert!(
                    err.to_string().contains("test join worker failure"),
                    "unexpected error: {err}"
                );
                saw_err = true;
                break;
            }
        }
        assert!(saw_err, "expected probe error");
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name("join_build_emission_pipelines"))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0);
    }

    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn cross_join_and_outer_join_oom_clean_up_all_reservations() -> Result<()> {
    let build_keys: Vec<Vec<Option<i32>>> = (0..16)
        .map(|i| (0..256).map(|j| Some(i * 256 + j)).collect())
        .collect();
    let build_batches = join_test_batches("bv", &build_keys)?;
    let probe_keys: Vec<Vec<Option<i32>>> = (0..32)
        .map(|i| (0..256).map(|j| Some(i * 256 + j)).collect())
        .collect();
    let probe_batches = join_test_batches("pv", &probe_keys)?;

    for sql in [
        "SELECT probe_t.k, build_t.bv, probe_t.pv FROM probe_t CROSS JOIN build_t",
        "SELECT probe_t.k, build_t.bv, probe_t.pv FROM probe_t RIGHT OUTER JOIN build_t ON probe_t.k = build_t.k",
        "SELECT probe_t.k, build_t.bv, probe_t.pv FROM probe_t FULL OUTER JOIN build_t ON probe_t.k = build_t.k",
    ] {
        for limit_bytes in [256usize, 8192] {
            let ObservedJoin { plan, .. } = observed_hash_join(
                build_batches.clone(),
                probe_batches.clone(),
                sql,
                None,
                None,
                false,
            )
            .await?;
            let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit_bytes));
            let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 64)?;
            let pipeline = Arc::downgrade(&plan.pipeline);
            let mut stream = plan.execute(0, ctx)?;
            let err = timeout(DEADLINE, stream.next())
                .await
                .unwrap()
                .expect("expected OOM error")
                .unwrap_err();
            assert!(
                matches!(
                    err,
                    datafusion_common::DataFusionError::ResourcesExhausted(_)
                ),
                "sql={sql}, limit={limit_bytes}: expected ResourcesExhausted, got {err}"
            );
            drop(stream);
            drop(plan);
            assert_workers_stopped(&pipeline).await;
            assert_eq!(
                pool.reserved(),
                0,
                "sql={sql}, limit={limit_bytes}: memory leaked after OOM"
            );
        }
    }
    Ok(())
}

struct ObservedSortPlan {
    plan: MorselExec,
    scans: Observations,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    results: mpsc::UnboundedReceiver<Vec<i32>>,
    peak_retained_rows: Option<Arc<AtomicUsize>>,
}

fn observed_sort_or_topn(
    is_topn: bool,
    skip: usize,
    fetch: usize,
    fail_on: Option<usize>,
) -> Result<ObservedSortPlan> {
    use arrow::compute::SortOptions;
    use datafusion_physical_expr::PhysicalSortExpr;

    let (mut pipeline, scans) = observed_pipeline(fail_on)?;
    let schema = Arc::clone(pipeline.source.schema());
    let ordering = LexOrdering::from([PhysicalSortExpr::new(
        Arc::new(Column::new("id", 0)),
        SortOptions {
            descending: true,
            nulls_first: false,
        },
    )]);

    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    let gate = FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    };

    let (started, results) = mpsc::unbounded_channel();
    let observe = create_udf(
        "observe_sort_out",
        vec![DataType::Int32],
        DataType::Int32,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(ids) = &args[0] else {
                unreachable!()
            };
            let arr = as_int32_array(ids.as_ref())?;
            started.send(arr.values().to_vec()).unwrap();
            Ok(args[0].clone())
        }),
    );
    let expr = ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new("id", 0))],
        &schema,
        Arc::default(),
    )?;
    let projector = ProjectionExprs::new([ProjectionExpr::new(Arc::new(expr), "id")])
        .make_projector(&schema)?;
    let output_schema = Arc::clone(projector.output_schema());

    let peak_retained_rows = if is_topn {
        let mut sink =
            TopNSink::try_new(Arc::clone(&schema), ordering, skip, fetch)?.unwrap();
        sink.finalize_gate = Some(gate);
        let peak = Arc::clone(&sink.peak_retained_rows);
        pipeline.sink = Sink::TopN {
            sink,
            result_operators: vec![Operator::Projection(projector)],
        };
        pipeline.sink_capacity = TOPN_RESULT_CAPACITY;
        Some(peak)
    } else {
        let mut sink =
            SortSink::try_new(Arc::clone(&schema), ordering, skip, None)?.unwrap();
        sink.finalize_gate = Some(gate);
        pipeline.sink = Sink::Sort {
            sink,
            result_operators: vec![Operator::Projection(projector)],
        };
        pipeline.sink_capacity = SORT_RESULT_CAPACITY;
        None
    };

    Ok(ObservedSortPlan {
        plan: MorselExec::try_new(pipeline, output_schema)?,
        scans,
        finalizing,
        resume,
        results,
        peak_retained_rows,
    })
}

#[rstest]
#[case::topn(true)]
#[case::sort(false)]
#[tokio::test]
async fn sort_and_topn_dependent_output_waits_for_finalization(
    #[case] is_topn: bool,
) -> Result<()> {
    let skip = 2;
    let fetch = 5;
    let ObservedSortPlan {
        plan,
        mut scans,
        mut finalizing,
        resume,
        mut results,
        peak_retained_rows,
    } = observed_sort_or_topn(is_topn, skip, fetch, None)?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 3)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;

    // Start polling; supervisor runs workers to completion and pauses at finalize_gate.
    assert!(futures::poll!(stream.next()).is_pending());
    let seen = observe_n(&mut scans, INPUT_BATCHES).await;
    assert_eq!(seen.len(), INPUT_BATCHES);
    timeout(DEADLINE, finalizing.recv())
        .await
        .expect("did not reach finalize gate")
        .unwrap();

    // Dependent output MUST NOT have started yet!
    tokio::task::yield_now().await;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(results.try_recv(), Err(mpsc::error::TryRecvError::Empty));
    let metric_name = if is_topn {
        "topn_finalizations"
    } else {
        "sort_finalizations"
    };
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name(metric_name))
            .map_or(0, |v| v.as_usize()),
        0
    );

    // Release finalization gate and collect exact DESC output with skip.
    resume.add_permits(1);
    let mut actual = Vec::new();
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        let batch = batch?;
        actual.extend_from_slice(as_int32_array(batch.column(0))?.values());
    }

    let mut expected: Vec<i32> = (0..INPUT_BATCHES as i32).rev().skip(skip).collect();
    if is_topn {
        expected.truncate(fetch);
    }
    assert_eq!(actual, expected);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name(metric_name))
            .map_or(0, |v| v.as_usize()),
        1
    );

    let mut observed_out = Vec::new();
    while let Ok(chunk) = results.try_recv() {
        observed_out.extend(chunk);
    }
    assert_eq!(observed_out, expected);

    if let Some(peak) = peak_retained_rows {
        let limit = skip + fetch;
        assert!(
            peak.load(Ordering::Relaxed) <= 3 * limit,
            "TopN peak_retained_rows {} exceeded 3 * (K+O) = {}",
            peak.load(Ordering::Relaxed),
            3 * limit
        );
    }

    assert_eq!(pool.reserved(), 0);
    drop(stream);
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    Ok(())
}

#[rstest]
#[case::topn(true)]
#[case::sort(false)]
#[tokio::test]
async fn sort_and_topn_drop_and_error_before_finalization_tear_down_cleanly(
    #[case] is_topn: bool,
) -> Result<()> {
    let metric_name = if is_topn {
        "topn_finalizations"
    } else {
        "sort_finalizations"
    };

    // 1. Drop while paused at finalize_gate: never finalizes, never runs dependent output.
    {
        let ObservedSortPlan {
            plan,
            mut scans,
            mut finalizing,
            resume,
            mut results,
            ..
        } = observed_sort_or_topn(is_topn, 1, 4, None)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 2)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        assert!(futures::poll!(stream.next()).is_pending());
        let _ = observe_n(&mut scans, INPUT_BATCHES).await;
        timeout(DEADLINE, finalizing.recv()).await.unwrap().unwrap();
        drop(stream);
        resume.add_permits(1);
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name(metric_name))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(
            results.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Worker error aborts peers without finalizing and releases all memory.
    {
        let ObservedSortPlan {
            plan,
            scans: _scans,
            mut results,
            ..
        } = observed_sort_or_topn(is_topn, 1, 4, Some(3))?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 2)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        let err = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(err.to_string().contains("test morsel failure"), "{err}");
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        assert_eq!(
            plan.metrics()
                .and_then(|m| m.sum_by_name(metric_name))
                .map_or(0, |v| v.as_usize()),
            0
        );
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(
            results.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        );
        assert_eq!(pool.reserved(), 0);
    }

    // 3. Early drop mid-emission (after 1 batch) tears down cleanly and frees memory.
    {
        let ObservedSortPlan {
            plan,
            scans: _scans,
            mut finalizing,
            resume,
            results: _results,
            ..
        } = observed_sort_or_topn(is_topn, 0, 10, None)?;
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 2)?;
        let pipeline = Arc::downgrade(&plan.pipeline);
        let mut stream = plan.execute(0, ctx)?;
        assert!(futures::poll!(stream.next()).is_pending());
        timeout(DEADLINE, finalizing.recv()).await.unwrap().unwrap();
        resume.add_permits(1);
        let first = timeout(DEADLINE, stream.next()).await.unwrap().unwrap()?;
        assert_eq!(first.num_rows(), 2);
        drop(stream);
        drop(plan);
        assert_workers_stopped(&pipeline).await;
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[tokio::test]
async fn topn_succeeds_under_bounded_pool_where_full_sort_fails_and_cleans_up()
-> Result<()> {
    use arrow::array::StringArray;
    use arrow::compute::SortOptions;
    use datafusion_physical_expr::PhysicalSortExpr;

    // 20 batches x 500 rows = 10,000 rows (~400+ KiB) in strictly descending order
    // (worst-case reverse input for ASC TopN).
    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("pad", DataType::Utf8, false),
    ]));
    let batches: Vec<RecordBatch> = (0..20)
        .rev()
        .map(|b| {
            let start = b * 500;
            let ks: Vec<i32> = (start..start + 500).rev().collect();
            let pads: Vec<String> = ks
                .iter()
                .map(|v| format!("payload-{v:06}-xxxxxxxxxxxxxxxxxxxxxxxx"))
                .collect();
            RecordBatch::try_new(
                Arc::clone(&schema),
                vec![
                    Arc::new(Int32Array::from(ks)),
                    Arc::new(StringArray::from(pads)),
                ],
            )
            .unwrap()
        })
        .collect();

    let ordering = LexOrdering::from([PhysicalSortExpr::new(
        Arc::new(Column::new("k", 0)),
        SortOptions {
            descending: false,
            nulls_first: false,
        },
    )]);

    // 1. Medium pool (64 KiB << 400+ KiB dataset): TopN (LIMIT 5 OFFSET 3) succeeds!
    {
        let sink =
            TopNSink::try_new(Arc::clone(&schema), ordering.clone(), 3, 5)?.unwrap();
        let peak = Arc::clone(&sink.peak_retained_rows);
        let pipeline = Pipeline {
            source: Source::Memory(MemorySource {
                table: "big".into(),
                batches: batches.clone(),
                projection: None,
                schema: Arc::clone(&schema),
            }),
            operators: vec![],
            workers: NonZeroUsize::new(2).unwrap(),
            sink: Sink::TopN {
                sink,
                result_operators: vec![],
            },
            sink_capacity: TOPN_RESULT_CAPACITY,
        };
        let plan = MorselExec::try_new(pipeline, Arc::clone(&schema))?;
        let weak = Arc::downgrade(&plan.pipeline);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64 * 1024));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 64)?;
        let mut stream = plan.execute(0, ctx)?;
        let mut got = Vec::new();
        while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
            let batch = batch?;
            got.extend_from_slice(as_int32_array(batch.column(0))?.values());
        }
        assert_eq!(got, vec![3, 4, 5, 6, 7]);
        assert!(
            peak.load(Ordering::Relaxed) <= 3 * 8,
            "per-worker peak_retained_rows {} exceeded 3*(K+O)=24",
            peak.load(Ordering::Relaxed)
        );
        drop(stream);
        drop(plan);
        assert_workers_stopped(&weak).await;
        assert_eq!(pool.reserved(), 0);
    }

    // 2. Same 64 KiB pool (and tiny 256 B pool): full Sort fails cleanly with OOM and frees 100%.
    for limit_bytes in [256usize, 64 * 1024] {
        let sink =
            SortSink::try_new(Arc::clone(&schema), ordering.clone(), 0, None)?.unwrap();
        let pipeline = Pipeline {
            source: Source::Memory(MemorySource {
                table: "big".into(),
                batches: batches.clone(),
                projection: None,
                schema: Arc::clone(&schema),
            }),
            operators: vec![],
            workers: NonZeroUsize::new(2).unwrap(),
            sink: Sink::Sort {
                sink,
                result_operators: vec![],
            },
            sink_capacity: SORT_RESULT_CAPACITY,
        };
        let plan = MorselExec::try_new(pipeline, Arc::clone(&schema))?;
        let weak = Arc::downgrade(&plan.pipeline);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(limit_bytes));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 64)?;
        let mut stream = plan.execute(0, ctx)?;
        let err = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(
                err,
                datafusion_common::DataFusionError::ResourcesExhausted(_)
            ),
            "limit={limit_bytes}: expected ResourcesExhausted, got {err}"
        );
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        drop(stream);
        drop(plan);
        assert_workers_stopped(&weak).await;
        assert_eq!(pool.reserved(), 0, "limit={limit_bytes}");
    }

    // 3. Tiny 64 B pool: TopN also fails cleanly with ResourcesExhausted and frees 100%.
    {
        let sink = TopNSink::try_new(Arc::clone(&schema), ordering, 0, 5)?.unwrap();
        let pipeline = Pipeline {
            source: Source::Memory(MemorySource {
                table: "big".into(),
                batches,
                projection: None,
                schema: Arc::clone(&schema),
            }),
            operators: vec![],
            workers: NonZeroUsize::new(2).unwrap(),
            sink: Sink::TopN {
                sink,
                result_operators: vec![],
            },
            sink_capacity: TOPN_RESULT_CAPACITY,
        };
        let plan = MorselExec::try_new(pipeline, schema)?;
        let weak = Arc::downgrade(&plan.pipeline);
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(64));
        let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 64)?;
        let mut stream = plan.execute(0, ctx)?;
        let err = timeout(DEADLINE, stream.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(
                err,
                datafusion_common::DataFusionError::ResourcesExhausted(_)
            ),
            "{err}"
        );
        assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
        drop(stream);
        drop(plan);
        assert_workers_stopped(&weak).await;
        assert_eq!(pool.reserved(), 0);
    }
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn post_aggregate_sort_and_topn_lifecycle_gate_and_drop_cleanup() -> Result<()> {
    use arrow::compute::SortOptions;
    use datafusion_physical_expr::PhysicalSortExpr;

    let (mut pipeline, mut scans) = observed_pipeline(None)?;
    let agg_schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("count", DataType::Int64, false),
    ]));
    let group_sink =
        GroupCountSink::new(Arc::clone(&agg_schema), 0, IntKeyType::Int32, "id".into());

    let ordering = LexOrdering::from([PhysicalSortExpr::new(
        Arc::new(Column::new("id", 0)),
        SortOptions {
            descending: true,
            nulls_first: false,
        },
    )]);
    let (entered, mut finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    let mut topn_sink =
        TopNSink::try_new(Arc::clone(&agg_schema), ordering, 1, 4)?.unwrap();
    topn_sink.finalize_gate = Some(FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    });

    pipeline.sink = Sink::GroupCount {
        sink: group_sink,
        result_operators: vec![],
        post_sort: Some(PostSort::TopN {
            sink: topn_sink,
            result_operators: vec![],
        }),
    };
    pipeline.sink_capacity = GROUP_COUNT_RESULT_CAPACITY;

    let plan = MorselExec::try_new(pipeline, agg_schema)?;
    let weak = Arc::downgrade(&plan.pipeline);
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let mut stream = plan.execute(0, ctx)?;

    assert!(futures::poll!(stream.next()).is_pending());
    let _ = observe_n(&mut scans, INPUT_BATCHES).await;
    timeout(DEADLINE, finalizing.recv()).await.unwrap().unwrap();
    // Aggregate has finalized, TopN is paused before finalizing.
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("group_count_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1
    );
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("topn_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );

    resume.add_permits(1);
    let mut got = Vec::new();
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        let batch = batch?;
        got.extend_from_slice(as_int32_array(batch.column(0))?.values());
    }
    let expected: Vec<i32> = (0..INPUT_BATCHES as i32).rev().skip(1).take(4).collect();
    assert_eq!(got, expected);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("topn_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1
    );

    drop(stream);
    drop(plan);
    assert_workers_stopped(&weak).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn sort_with_shared_utf8view_slices_keeps_one_run_per_worker_and_bounded_pool()
-> Result<()> {
    use arrow::array::StringViewBuilder;
    use arrow::compute::SortOptions;
    use datafusion_physical_expr::PhysicalSortExpr;

    // 100K-row (~6.6 MB) Utf8View batch stored as 400 zero-copy slices of 250 rows.
    // Without deduplicating buffer accounting, 400 * 6.6 MB = 2.6 GB would OOM and
    // trigger hundreds of local sort run flushes.
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int32, false),
        Field::new("name", DataType::Utf8View, false),
    ]));
    let total_rows = 100_000usize;
    let ids: Vec<i32> = (0..total_rows as i32).rev().collect();
    let mut vb = StringViewBuilder::with_capacity(total_rows);
    for i in 0..total_rows {
        vb.append_value(format!(
            "item-name-{:06}-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx",
            (i * 37) % total_rows
        ));
    }
    let big_batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![Arc::new(Int32Array::from(ids)), Arc::new(vb.finish())],
    )?;
    let slices: Vec<RecordBatch> = (0..total_rows)
        .step_by(250)
        .map(|s| big_batch.slice(s, 250))
        .collect();
    assert_eq!(slices.len(), 400);

    let ordering = LexOrdering::from([
        PhysicalSortExpr::new(Arc::new(Column::new("name", 1)), SortOptions::default()),
        PhysicalSortExpr::new(Arc::new(Column::new("id", 0)), SortOptions::default()),
    ]);
    let workers = 4usize;
    let sink = SortSink::try_new(Arc::clone(&schema), ordering, 0, None)?.unwrap();
    let run_count = Arc::clone(&sink.completed_run_count);
    let pipeline = Pipeline {
        source: Source::Memory(MemorySource {
            table: "sliced_views".into(),
            batches: slices,
            projection: None,
            schema: Arc::clone(&schema),
        }),
        operators: vec![],
        workers: NonZeroUsize::new(workers).unwrap(),
        sink: Sink::Sort {
            sink,
            result_operators: vec![],
        },
        sink_capacity: SORT_RESULT_CAPACITY,
    };
    let plan = MorselExec::try_new(pipeline, schema)?;
    let weak = Arc::downgrade(&plan.pipeline);
    // 48 MiB pool: vastly smaller than 400 * 6.6 MB (~2.6 GB), easily fits 1x shared buffer + rows.
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(48 * 1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 256)?;
    let mut stream = plan.execute(0, ctx)?;
    let mut out_rows = 0usize;
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        out_rows += batch?.num_rows();
    }
    assert_eq!(out_rows, total_rows);
    let produced_runs = run_count.load(Ordering::Relaxed);
    assert!(
        (1..=workers).contains(&produced_runs),
        "expected at most 1 sorted run per worker (<= {workers}), got {produced_runs}"
    );
    drop(stream);
    drop(plan);
    assert_workers_stopped(&weak).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn multi_stage_dag_topological_barrier_mid_dag_drop_and_validator() -> Result<()> {
    use arrow::array::Int64Array;

    let schema = Arc::new(Schema::new(vec![
        Field::new("k", DataType::Int32, false),
        Field::new("grp", DataType::Int32, false),
        Field::new("v", DataType::Int64, false),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 1, 2, 2, 3, 4, 4, 5])),
            Arc::new(Int32Array::from(vec![10, 10, 10, 20, 20, 20, 30, 30])),
            Arc::new(Int64Array::from(vec![5, 15, 20, 25, 30, 35, 40, 45])),
        ],
    )?;
    let dim_schema = Arc::new(Schema::new(vec![
        Field::new("dk", DataType::Int32, false),
        Field::new("weight", DataType::Int64, false),
    ]));
    let dim_batch = RecordBatch::try_new(
        Arc::clone(&dim_schema),
        vec![
            Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5])),
            Arc::new(Int64Array::from(vec![2, 3, 4, 5, 6])),
        ],
    )?;
    let ctx = crate::prelude::SessionContext::new();
    ctx.register_table("f", Arc::new(MemTable::try_new(schema, vec![vec![batch]])?))?;
    ctx.register_table(
        "d",
        Arc::new(MemTable::try_new(dim_schema, vec![vec![dim_batch]])?),
    )?;

    // 3+ dependent stages:
    // Stage 0: Aggregate(GROUP BY k, grp, SUM(v))
    // Root: Join(Stage 0, d) -> Aggregate(GROUP BY grp, SUM(sv * weight)) -> TopN(LIMIT 2)
    let sql = "
        SELECT s.grp, SUM(s.sv * d.weight) AS total
        FROM (
            SELECT k, grp, SUM(v) AS sv
            FROM f
            GROUP BY k, grp
            HAVING SUM(v) > 10
        ) s
        JOIN d ON s.k = d.dk
        GROUP BY s.grp
        ORDER BY total DESC, s.grp ASC
        LIMIT 2
    ";
    let logical = ctx.sql(sql).await?.into_optimized_plan()?;
    let planner = MorselQueryPlanner::new(NonZeroUsize::new(2).unwrap());

    // 1. Strict topological barrier: pause at Stage 0's Aggregate finalize_gate and verify
    //    Stage 0 has not finalized and neither join build nor root TopN has finalized yet.
    let Lowering::Native(mut plan) = planner.try_lower(&logical, &ctx.state()).await?
    else {
        panic!("expected native multi-stage DAG plan");
    };
    assert!(
        !plan.stages.is_empty(),
        "expected at least one upstream DAG stage"
    );
    let (stage0_entered, mut stage0_finalizing) = mpsc::unbounded_channel();
    let stage0_resume = Arc::new(Semaphore::new(0));
    {
        let stages_mut = Arc::get_mut(&mut plan.stages).unwrap();
        let stage0_pipeline = Arc::get_mut(&mut stages_mut[0].pipeline).unwrap();
        let Sink::Aggregate { sink, .. } = &mut stage0_pipeline.sink else {
            panic!("expected Stage 0 to be Aggregate sink");
        };
        sink.finalize_gate = Some(FinalizeGate {
            entered: stage0_entered,
            resume: Arc::clone(&stage0_resume),
        });
    }

    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(16 * 1024 * 1024));
    let task_ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 8)?;
    let weak = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, Arc::clone(&task_ctx))?;
    assert!(futures::poll!(stream.next()).is_pending());
    timeout(DEADLINE, stage0_finalizing.recv())
        .await
        .unwrap()
        .unwrap();

    // While paused at Stage 0's finalize_gate, 0 finalizations anywhere in the DAG!
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("aggregate_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("topn_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );

    // Release Stage 0 -> full DAG completes cleanly.
    stage0_resume.add_permits(1);
    let mut out_rows = 0usize;
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        out_rows += batch?.num_rows();
    }
    assert_eq!(out_rows, 2);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("aggregate_finalizations"))
            .map_or(0, |v| v.as_usize()),
        2
    );
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("topn_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1
    );
    drop(stream);
    drop(plan);
    assert_workers_stopped(&weak).await;
    assert_eq!(pool.reserved(), 0);

    // 2. Drop stream while paused at Stage 0's finalize_gate: Stage 0 never finalizes,
    //    downstream join/agg/TopN never start, all tasks exit and pool returns to 0.
    let Lowering::Native(mut cancel_plan) =
        planner.try_lower(&logical, &ctx.state()).await?
    else {
        panic!("expected native multi-stage DAG plan");
    };
    let (cancel_entered, mut cancel_finalizing) = mpsc::unbounded_channel();
    let cancel_resume = Arc::new(Semaphore::new(0));
    {
        let stages_mut = Arc::get_mut(&mut cancel_plan.stages).unwrap();
        let stage0_pipeline = Arc::get_mut(&mut stages_mut[0].pipeline).unwrap();
        let Sink::Aggregate { sink, .. } = &mut stage0_pipeline.sink else {
            panic!("expected Stage 0 to be Aggregate sink");
        };
        sink.finalize_gate = Some(FinalizeGate {
            entered: cancel_entered,
            resume: Arc::clone(&cancel_resume),
        });
    }
    let cancel_weak = Arc::downgrade(&cancel_plan.pipeline);
    let mut cancel_stream = cancel_plan.execute(0, task_ctx)?;
    assert!(futures::poll!(cancel_stream.next()).is_pending());
    timeout(DEADLINE, cancel_finalizing.recv())
        .await
        .unwrap()
        .unwrap();
    drop(cancel_stream);
    assert_eq!(
        cancel_plan
            .metrics()
            .and_then(|m| m.sum_by_name("aggregate_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    assert_eq!(
        cancel_plan
            .metrics()
            .and_then(|m| m.sum_by_name("topn_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(cancel_plan);
    assert_workers_stopped(&cancel_weak).await;
    assert_eq!(pool.reserved(), 0);

    // 3. DAG validator rejects cyclic / out-of-order stage references and schema mismatches.
    let s1 = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
    let s2 = Arc::new(Schema::new(vec![Field::new("b", DataType::Int64, false)]));
    let cyclic_stage = StageSpec {
        id: StageId(0),
        label: "bad_cycle".into(),
        pipeline: Arc::new(Pipeline {
            source: Source::Stage(StageSource {
                stage_id: StageId(0),
                schema: Arc::clone(&s1),
                ordered: false,
            }),
            operators: vec![],
            workers: NonZeroUsize::new(1).unwrap(),
            sink: Sink::Result,
            sink_capacity: 2,
        }),
        output_schema: Arc::clone(&s1),
        estimate: EstimatedCardinality::empty(),
        col_domains: vec![Some(0)],
        is_heuristic_estimate: false,
        dependencies: vec![StageId(0)],
        spill_budget_bytes: None,
    };
    let root_dummy = Pipeline {
        source: Source::Stage(StageSource {
            stage_id: StageId(0),
            schema: Arc::clone(&s1),
            ordered: false,
        }),
        operators: vec![],
        workers: NonZeroUsize::new(1).unwrap(),
        sink: Sink::Result,
        sink_capacity: 2,
    };
    let err = validate_dag(&[cyclic_stage], None, &root_dummy).unwrap_err();
    assert!(
        err.to_string().contains("cycle or out-of-order dependency"),
        "expected cycle rejection, got: {err}"
    );

    let ok_stage = StageSpec {
        id: StageId(0),
        label: "stage_0".into(),
        pipeline: Arc::new(Pipeline {
            source: Source::Memory(MemorySource {
                table: "empty".into(),
                batches: vec![],
                projection: None,
                schema: Arc::clone(&s1),
            }),
            operators: vec![],
            workers: NonZeroUsize::new(1).unwrap(),
            sink: Sink::Result,
            sink_capacity: 2,
        }),
        output_schema: Arc::clone(&s1),
        estimate: EstimatedCardinality::empty(),
        col_domains: vec![Some(0)],
        is_heuristic_estimate: false,
        dependencies: vec![],
        spill_budget_bytes: None,
    };
    let mismatched_root = Pipeline {
        source: Source::Stage(StageSource {
            stage_id: StageId(0),
            schema: s2,
            ordered: false,
        }),
        operators: vec![],
        workers: NonZeroUsize::new(1).unwrap(),
        sink: Sink::Result,
        sink_capacity: 2,
    };
    let err = validate_dag(&[ok_stage], None, &mismatched_root).unwrap_err();
    assert!(
        err.to_string().contains("schema mismatch"),
        "expected schema mismatch rejection, got: {err}"
    );

    Ok(())
}

#[cfg(feature = "sql")]
struct ObservedWindow {
    plan: MorselExec,
    scans: Observations,
    finalizing: mpsc::UnboundedReceiver<()>,
    resume: Arc<Semaphore>,
    results: mpsc::UnboundedReceiver<usize>,
}

#[cfg(feature = "sql")]
async fn observed_window(fail_at: Option<usize>) -> Result<ObservedWindow> {
    use crate::execution::context::SessionContext;
    use datafusion_expr::physical_planning_context::PhysicalPlanningContext;
    use datafusion_expr::{ColumnarValue, Volatility, create_udf};
    use datafusion_physical_expr::ScalarFunctionExpr;

    let (mut pipeline, scans) = observed_pipeline(fail_at)?;
    let input_schema = Arc::clone(pipeline.source.schema());
    let ctx = SessionContext::new();
    let mem = Arc::new(MemTable::try_new(Arc::clone(&input_schema), vec![vec![]])?);
    ctx.register_table("t", mem)?;
    let sql =
        "SELECT id, ROW_NUMBER() OVER (PARTITION BY id % 4 ORDER BY id) AS rn FROM t";
    let logical = ctx.sql(sql).await?.into_optimized_plan()?;
    let win_node = match &logical {
        LogicalPlan::Projection(p) => match p.input.as_ref() {
            LogicalPlan::Window(w) => w,
            other => panic!("unexpected plan: {other:?}"),
        },
        LogicalPlan::Window(w) => w,
        other => panic!("unexpected plan: {other:?}"),
    };
    let mut sink = WindowSink::try_new_with_context(
        win_node,
        &input_schema,
        &ctx.state(),
        &PhysicalPlanningContext::default(),
    )?
    .expect("valid window sink");
    let win_schema = Arc::clone(sink.schema());
    let (entered, finalizing) = mpsc::unbounded_channel();
    let resume = Arc::new(Semaphore::new(0));
    sink.finalize_gate = Some(FinalizeGate {
        entered,
        resume: Arc::clone(&resume),
    });

    let rn_col_index = input_schema.fields().len();
    let (started, results) = mpsc::unbounded_channel();
    let observe = create_udf(
        "observe_window",
        vec![DataType::UInt64],
        DataType::UInt64,
        Volatility::Volatile,
        Arc::new(move |args| {
            let ColumnarValue::Array(rns) = &args[0] else {
                unreachable!()
            };
            started.send(rns.len()).unwrap();
            Ok(ColumnarValue::Array(Arc::clone(rns)))
        }),
    );
    let observe_expr = Arc::new(ScalarFunctionExpr::try_new(
        Arc::new(observe),
        vec![Arc::new(Column::new(
            win_schema.field(rn_col_index).name(),
            rn_col_index,
        ))],
        &win_schema,
        Arc::default(),
    )?);
    let projector = ProjectionExprs::new([ProjectionExpr::new(observe_expr, "rn")])
        .make_projector(&win_schema)?;
    let result_schema = Arc::clone(projector.output_schema());
    pipeline.sink = Sink::Window {
        sink,
        result_operators: vec![Operator::Projection(projector)],
        post_sort: None,
    };
    pipeline.sink_capacity = AGGREGATE_RESULT_CAPACITY;
    Ok(ObservedWindow {
        plan: MorselExec::new(pipeline, result_schema),
        scans,
        finalizing,
        resume,
        results,
    })
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn window_result_waits_for_finalization_and_cleans_up() -> Result<()> {
    let ObservedWindow {
        plan,
        mut scans,
        mut finalizing,
        resume,
        mut results,
    } = observed_window(None).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    let seen = observe_n(&mut scans, INPUT_BATCHES).await;
    assert_eq!(seen.len(), INPUT_BATCHES);
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Empty),
        "window result pipeline started before finalization"
    );
    assert!(pool.reserved() > 0);

    resume.add_permits(1);
    let mut total_rows = 0;
    while let Some(batch) = timeout(DEADLINE, stream.next()).await.unwrap() {
        let batch = batch?;
        assert!(batch.num_rows() <= 4);
        total_rows += batch.num_rows();
    }
    assert_eq!(total_rows, INPUT_BATCHES);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("window_finalizations"))
            .map_or(0, |v| v.as_usize()),
        1
    );
    drop(stream);
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn dropping_window_before_finalization_never_starts_result_and_frees_memory()
-> Result<()> {
    let ObservedWindow {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_window(None).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    assert!(futures::poll!(stream.next()).is_pending());
    assert_eq!(
        timeout(DEADLINE, finalizing.recv()).await.unwrap(),
        Some(())
    );
    drop(stream);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("window_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn window_worker_error_skips_finalization_and_frees_memory() -> Result<()> {
    let ObservedWindow {
        plan,
        mut finalizing,
        mut results,
        scans: _scans,
        ..
    } = observed_window(Some(3)).await?;
    let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(1024 * 1024));
    let ctx = task_with_pool_and_batch_size(Arc::clone(&pool), 4)?;
    let pipeline = Arc::downgrade(&plan.pipeline);
    let mut stream = plan.execute(0, ctx)?;
    let error = timeout(DEADLINE, stream.next())
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert!(error.to_string().contains("test morsel failure"), "{error}");
    assert!(timeout(DEADLINE, stream.next()).await.unwrap().is_none());
    assert_eq!(pool.reserved(), 0);
    assert_eq!(
        plan.metrics()
            .and_then(|m| m.sum_by_name("window_finalizations"))
            .map_or(0, |v| v.as_usize()),
        0
    );
    drop(stream);
    drop(plan);
    assert_workers_stopped(&pipeline).await;
    assert_eq!(
        finalizing.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    assert_eq!(
        results.try_recv(),
        Err(mpsc::error::TryRecvError::Disconnected)
    );
    Ok(())
}

#[cfg(feature = "sql")]
#[tokio::test]
async fn window_out_of_core_paths_hit_ingest_recursive_split_and_sorted_fallback()
-> Result<()> {
    use crate::execution::SessionStateBuilder;
    use crate::execution::context::SessionContext;
    use arrow::array::{Int64Array, StringArray};
    use datafusion_common::hash_utils::{RandomState, create_hashes};
    use datafusion_execution::config::SessionConfig;
    use datafusion_execution::disk_manager::{DiskManagerBuilder, DiskManagerMode};
    use datafusion_execution::runtime_env::RuntimeEnvBuilder;
    use datafusion_physical_plan::collect;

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
        Field::new("pad", DataType::Utf8, false),
    ]));
    let pad_str = "x".repeat(160);

    let make_table = |keys: &[i64]| -> Result<Arc<MemTable>> {
        let mut batches = Vec::new();
        for rep in 0..3i64 {
            for chunk in keys.chunks(256) {
                let mut ks = Vec::with_capacity(chunk.len());
                let mut os = Vec::with_capacity(chunk.len());
                let mut pads = Vec::with_capacity(chunk.len());
                for (j, &k) in chunk.iter().enumerate() {
                    ks.push(Some(k));
                    os.push((j as i64 * 17 + rep * 7) % 1000);
                    pads.push(format!("{pad_str}_{rep}_{j:04}"));
                }
                batches.push(RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![
                        Arc::new(Int64Array::from(ks)),
                        Arc::new(Int64Array::from(os)),
                        Arc::new(StringArray::from(pads)),
                    ],
                )?);
            }
        }
        Ok(Arc::new(MemTable::try_new(
            Arc::clone(&schema),
            vec![batches],
        )?))
    };

    let run_query = |table: Arc<MemTable>| async move {
        let pool: Arc<dyn MemoryPool> = Arc::new(GreedyMemoryPool::new(256 * 1024));
        let mut config = SessionConfig::new()
            .with_target_partitions(2)
            .with_batch_size(256);
        config.options_mut().execution.morsel_mode = MorselMode::Required;
        config.options_mut().execution.sort_spill_reservation_bytes = 32 * 1024;
        let runtime = RuntimeEnvBuilder::new()
            .with_memory_pool(Arc::clone(&pool))
            .with_disk_manager_builder(
                DiskManagerBuilder::default().with_mode(DiskManagerMode::OsTmpDirectory),
            )
            .build_arc()?;
        let state = SessionStateBuilder::new_with_default_features()
            .with_config(config)
            .with_runtime_env(runtime)
            .with_query_planner(Arc::new(MorselQueryPlanner::new(
                NonZeroUsize::new(2).unwrap(),
            )))
            .build();
        let ctx = SessionContext::new_with_state(state);
        ctx.register_table("t", table)?;
        let plan = ctx
            .sql(
                "SELECT k, o, pad, ROW_NUMBER() OVER (PARTITION BY k ORDER BY o, pad) AS rn FROM t",
            )
            .await?
            .create_physical_plan()
            .await?;
        let batches = collect(plan, ctx.task_ctx()).await?;
        assert!(!batches.is_empty());
        assert_eq!(pool.reserved(), 0);
        Ok::<_, datafusion_common::DataFusionError>(())
    };

    // Case 1: L0-colliding, L1-spread keys -> hits ingestion spill + recursive radix split.
    let ingest_before = window::TEST_INGEST_SPILL_COUNT.load(Ordering::Relaxed);
    let split_before = window::TEST_RECURSIVE_SPLIT_COUNT.load(Ordering::Relaxed);
    let l0_keys = mine_keys(1_500, false)?;
    run_query(make_table(&l0_keys)?).await?;
    assert!(
        window::TEST_INGEST_SPILL_COUNT.load(Ordering::Relaxed) > ingest_before,
        "expected ingestion-time spill in WindowPartitionStore::push_permuted_batch"
    );
    assert!(
        window::TEST_RECURSIVE_SPLIT_COUNT.load(Ordering::Relaxed) > split_before,
        "expected recursive radix split in finalize_spilled_partition"
    );

    // Case 2: L0+L1 colliding keys -> hits ingestion spill + finalize_sorted_spill_fallback.
    let ingest_before2 = window::TEST_INGEST_SPILL_COUNT.load(Ordering::Relaxed);
    let fallback_before = window::TEST_SORTED_FALLBACK_COUNT.load(Ordering::Relaxed);
    let l01_keys = mine_keys(1_024, true)?;
    run_query(make_table(&l01_keys)?).await?;
    assert!(
        window::TEST_INGEST_SPILL_COUNT.load(Ordering::Relaxed) > ingest_before2,
        "expected ingestion-time spill for L0+L1 colliding keys"
    );
    assert!(
        window::TEST_SORTED_FALLBACK_COUNT.load(Ordering::Relaxed) > fallback_before,
        "expected finalize_sorted_spill_fallback for L0+L1 colliding keys"
    );

    Ok(())
}

#[test]
fn estimated_cardinality_choose_build_side_byte_size_tiebreak_and_absent() {
    use datafusion_common::stats::Precision;
    use hash_join::BuildSide;
    use planner::{EstimatedCardinality, SideBuildInfo, choose_build_side};

    let plain = SideBuildInfo::default();
    let stage = SideBuildInfo {
        is_stage: true,
        ..Default::default()
    };

    // Smaller build byte cost wins even when `num_rows` is larger.
    let narrow_many = EstimatedCardinality::exact(1_000, 4_000);
    let wide_few = EstimatedCardinality::exact(200, 100_000);
    assert_eq!(
        choose_build_side(narrow_many, wide_few, plain, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(wide_few, narrow_many, plain, plain),
        BuildSide::Right
    );

    // Equal `total_byte_size` breaks ties by `num_rows`.
    let fewer_rows = EstimatedCardinality::exact(50, 4_000);
    let more_rows = EstimatedCardinality::exact(500, 4_000);
    assert_eq!(
        choose_build_side(fewer_rows, more_rows, plain, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(more_rows, fewer_rows, plain, plain),
        BuildSide::Right
    );

    // When `total_byte_size` is `Precision::Absent`, fall back to `num_rows`.
    let rows_only_small = EstimatedCardinality {
        num_rows: Precision::Inexact(100),
        total_byte_size: Precision::Absent,
    };
    let rows_only_large = EstimatedCardinality {
        num_rows: Precision::Inexact(10_000),
        total_byte_size: Precision::Absent,
    };
    assert_eq!(
        choose_build_side(rows_only_small, rows_only_large, plain, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(rows_only_large, rows_only_small, plain, plain),
        BuildSide::Right
    );

    // Exact empty side always wins over non-empty or absent side.
    assert_eq!(
        choose_build_side(
            EstimatedCardinality::empty(),
            EstimatedCardinality::absent(),
            plain,
            plain,
        ),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(
            EstimatedCardinality::absent(),
            EstimatedCardinality::empty(),
            plain,
            plain,
        ),
        BuildSide::Right
    );

    // Absent estimates on either/both sides fall back deterministically with zero regression.
    assert_eq!(
        choose_build_side(
            EstimatedCardinality::absent(),
            EstimatedCardinality::absent(),
            plain,
            plain,
        ),
        BuildSide::Right
    );
    assert_eq!(
        choose_build_side(
            EstimatedCardinality::absent(),
            EstimatedCardinality::absent(),
            plain,
            stage,
        ),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(
            EstimatedCardinality::exact(100, 800),
            EstimatedCardinality::absent(),
            plain,
            plain,
        ),
        BuildSide::Right
    );

    // Exact small stage (e.g. ungrouped agg / exact Limit) beats a larger non-stage
    // even within 2x, while an inexact stage (grouped agg) keeps the 2x cross-stage
    // dynamic filter preference.
    let exact_stage = EstimatedCardinality {
        num_rows: Precision::Exact(10),
        total_byte_size: Precision::Inexact(160),
    };
    let non_stage_close = EstimatedCardinality::exact(15, 240);
    assert_eq!(
        choose_build_side(exact_stage, non_stage_close, stage, plain),
        BuildSide::Left
    );
    let inexact_stage = EstimatedCardinality::inexact(1_000, 16_000);
    let non_stage_within_2x = EstimatedCardinality::exact(1_500, 24_000);
    assert_eq!(
        choose_build_side(inexact_stage, non_stage_within_2x, stage, plain),
        BuildSide::Right
    );
    let non_stage_much_larger = EstimatedCardinality::exact(10_000, 160_000);
    assert_eq!(
        choose_build_side(inexact_stage, non_stage_much_larger, stage, plain),
        BuildSide::Left
    );

    // Hysteresis: a nested-join pipeline whose base source is smaller than
    // `other` requires >= 2x advantage; when flipping it would trap a larger
    // base fact scan inside a nested build it requires >= 6x (exact NDV) or
    // >= 8x (heuristic); and it never flips over a flat side filtered by an
    // unresolved scalar subquery.
    let nested_smaller_src = SideBuildInfo {
        has_nested_join: true,
        probe_source_cost: Some(100_000),
        ..Default::default()
    };
    let nested_larger_src_exact = SideBuildInfo {
        has_nested_join: true,
        probe_source_cost: Some(1_000_000),
        ..Default::default()
    };
    let nested_larger_src_heur = SideBuildInfo {
        has_nested_join: true,
        is_heuristic_estimate: true,
        probe_source_cost: Some(1_000_000),
        ..Default::default()
    };
    let flat_sq = SideBuildInfo {
        is_heuristic_estimate: true,
        has_scalar_subquery_filter: true,
        ..Default::default()
    };
    let left_small = EstimatedCardinality::inexact(1_000, 16_000); // cost 64_000
    let right_1_5x = EstimatedCardinality::exact(1_500, 24_000); // cost 96_000 (1.5x)
    let right_3x = EstimatedCardinality::exact(3_000, 48_000); // cost 192_000 (3x)
    let right_7x = EstimatedCardinality::exact(7_000, 112_000); // cost 448_000 (7x)
    let right_10x = EstimatedCardinality::exact(10_000, 160_000); // cost 640_000 (10x)
    assert_eq!(
        choose_build_side(left_small, right_1_5x, nested_smaller_src, plain),
        BuildSide::Right
    );
    assert_eq!(
        choose_build_side(left_small, right_3x, nested_smaller_src, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(left_small, right_3x, nested_larger_src_exact, plain),
        BuildSide::Right
    );
    assert_eq!(
        choose_build_side(left_small, right_7x, nested_larger_src_exact, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(left_small, right_7x, nested_larger_src_heur, plain),
        BuildSide::Right
    );
    assert_eq!(
        choose_build_side(left_small, right_10x, nested_larger_src_heur, plain),
        BuildSide::Left
    );
    assert_eq!(
        choose_build_side(left_small, right_10x, nested_larger_src_heur, flat_sq),
        BuildSide::Right
    );
}

#[test]
fn estimated_cardinality_propagation_limit_union_project_filter_and_stage() {
    use datafusion_common::stats::Precision;
    use datafusion_expr::Operator as ExprOperator;
    use datafusion_physical_expr::expressions::{
        BinaryExpr, IsNotNullExpr, IsNullExpr, in_list,
    };
    use planner::{
        EstimatedCardinality, estimate_pipeline_cardinality,
        estimate_predicate_selectivity,
    };

    let narrow = Arc::new(Schema::new(vec![Field::new("a", DataType::Int32, false)]));
    let wide = Arc::new(Schema::new(vec![
        Field::new("a", DataType::Int32, false),
        Field::new("s1", DataType::Utf8, false),
        Field::new("s2", DataType::Utf8, false),
    ]));

    // `apply_limit`: min(rows - skip, fetch) and exact zero on fetch=0 or skip>=rows.
    let base = EstimatedCardinality::exact(100, 1_600);
    assert_eq!(
        base.apply_limit(0, Some(0), &narrow),
        EstimatedCardinality::empty()
    );
    assert_eq!(
        base.apply_limit(150, Some(10), &narrow),
        EstimatedCardinality::empty()
    );
    let lim = base.apply_limit(20, Some(50), &narrow);
    assert_eq!(lim.num_rows, Precision::Exact(50));
    assert_eq!(lim.total_byte_size, Precision::Inexact(800));
    let lim_larger = base.apply_limit(20, Some(500), &narrow);
    assert_eq!(lim_larger.num_rows, Precision::Exact(80));
    let lim_absent = EstimatedCardinality::absent().apply_limit(0, Some(10), &narrow);
    assert_eq!(lim_absent.num_rows, Precision::Inexact(10));

    // `add` (Union): sums exact/inexact and propagates Absent.
    let sum_exact =
        EstimatedCardinality::exact(10, 80).add(EstimatedCardinality::exact(25, 200));
    assert_eq!(sum_exact, EstimatedCardinality::exact(35, 280));
    let sum_mixed =
        EstimatedCardinality::exact(10, 80).add(EstimatedCardinality::inexact(25, 200));
    assert_eq!(sum_mixed, EstimatedCardinality::inexact(35, 280));
    let sum_absent =
        EstimatedCardinality::exact(10, 80).add(EstimatedCardinality::absent());
    assert_eq!(sum_absent, EstimatedCardinality::absent());

    // `project`: preserves num_rows and scales byte size with schema width.
    let proj_narrow = EstimatedCardinality::exact(100, 5_200).project(&wide, &narrow);
    assert_eq!(proj_narrow.num_rows, Precision::Exact(100));
    assert!(proj_narrow.total_byte_size.get_value().unwrap() < &1_000);

    // Filter selectivity heuristics: equality, bounded range, IN, IS NULL / NOT NULL,
    // literal false, and contradictory equalities.
    let col_a: Arc<dyn PhysicalExpr> = Arc::new(Column::new("a", 0));
    let lit1: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Int32(Some(1))));
    let lit2: Arc<dyn PhysicalExpr> = Arc::new(Literal::new(ScalarValue::Int32(Some(2))));
    let lit10: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Int32(Some(10))));

    let eq1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_a),
        ExprOperator::Eq,
        Arc::clone(&lit1),
    ));
    let eq2: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_a),
        ExprOperator::Eq,
        Arc::clone(&lit2),
    ));
    let ge1: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_a),
        ExprOperator::GtEq,
        Arc::clone(&lit1),
    ));
    let le10: Arc<dyn PhysicalExpr> = Arc::new(BinaryExpr::new(
        Arc::clone(&col_a),
        ExprOperator::LtEq,
        Arc::clone(&lit10),
    ));
    let range: Arc<dyn PhysicalExpr> =
        Arc::new(BinaryExpr::new(Arc::clone(&ge1), ExprOperator::And, le10));
    let contra: Arc<dyn PhysicalExpr> =
        Arc::new(BinaryExpr::new(Arc::clone(&eq1), ExprOperator::And, eq2));
    let in_list_expr: Arc<dyn PhysicalExpr> = in_list(
        Arc::clone(&col_a),
        vec![Arc::clone(&lit1), Arc::clone(&lit2)],
        &false,
        narrow.as_ref(),
    )
    .unwrap();
    let is_null: Arc<dyn PhysicalExpr> = Arc::new(IsNullExpr::new(Arc::clone(&col_a)));
    let is_not_null: Arc<dyn PhysicalExpr> =
        Arc::new(IsNotNullExpr::new(Arc::clone(&col_a)));
    let lit_false: Arc<dyn PhysicalExpr> =
        Arc::new(Literal::new(ScalarValue::Boolean(Some(false))));

    assert!((estimate_predicate_selectivity(&eq1, 0.20) - 0.15).abs() < 1e-9);
    assert!((estimate_predicate_selectivity(&ge1, 0.20) - 0.33).abs() < 1e-9);
    assert!((estimate_predicate_selectivity(&range, 0.20) - 0.20).abs() < 1e-9);
    assert!((estimate_predicate_selectivity(&in_list_expr, 0.20) - 0.20).abs() < 1e-9);
    assert!((estimate_predicate_selectivity(&is_null, 0.20) - 0.05).abs() < 1e-9);
    assert!((estimate_predicate_selectivity(&is_not_null, 0.20) - 0.95).abs() < 1e-9);
    assert_eq!(estimate_predicate_selectivity(&contra, 0.20), 0.0);
    assert_eq!(estimate_predicate_selectivity(&lit_false, 0.20), 0.0);

    // `StageSource` with a downstream `Filter` propagates selectivity (fixing
    // old behavior where `Source::Stage` ignored post-stage filters).
    let stage_spec = StageSpec {
        id: StageId(0),
        label: "stage_0".into(),
        pipeline: Arc::new(Pipeline {
            source: Source::Memory(MemorySource {
                table: "t".into(),
                batches: vec![],
                projection: None,
                schema: Arc::clone(&narrow),
            }),
            operators: vec![],
            workers: NonZeroUsize::new(1).unwrap(),
            sink: Sink::Result,
            sink_capacity: 2,
        }),
        output_schema: Arc::clone(&narrow),
        estimate: EstimatedCardinality::exact(10_000, 40_000),
        col_domains: vec![None],
        is_heuristic_estimate: false,
        dependencies: vec![],
        spill_budget_bytes: None,
    };
    let stage_src = Source::Stage(StageSource {
        stage_id: StageId(0),
        schema: Arc::clone(&narrow),
        ordered: false,
    });
    let stage_filtered = estimate_pipeline_cardinality(
        &stage_src,
        &[Operator::Filter {
            predicate: eq1,
            projection: None,
        }],
        &[stage_spec],
        0.20,
    );
    assert_eq!(stage_filtered.num_rows, Precision::Inexact(1_500));
    assert_eq!(stage_filtered.total_byte_size, Precision::Inexact(6_000));
}
