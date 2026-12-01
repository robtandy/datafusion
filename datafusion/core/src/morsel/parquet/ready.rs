// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use datafusion_datasource::morsel::{Morsel, MorselPlanner, PendingMorselPlanner};
use datafusion_physical_plan::metrics::Count;
use parking_lot::Mutex;
use tokio::sync::{Notify, Semaphore, watch};

use super::BulkFilterPlan;
use super::RunMetrics;

pub(super) fn channel(
    capacity: usize,
    measurement: Option<Arc<RunMetrics>>,
    claimed: Count,
    bulk_filter: Option<Arc<BulkFilterPlan>>,
) -> (Publisher, Phase2Queue, ReadyReaders) {
    let (cancel_tx, cancel_rx) = watch::channel(false);
    let queue = Arc::new(Queue {
        inner: Mutex::new(QueueInner {
            readers: VecDeque::with_capacity(capacity),
            phase2: VecDeque::with_capacity(capacity),
            producers_open: true,
            pending_filter_rgs: 0,
            cancelled: false,
        }),
        slots: Semaphore::new(capacity),
        available: Semaphore::new(0),
        phase2_available: Semaphore::new(0),
        cancelled: AtomicBool::new(false),
        cancel_tx,
        cancel_rx,
        wake: OnceLock::new(),
        measurement,
        claimed,
        bulk_filter,
    });
    (
        Publisher(Arc::clone(&queue)),
        Phase2Queue(Arc::clone(&queue)),
        ReadyReaders(queue),
    )
}

struct QueueInner {
    // Queued entries never hold an `Arc<Queue>` so aborting a run with
    // unconsumed items cannot create a reference cycle that pins `RunMetrics`.
    readers: VecDeque<QueuedWork>,
    phase2: VecDeque<PendingMorselPlanner>,
    producers_open: bool,
    pending_filter_rgs: usize,
    cancelled: bool,
}

struct Queue {
    inner: Mutex<QueueInner>,
    slots: Semaphore,
    available: Semaphore,
    phase2_available: Semaphore,
    cancelled: AtomicBool,
    cancel_tx: watch::Sender<bool>,
    cancel_rx: watch::Receiver<bool>,
    wake: OnceLock<Arc<Notify>>,
    measurement: Option<Arc<RunMetrics>>,
    claimed: Count,
    bulk_filter: Option<Arc<BulkFilterPlan>>,
}

impl Queue {
    fn maybe_close(&self, inner: &QueueInner) {
        if inner.cancelled || (!inner.producers_open && inner.pending_filter_rgs == 0) {
            self.available.close();
            self.phase2_available.close();
            if let Some(wake) = self.wake.get() {
                wake.notify_waiters();
            }
        }
    }

    fn cancel(&self) {
        let mut inner = self.inner.lock();
        if inner.cancelled {
            return;
        }
        inner.cancelled = true;
        self.cancelled.store(true, Ordering::Release);
        let _ = self.cancel_tx.send_replace(true);
        let dropped_readers = inner.readers.len();
        inner.readers.clear();
        inner.phase2.clear();
        if let Some(run) = &self.measurement {
            for _ in 0..dropped_readers {
                run.ready.pop_estimate();
            }
        }
        self.slots.close();
        self.available.close();
        self.phase2_available.close();
        if let Some(wake) = self.wake.get() {
            wake.notify_waiters();
        }
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }

    fn cancel_rx(&self) -> watch::Receiver<bool> {
        self.cancel_rx.clone()
    }

    fn push_ready(&self, inner: &mut QueueInner, item: QueuedWork, bytes: usize) {
        if let Some(run) = &self.measurement {
            run.ready.push_estimate(bytes);
        }
        inner.readers.push_back(item);
        self.available.add_permits(1);
        if let Some(wake) = self.wake.get() {
            wake.notify_one();
        }
    }
}

/// RAII token for one slot held outside [`Queue`] by a worker or Phase-2 task.
pub(in crate::morsel) struct SlotPermit(Option<Arc<Queue>>);

impl SlotPermit {
    fn new(queue: Arc<Queue>) -> Self {
        Self(Some(queue))
    }

    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for SlotPermit {
    fn drop(&mut self) {
        if let Some(queue) = self.0.take() {
            queue.slots.add_permits(1);
        }
    }
}

/// RAII token tracking a filtered row group held outside [`Queue`] whose
/// `RowFilter` or Phase-2 I/O has not yet published its final decode morsel.
pub(in crate::morsel) struct FilterRgGuard(Option<Arc<Queue>>);

impl FilterRgGuard {
    fn new(queue: Arc<Queue>) -> Self {
        Self(Some(queue))
    }

    fn disarm(mut self) {
        self.0 = None;
    }
}

impl Drop for FilterRgGuard {
    fn drop(&mut self) {
        if let Some(queue) = self.0.take() {
            let mut inner = queue.inner.lock();
            inner.pending_filter_rgs = inner.pending_filter_rgs.saturating_sub(1);
            queue.maybe_close(&inner);
        }
    }
}

enum QueuedWork {
    Morsel {
        morsel: Box<dyn Morsel>,
        count_claim: bool,
    },
    FilterStep {
        planner: Box<dyn MorselPlanner>,
        count_claim: bool,
    },
}

pub(in crate::morsel) enum ClaimedWork {
    Morsel {
        morsel: Box<dyn Morsel>,
        count_claim: bool,
    },
    FilterStep {
        planner: Box<dyn MorselPlanner>,
        permit: SlotPermit,
        filter_guard: FilterRgGuard,
        count_claim: bool,
    },
}

pub(super) struct Phase2Task {
    pub(super) io: PendingMorselPlanner,
    pub(super) permit: SlotPermit,
    pub(super) filter_guard: FilterRgGuard,
}

// The file lanes share one publisher, so dropping it marks producers closed
// only after all lanes have exited. Workers and Phase-2 I/O tasks still drain
// any in-flight work before channels close.
pub(super) struct Publisher(Arc<Queue>);

impl Publisher {
    pub(super) fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    pub(super) fn cancel_rx(&self) -> watch::Receiver<bool> {
        self.0.cancel_rx()
    }

    pub(super) async fn send(&self, morsel: Box<dyn Morsel>) -> bool {
        if self.0.is_cancelled() {
            return false;
        }
        let Ok(slot) = self.0.slots.acquire().await else {
            return false;
        };
        let bytes = morsel.buffered_bytes_estimate();
        let mut inner = self.0.inner.lock();
        if inner.cancelled {
            return false;
        }
        self.0.push_ready(
            &mut inner,
            QueuedWork::Morsel {
                morsel,
                count_claim: true,
            },
            bytes,
        );
        slot.forget();
        true
    }

    pub(super) async fn send_filter(&self, planner: Box<dyn MorselPlanner>) -> bool {
        if self.0.is_cancelled() {
            return false;
        }
        let Ok(slot) = self.0.slots.acquire().await else {
            return false;
        };
        let bytes = planner.buffered_bytes_estimate();
        let mut inner = self.0.inner.lock();
        if inner.cancelled {
            return false;
        }
        inner.pending_filter_rgs += 1;
        self.0.push_ready(
            &mut inner,
            QueuedWork::FilterStep {
                planner,
                count_claim: true,
            },
            bytes,
        );
        slot.forget();
        true
    }
}

impl Drop for Publisher {
    fn drop(&mut self) {
        let mut inner = self.0.inner.lock();
        inner.producers_open = false;
        self.0.maybe_close(&inner);
    }
}

#[derive(Clone)]
pub(super) struct Phase2Queue(Arc<Queue>);

impl Phase2Queue {
    pub(super) fn is_cancelled(&self) -> bool {
        self.0.is_cancelled()
    }

    pub(super) fn cancel_rx(&self) -> watch::Receiver<bool> {
        self.0.cancel_rx()
    }

    pub(super) async fn claim(&self) -> Option<Phase2Task> {
        if self.0.is_cancelled() {
            return None;
        }
        if let Ok(item) = self.0.phase2_available.acquire().await {
            item.forget();
        }
        let mut inner = self.0.inner.lock();
        if inner.cancelled {
            return None;
        }
        let io = inner.phase2.pop_front()?;
        Some(Phase2Task {
            io,
            permit: SlotPermit::new(Arc::clone(&self.0)),
            filter_guard: FilterRgGuard::new(Arc::clone(&self.0)),
        })
    }

    pub(super) fn publish_morsel(
        &self,
        morsel: Box<dyn Morsel>,
        permit: SlotPermit,
        filter_guard: FilterRgGuard,
    ) {
        let bytes = morsel.buffered_bytes_estimate();
        {
            let mut inner = self.0.inner.lock();
            if inner.cancelled {
                return;
            }
            self.0.push_ready(
                &mut inner,
                QueuedWork::Morsel {
                    morsel,
                    count_claim: false,
                },
                bytes,
            );
            permit.disarm();
        }
        // Drop guard after enqueuing so closing `available` happens only once
        // the decode-only morsel is visible to workers.
        drop(filter_guard);
    }

    pub(super) fn publish_filter(
        &self,
        planner: Box<dyn MorselPlanner>,
        permit: SlotPermit,
        filter_guard: FilterRgGuard,
    ) {
        let bytes = planner.buffered_bytes_estimate();
        let mut inner = self.0.inner.lock();
        if inner.cancelled {
            return;
        }
        self.0.push_ready(
            &mut inner,
            QueuedWork::FilterStep {
                planner,
                count_claim: false,
            },
            bytes,
        );
        permit.disarm();
        filter_guard.disarm();
    }
}

pub(in crate::morsel) enum ReadyTryClaim {
    Work(ClaimedWork),
    Pending,
    Exhausted,
}

#[derive(Clone)]
pub(in crate::morsel) struct ReadyReaders(Arc<Queue>);

impl ReadyReaders {
    pub(in crate::morsel) fn cancel(&self) {
        self.0.cancel();
    }

    pub(in crate::morsel) fn bulk_filter(&self) -> Option<&Arc<BulkFilterPlan>> {
        self.0.bulk_filter.as_ref()
    }

    pub(in crate::morsel) fn attach_wake(&self, wake: &Arc<Notify>) {
        let _ = self.0.wake.set(Arc::clone(wake));
        let inner = self.0.inner.lock();
        if inner.cancelled
            || !inner.readers.is_empty()
            || (!inner.producers_open && inner.pending_filter_rgs == 0)
        {
            wake.notify_waiters();
        }
    }

    pub(in crate::morsel) fn try_claim(&self) -> ReadyTryClaim {
        let work = {
            let mut inner = self.0.inner.lock();
            if inner.cancelled {
                return ReadyTryClaim::Exhausted;
            }
            match inner.readers.pop_front() {
                Some(work) => {
                    if let Some(run) = &self.0.measurement {
                        run.ready.pop_estimate();
                    }
                    work
                }
                None => {
                    return if !inner.producers_open && inner.pending_filter_rgs == 0 {
                        ReadyTryClaim::Exhausted
                    } else {
                        ReadyTryClaim::Pending
                    };
                }
            }
        };
        if let Ok(item) = self.0.available.try_acquire() {
            item.forget();
        }
        match work {
            QueuedWork::Morsel {
                morsel,
                count_claim,
            } => {
                self.0.slots.add_permits(1);
                if count_claim {
                    self.0.claimed.add(1);
                }
                ReadyTryClaim::Work(ClaimedWork::Morsel {
                    morsel,
                    count_claim,
                })
            }
            QueuedWork::FilterStep {
                planner,
                count_claim,
            } => {
                if count_claim {
                    self.0.claimed.add(1);
                }
                ReadyTryClaim::Work(ClaimedWork::FilterStep {
                    planner,
                    permit: SlotPermit::new(Arc::clone(&self.0)),
                    filter_guard: FilterRgGuard::new(Arc::clone(&self.0)),
                    count_claim,
                })
            }
        }
    }

    pub(in crate::morsel) async fn claim(&self) -> Option<ClaimedWork> {
        if self.0.is_cancelled() {
            return None;
        }
        if let Ok(item) = self.0.available.acquire().await {
            item.forget();
        }
        // On close there can be no more publications. Drain whatever remains
        // without permits, including racing any peers that already took one,
        // unless cancelled early.
        let work = {
            let mut inner = self.0.inner.lock();
            if inner.cancelled {
                return None;
            }
            let work = inner.readers.pop_front()?;
            if let Some(run) = &self.0.measurement {
                run.ready.pop_estimate();
            }
            work
        };
        match work {
            QueuedWork::Morsel {
                morsel,
                count_claim,
            } => {
                self.0.slots.add_permits(1);
                if count_claim {
                    self.0.claimed.add(1);
                }
                Some(ClaimedWork::Morsel {
                    morsel,
                    count_claim,
                })
            }
            QueuedWork::FilterStep {
                planner,
                count_claim,
            } => {
                if count_claim {
                    self.0.claimed.add(1);
                }
                Some(ClaimedWork::FilterStep {
                    planner,
                    permit: SlotPermit::new(Arc::clone(&self.0)),
                    filter_guard: FilterRgGuard::new(Arc::clone(&self.0)),
                    count_claim,
                })
            }
        }
    }

    pub(in crate::morsel) fn submit_phase2(
        &self,
        io: PendingMorselPlanner,
        permit: SlotPermit,
        filter_guard: FilterRgGuard,
    ) {
        let mut inner = self.0.inner.lock();
        if inner.cancelled {
            return;
        }
        inner.phase2.push_back(io);
        permit.disarm();
        filter_guard.disarm();
        self.0.phase2_available.add_permits(1);
    }
}
