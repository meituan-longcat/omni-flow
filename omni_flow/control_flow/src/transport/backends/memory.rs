//! In-process fault injection and manual delivery over the native ingress core.
use super::registry::{DispatchResult, HandlerRegistry};
use crate::support::worker::WorkerPool;
use crate::execution::invocation::CancellationToken;
use crate::protocol::{Event, RequestKey};
use crate::support::promise::{promise, Promise, Resolver};
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, OnceLock,
};
use std::task::{Context, Poll};
use std::time::Duration;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct FaultPlan {
    pub drop_attempts: HashMap<String, i64>,
    pub duplicate_deliveries: HashMap<String, i64>,
    pub delay_seconds: HashMap<String, f64>,
}
impl Default for FaultPlan {
    fn default() -> Self {
        Self {
            drop_attempts: HashMap::new(),
            duplicate_deliveries: HashMap::new(),
            delay_seconds: HashMap::new(),
        }
    }
}
pub type Delivery = Arc<dyn Fn(&CancellationToken) -> Result<DispatchResult> + Send + Sync>;
pub type AsyncDelivery = Arc<
    dyn Fn(CancellationToken, super::registry::RetirementObserver) -> super::registry::RegistryFuture<'static, DispatchResult>
        + Send
        + Sync,
>;
#[derive(Clone)]
enum DeliveryKind {
    Sync(Delivery),
    Async(AsyncDelivery),
}
struct Pending {
    event: Event,
    delivery: DeliveryKind,
    ready: Mutex<Option<Resolver<Result<()>>>>,
    cancellation: CancellationToken,
    manual: bool,
    physical: Arc<super::inflight::InflightOwner>,
}
struct State {
    pending: Vec<Arc<Pending>>,
    history: VecDeque<(String, usize, String)>,
    dropped: usize,
}
pub struct MemoryTransport {
    pub handlers: Arc<HandlerRegistry>,
    pub(crate) execution: Mutex<Option<Arc<super::memory_engine::MemoryExecutionHub>>>,
    fault_plan: FaultPlan,
    manual: AtomicBool,
    capacity: usize,
    state: Mutex<State>,
    inflight: super::inflight::InflightLedger,
    retry_interval: Mutex<Duration>,
}
fn workers(control: bool) -> Result<&'static WorkerPool> {
    static BUSINESS: OnceLock<Result<WorkerPool>> = OnceLock::new();
    static CONTROL: OnceLock<Result<WorkerPool>> = OnceLock::new();
    let pool = if control {
        CONTROL.get_or_init(|| WorkerPool::new(8, "memory-control"))
    } else {
        BUSINESS.get_or_init(|| WorkerPool::new(16, "memory-delivery"))
    };
    pool.as_ref().map_err(Clone::clone)
}
impl MemoryTransport {
    pub fn new(
        handlers: Arc<HandlerRegistry>,
        fault_plan: FaultPlan,
        manual: bool,
        capacity: usize,
    ) -> Result<Arc<Self>> {
        Ok(Arc::new(Self {
            handlers,
            execution: Mutex::new(None),
            fault_plan,
            manual: AtomicBool::new(manual),
            capacity,
            state: Mutex::new(State {
                pending: vec![],
                history: VecDeque::new(),
                dropped: 0,
            }),
            inflight: Default::default(),
            retry_interval: Mutex::new(Duration::from_millis(5)),
        }))
    }
    pub fn set_manual(&self, manual: bool) {
        self.manual.store(manual, Ordering::Release);
    }
    pub fn manual(&self) -> bool {
        self.manual.load(Ordering::Acquire)
    }
    pub fn set_retry_interval(&self, interval: Duration) {
        *self.retry_interval.lock().unwrap() = interval;
    }
    pub fn history(&self) -> Vec<(String, usize, String)> {
        self.state.lock().unwrap().history.iter().cloned().collect()
    }
    pub fn history_capacity(&self) -> usize {
        self.capacity
    }
    pub fn history_dropped(&self) -> usize {
        self.state.lock().unwrap().dropped
    }
    pub fn clear_history(&self) {
        let mut state = self.state.lock().unwrap();
        state.history.clear();
        state.dropped = 0;
    }
    fn record(&self, entry: (String, usize, String)) {
        let mut state = self.state.lock().unwrap();
        if state.history.len() == self.capacity {
            state.dropped += 1;
            if self.capacity > 0 {
                state.history.pop_front();
            }
        }
        if self.capacity > 0 {
            state.history.push_back(entry);
        }
    }
    pub fn pending_ids(&self) -> Vec<String> {
        self.state
            .lock()
            .unwrap()
            .pending
            .iter()
            .map(|entry| entry.event.message_id().to_owned())
            .collect()
    }
    pub fn send(self: &Arc<Self>, event: Event, delivery: Delivery) -> Result<MemorySend> {
        self.send_inner(event, DeliveryKind::Sync(delivery))
    }
    pub fn send_async(
        self: &Arc<Self>,
        event: Event,
        delivery: AsyncDelivery,
    ) -> Result<MemorySend> {
        self.send_inner(event, DeliveryKind::Async(delivery))
    }
    fn send_inner(self: &Arc<Self>, event: Event, delivery: DeliveryKind) -> Result<MemorySend> {
        event.validate()?;
        let (ready, future) = promise();
        let request = event.request().clone();
        let pending = Arc::new(Pending {
            event,
            delivery,
            ready: Mutex::new(Some(ready)),
            cancellation: Default::default(),
            manual: self.manual(),
            physical: self.inflight.owner(&request),
        });
        if pending.manual {
            self.state.lock().unwrap().pending.push(pending.clone());
        } else if let Err(error) = self.schedule(pending.clone()) {
            return Err(error);
        }
        Ok(MemorySend {
            future,
            cancellation: (!pending.manual).then(|| pending.cancellation.clone()),
        })
    }
    fn schedule(self: &Arc<Self>, entry: Arc<Pending>) -> Result<()> {
        let this = self.clone();
        let dependencies = vec![
            super::registry::delivery_dependency(&entry.event),
            super::registry::bootstrap_dependency(entry.event.request()),
        ];
        let asynchronous = matches!(entry.delivery, DeliveryKind::Async(_));
        let control = !matches!(entry.event, Event::DataEvent(_) | Event::DataEventBatch(_));
        let operation = async move {
            let outcome = crate::support::task::catch_result(
                async {
                    loop {
                        if entry.cancellation.is_cancelled() {
                            return Err(Error::Settled);
                        }
                        match this.deliver_async(&entry).await {
                            Err(Error::ResourceBusy(_) | Error::RpcBusy(_)) => {
                                let delay = *this.retry_interval.lock().unwrap();
                                this.handlers
                                    .wait_capacity_async(
                                        matches!(entry.event, Event::DataEvent(_) | Event::DataEventBatch(_))
                                            .then_some(entry.event.request()),
                                        delay,
                                        &entry.cancellation,
                                    )
                                    .await?;
                            }
                            outcome => return outcome,
                        }
                    }
                },
                "in-memory delivery panicked",
            )
            .await;
            let ready = entry.ready.lock().unwrap().take();
            // Release the physical flight and callback captures before a
            // completion can wake the original sender on another thread.
            drop(entry);
            if let Some(ready) = ready {
                ready.resolve(outcome);
            }
        };
        if asynchronous {
            crate::support::task::Task::spawn_background(operation);
            Ok(())
        } else {
            workers(control)?.submit_dependent(
                Box::new(move || crate::support::task::block_on(operation)),
                dependencies,
            )
        }
    }
    async fn deliver_async(&self, entry: &Pending) -> Result<()> {
        let message_id = entry.event.message_id();
        let drops = self
            .fault_plan
            .drop_attempts
            .get(message_id)
            .copied()
            .unwrap_or_default();
        let delay = self
            .fault_plan
            .delay_seconds
            .get(message_id)
            .copied()
            .unwrap_or_default();
        {
            let attempt = 1;
            self.record((message_id.into(), attempt, "attempt".into()));
            if delay > 0.0 && delay.is_finite() {
                let (ready, future) = promise();
                let _delay = crate::support::deadline::schedule(
                    crate::support::deadline::duration_from_seconds(delay)?,
                    move || {
                        ready.resolve(());
                    },
                )?;
                future.await;
            }
            if !entry.manual && entry.cancellation.is_cancelled() {
                return Err(Error::Settled);
            }
            if attempt as i128 <= drops as i128 {
                self.record((message_id.into(), attempt, "dropped".into()));
                return Err(Error::RpcTimeout(format!("injected dropped delivery: {message_id}")));
            }
            let duplicates = self
                .fault_plan
                .duplicate_deliveries
                .get(message_id)
                .copied()
                .unwrap_or_default();
            let mut accepted = false;
            let mut discarded = false;
            for duplicate in 0..(1i128 + duplicates as i128).max(0) {
                let outcome = match &entry.delivery {
                    DeliveryKind::Sync(delivery) => delivery(&entry.cancellation)?,
                    DeliveryKind::Async(delivery) => delivery(entry.cancellation.clone(), entry.physical.retirement_observer()).await?,
                };
                match outcome {
                    DispatchResult::Accepted(_) => accepted = true,
                    DispatchResult::DiscardedWork => discarded = true,
                }
                self.record((message_id.into(), attempt, format!("delivered:{duplicate}")));
            }
            // Only an entirely rejected delivery can retire its sender's
            // causal Work. A later discarded duplicate cannot revoke an
            // earlier accepted consumer and its original physical owner.
            return if discarded && !accepted { Err(Error::Settled) } else { Ok(()) };
        }
    }
    pub fn release_pending(
        self: &Arc<Self>,
        ids: Option<Vec<String>>,
        reverse: bool,
    ) -> Result<Promise<Result<()>>> {
        let selected = {
            let mut state = self.state.lock().unwrap();
            let selected = if let Some(ids) = ids {
                let mut selected = vec![];
                for id in ids {
                    let Some(entry) = state.pending.iter().find(|entry| {
                        entry.event.message_id() == id
                            && !selected.iter().any(|prior| Arc::ptr_eq(prior, entry))
                    }) else {
                        return Err(Error::Runtime(format!("no pending message {id:?}")));
                    };
                    selected.push(entry.clone());
                }
                selected
            } else {
                let mut selected = state.pending.clone();
                if reverse {
                    selected.reverse();
                }
                selected
            };
            state
                .pending
                .retain(|entry| !selected.iter().any(|chosen| Arc::ptr_eq(chosen, entry)));
            selected
        };
        let (ready, future) = promise();
        let this = self.clone();
        crate::support::task::Task::spawn(async move {
            let outcome = async {
                for entry in selected {
                    // A release observer is separate from the paused sender.
                    let (complete, physical) = promise();
                    let original = entry.delivery.clone();
                    let observed = Arc::new(Pending {
                        event: entry.event.clone(),
                        delivery: original,
                        ready: Mutex::new(Some(complete)),
                        cancellation: entry.cancellation.clone(),
                        manual: true,
                        physical: entry.physical.clone(),
                    });
                    this.schedule(observed)?;
                    let result = physical
                        .await
                        .ok_or_else(|| Error::Runtime("manual delivery worker stopped".into()))?;
                    let sender = entry.ready.lock().unwrap().take();
                    drop(entry);
                    if let Some(sender) = sender {
                        sender.resolve(result.clone());
                    }
                    result?;
                }
                Ok(())
            }
            .await;
            ready.resolve(outcome);
        });
        Ok(future)
    }
    pub fn count(&self, request: Option<&RequestKey>) -> usize {
        self.inflight.count(request)
    }
    pub fn flush_retirement(&self, request: &RequestKey) -> super::inflight::InflightWait {
        self.inflight.wait_retirement(request)
    }
    pub fn flush(&self, request: Option<&RequestKey>) -> super::inflight::InflightWait {
        self.inflight.wait(request)
    }
}
pub struct MemorySend {
    future: Promise<Result<()>>,
    cancellation: Option<CancellationToken>,
}
impl Future for MemorySend {
    type Output = Result<()>;
    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let outcome = Pin::new(&mut self.future).poll(context);
        if let Poll::Ready(outcome) = outcome {
            self.cancellation = None;
            Poll::Ready(
                outcome
                    .unwrap_or_else(|| Err(Error::Runtime("memory delivery owner stopped".into()))),
            )
        } else {
            Poll::Pending
        }
    }
}
impl Drop for MemorySend {
    fn drop(&mut self) {
        if let Some(cancellation) = self.cancellation.take() {
            cancellation.cancel();
        }
    }
}
