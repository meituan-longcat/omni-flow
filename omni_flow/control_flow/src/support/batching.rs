//! Fixed-worker native dynamic batching. A dedicated control coordinator keeps
//! cancellation responsive while bounded backend workers exhaust their calls.
use super::promise::{promise, Promise, Resolver};
use ahash::AHashMap;
use crate::protocol::ids::RequestKey;
use futures_util::FutureExt;
use indexmap::IndexMap;
use serde_json::{Map, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    atomic::{AtomicBool, AtomicU64, Ordering},
    mpsc, Arc, Mutex,
};
use std::task::{Context, Poll};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BatchError {
    #[error("request {0:?} is cancelled")]
    Cancelled(RequestKey),
    #[error("DynamicBatchingManager stopped")]
    Stopped,
    #[error("{0}")]
    Backend(String),
    #[error("batch resource lease release failed: {0}")]
    Release(String),
    #[error("{0}")]
    InvalidConfig(String),
}
pub type BatchResult<T> = std::result::Result<T, BatchError>;
pub type InputLease = Pin<Box<dyn Future<Output = BatchResult<()>> + Send>>;
pub type InlineLease = Box<dyn FnOnce() -> std::result::Result<BatchResult<()>, InputLease> + Send>;
pub type BatchMap = IndexMap<String, BatchInput>;
#[derive(Clone, Debug)]
pub struct BatchInput {
    pub request_key: RequestKey,
    pub meta: Value,
    pub input_params: Value,
}
pub type BatchFuture=Pin<Box<dyn Future<Output=BatchResult<()>>+Send+'static>>;
pub type BatchOutput=Arc<dyn Fn(Value)->BatchResult<()>+Send+Sync>;
pub trait BatchBackend: Send + Sync + 'static {
    fn is_async(&self) -> bool {
        false
    }
    /// Native orchestration may suspend for admission/publication/cleanup.
    /// Its original coordinator still owns active batches, cancellation and
    /// input holds. Only numerical steps may dispatch to a compute worker.
    fn execute_owned(self:Arc<Self>,_batch:IndexMap<String,BatchInput>,_emit:BatchOutput)->Option<BatchFuture> {None}

    /// Emit complete per-dispatch frames and return only after the backend's
    /// generator is exhausted, including asynchronous embedding callbacks.
    fn execute(
        &self,
        batch: IndexMap<String, BatchInput>,
        emit: &mut dyn FnMut(Value) -> BatchResult<()>,
    ) -> BatchResult<()>;
}
impl<F> BatchBackend for F
where
    F: Fn(
            IndexMap<String, BatchInput>,
            &mut dyn FnMut(Value) -> BatchResult<()>,
        ) -> BatchResult<()>
        + Send
        + Sync
        + 'static,
{
    fn execute(
        &self,
        batch: IndexMap<String, BatchInput>,
        emit: &mut dyn FnMut(Value) -> BatchResult<()>,
    ) -> BatchResult<()> {
        self(batch, emit)
    }
}
#[derive(Clone, Debug)]
pub enum DynamicBatchAdmission {
    Enqueue(Value),
    Complete(Value),
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BatchEntryState {
    Queued,
    Collected,
    Running,
    Releasing,
}
fn format_dispatch_id(manager_id: u64, seq: u64) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 32];
    let mut v = manager_id;
    for i in (0..16).rev() {
        buf[i] = HEX[(v & 0xf) as usize];
        v >>= 4;
    }
    let mut s = seq;
    for i in (16..32).rev() {
        buf[i] = HEX[(s & 0xf) as usize];
        s >>= 4;
    }
    // SAFETY: `buf` contains exclusively ASCII hex digits.
    unsafe { String::from_utf8_unchecked(buf.to_vec()) }
}

struct SharedBatchLease {
    remaining: std::sync::atomic::AtomicUsize,
    lease: Mutex<Option<InlineLease>>,
}
impl SharedBatchLease {
    fn take_if_last(&self) -> Option<InlineLease> {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.lease.lock().unwrap().take()
        } else {
            None
        }
    }
}

struct Entry {
    request: RequestKey,
    seq: u64,
    dispatch: String,
    input: BatchInput,
    result: Option<Resolver<BatchResult<Value>>>,
    grouped: Option<(Arc<GroupedBatchState>, usize)>,
    lease: Option<InputLease>,
    inline_lease: Option<InlineLease>,
    shared_lease: Option<Arc<SharedBatchLease>>,
    state: BatchEntryState,
}
struct GroupedBatchState {
    inner: parking_lot::Mutex<(
        Vec<Option<BatchResult<Value>>>,
        usize,
        Option<Resolver<Vec<BatchResult<Value>>>>,
    )>,
}
impl GroupedBatchState {
    fn new(count: usize, resolver: Resolver<Vec<BatchResult<Value>>>) -> Self {
        Self {
            inner: parking_lot::Mutex::new((
                (0..count).map(|_| None).collect(),
                count,
                Some(resolver),
            )),
        }
    }
    fn complete(&self, index: usize, value: BatchResult<Value>) {
        let resolved = {
            let mut state = self.inner.lock();
            state.0[index] = Some(value);
            state.1 -= 1;
            if state.1 == 0 {
                let results: Vec<BatchResult<Value>> = state
                    .0
                    .drain(..)
                    .map(|slot| slot.unwrap_or_else(|| Err(BatchError::Stopped)))
                    .collect();
                state.2.take().map(|resolver| (resolver, results))
            } else {
                None
            }
        };
        if let Some((resolver, results)) = resolved {
            resolver.resolve(results);
        }
    }
    fn complete_many(&self, items: impl IntoIterator<Item = (usize, BatchResult<Value>)>) {
        let resolved = {
            let mut state = self.inner.lock();
            let mut completed = 0usize;
            for (index, value) in items {
                state.0[index] = Some(value);
                completed += 1;
            }
            state.1 -= completed;
            if state.1 == 0 {
                let results: Vec<BatchResult<Value>> = state
                    .0
                    .drain(..)
                    .map(|slot| slot.unwrap_or_else(|| Err(BatchError::Stopped)))
                    .collect();
                state.2.take().map(|resolver| (resolver, results))
            } else {
                None
            }
        };
        if let Some((resolver, results)) = resolved {
            resolver.resolve(results);
        }
    }
}
fn resolve_entry_outcome(
    resolver: Option<Resolver<BatchResult<Value>>>,
    grouped: Option<(Arc<GroupedBatchState>, usize)>,
    value: BatchResult<Value>,
) {
    if let Some(resolver) = resolver {
        resolver.resolve(value);
    } else if let Some((state, index)) = grouped {
        state.complete(index, value);
    }
}
pub struct BatchSubmission {
    pub dispatch_id: String,
    result: Promise<BatchResult<Value>>,
}
/// Input ownership begins before the embedding loop accepts queue insertion.
/// Submit/reject are idempotent and cancellation/stop can retire this entry.
pub struct BatchReservation {
    inner: Arc<Inner>,
    dispatch: String,
}
impl BatchReservation {
    pub fn submit(&self) {
        let entry = self
            .inner
            .shared
            .lock()
            .unwrap()
            .reserved
            .remove(&self.dispatch);
        if let Some(entry) = entry {
            dispatch_entry(&self.inner, entry);
        }
    }
    pub fn reject(&self) {
        let entry = self
            .inner
            .shared
            .lock()
            .unwrap()
            .reserved
            .remove(&self.dispatch);
        if let Some(mut entry) = entry {
            release_entry(
                &mut entry,
                &self.inner.shared,
                &self.inner.sender,
                |error| Err(error.unwrap_or(BatchError::Stopped)),
            );
        }
    }
}
impl Drop for BatchReservation {
    fn drop(&mut self) {
        self.reject();
    }
}
impl BatchSubmission {
    pub fn is_ready(&self) -> bool {
        self.result.is_ready()
    }
}
impl Future for BatchSubmission {
    type Output = BatchResult<Value>;
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match Pin::new(&mut self.result).poll(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(result)) => Poll::Ready(result),
            Poll::Ready(None) => Poll::Ready(Err(BatchError::Stopped)),
        }
    }
}
struct Shared {
    counts: AHashMap<RequestKey, usize>,
    cancelled: ahash::AHashSet<RequestKey>,
    reserved: AHashMap<String, Entry>,
}
enum Command {
    Enqueue(Entry, Instant),
    EnqueueBatch(Vec<Entry>, Instant),
    Cancel(RequestKey),
    Frame(u64, Value),
    Complete(u64, Option<BatchError>),
    CompleteWithFrames(u64, usize, Vec<Value>, Option<BatchError>),
    Released,
    Stop(Option<Resolver<()>>),
}
struct Job {
    id: u64,
    inputs: IndexMap<String, BatchInput>,
}
struct Batch {
    dispatches: Vec<(u64, String)>,
    chunks: HashMap<String, Vec<Value>>,
}
struct Collection {
    dispatches: Vec<u64>,
    deadline: Option<Instant>,
}
struct Inner {
    sender: mpsc::Sender<Command>,
    shared: Arc<Mutex<Shared>>,
    next: AtomicU64,
    manager_id: u64,
    stopping: AtomicBool,
    coordinator: Mutex<Option<thread::JoinHandle<()>>>,
}
impl Drop for Inner {
    fn drop(&mut self) {
        let _ = self.sender.send(Command::Stop(None));
    }
}
#[derive(Clone)]
pub struct DynamicBatchingManager {
    inner: Arc<Inner>,
}
static MANAGER_IDS: AtomicU64 = AtomicU64::new(0);

impl DynamicBatchingManager {
    pub fn new(
        max_batch_size: usize,
        max_wait: Duration,
        max_concurrent_batches: usize,
        backend: Arc<dyn BatchBackend>,
    ) -> BatchResult<Self> {
        Self::new_with_options(
            max_batch_size,
            max_wait,
            max_concurrent_batches,
            false,
            backend,
        )
    }
    pub fn new_with_options(
        max_batch_size: usize,
        max_wait: Duration,
        max_concurrent_batches: usize,
        dispatch_immediately_when_idle: bool,
        backend: Arc<dyn BatchBackend>,
    ) -> BatchResult<Self> {
        if max_concurrent_batches < 1 {
            return Err(BatchError::InvalidConfig(
                "max_concurrent_batches must be >= 1".into(),
            ));
        }
        let (sender, receiver) = mpsc::channel();
        let shared = Arc::new(Mutex::new(Shared {
            counts: AHashMap::new(),
            cancelled: ahash::AHashSet::new(),
            reserved: AHashMap::new(),
        }));
        let actor_sender = sender.clone();
        let actor_shared = shared.clone();
        let coordinator = thread::Builder::new()
            .name("dynamic-batch-control".into())
            .spawn(move || {
                run_coordinator(
                    receiver,
                    actor_sender,
                    actor_shared,
                    max_batch_size.max(1),
                    max_wait,
                    max_concurrent_batches,
                    dispatch_immediately_when_idle,
                    backend,
                )
            })
            .map_err(|e| BatchError::Backend(e.to_string()))?;
        Ok(Self {
            inner: Arc::new(Inner {
                sender,
                shared,
                next: AtomicU64::new(0),
                manager_id: MANAGER_IDS.fetch_add(1, Ordering::Relaxed),
                stopping: AtomicBool::new(false),
                coordinator: Mutex::new(Some(coordinator)),
            }),
        })
    }
    pub fn enqueue_request(
        &self,
        request: RequestKey,
        meta: Value,
        input_params: Value,
        lease: Option<InputLease>,
    ) -> BatchSubmission {
        let (reservation, submission) = self.reserve_request(request, meta, input_params, lease);
        reservation.submit();
        submission
    }
    pub fn reserve_request(
        &self,
        request: RequestKey,
        meta: Value,
        input_params: Value,
        lease: Option<InputLease>,
    ) -> (BatchReservation, BatchSubmission) {
        self.reserve_request_inner(request, meta, input_params, lease, None)
    }
    pub fn reserve_request_inline_lease(
        &self,
        request: RequestKey,
        meta: Value,
        input_params: Value,
        inline_lease: InlineLease,
    ) -> (BatchReservation, BatchSubmission) {
        self.reserve_request_inner(request, meta, input_params, None, Some(inline_lease))
    }
    pub fn submit_batch_shared_lease(
        &self,
        request: RequestKey,
        items: Vec<Value>,
        inline_lease: InlineLease,
    ) -> Promise<Vec<BatchResult<Value>>> {
        let (group_resolver, group_promise) = promise();
        if items.is_empty() {
            group_resolver.resolve(Vec::new());
            return group_promise;
        }
        let count = items.len();
        let mut entries = Vec::with_capacity(count);
        let base = self.inner.next.fetch_add(count as u64, Ordering::Relaxed);
        let group = Arc::new(GroupedBatchState::new(count, group_resolver));
        let shared_lease = Arc::new(SharedBatchLease {
            remaining: std::sync::atomic::AtomicUsize::new(count),
            lease: Mutex::new(Some(inline_lease)),
        });
        for (offset, input_params) in items.into_iter().enumerate() {
            let seq = base + offset as u64;
            let dispatch = format_dispatch_id(self.inner.manager_id, seq);
            entries.push(Entry {
                request: request.clone(),
                seq,
                dispatch,
                input: BatchInput {
                    request_key: request.clone(),
                    meta: Value::Null,
                    input_params,
                },
                result: None,
                grouped: Some((group.clone(), offset)),
                lease: None,
                inline_lease: None,
                shared_lease: Some(shared_lease.clone()),
                state: BatchEntryState::Queued,
            });
        }
        {
            let mut shared = self.inner.shared.lock().unwrap();
            *shared.counts.entry(request).or_default() += count;
        }
        if self.inner.stopping.load(Ordering::Acquire) {
            for mut entry in entries {
                cancel_entry(&mut entry, &self.inner.shared, &self.inner.sender, true);
            }
            return group_promise;
        }
        if let Err(mpsc::SendError(Command::EnqueueBatch(entries, _))) = self
            .inner
            .sender
            .send(Command::EnqueueBatch(entries, Instant::now()))
        {
            for mut entry in entries {
                release_entry(&mut entry, &self.inner.shared, &self.inner.sender, |_| {
                    Err(BatchError::Stopped)
                });
            }
        }
        group_promise
    }
    pub fn submit_batch_inline_lease(
        &self,
        request: RequestKey,
        items: Vec<(Value, InlineLease)>,
    ) -> Promise<Vec<BatchResult<Value>>> {
        let (group_resolver, group_promise) = promise();
        if items.is_empty() {
            group_resolver.resolve(Vec::new());
            return group_promise;
        }
        let count = items.len();
        let mut entries = Vec::with_capacity(count);
        let base = self.inner.next.fetch_add(count as u64, Ordering::Relaxed);
        let group = Arc::new(GroupedBatchState::new(count, group_resolver));
        for (offset, (input_params, inline_lease)) in items.into_iter().enumerate() {
            let seq = base + offset as u64;
            let dispatch = format_dispatch_id(self.inner.manager_id, seq);
            entries.push(Entry {
                request: request.clone(),
                seq,
                dispatch,
                input: BatchInput {
                    request_key: request.clone(),
                    meta: Value::Null,
                    input_params,
                },
                result: None,
                grouped: Some((group.clone(), offset)),
                lease: None,
                inline_lease: Some(inline_lease),
                shared_lease: None,
                state: BatchEntryState::Queued,
            });
        }
        {
            let mut shared = self.inner.shared.lock().unwrap();
            *shared.counts.entry(request).or_default() += count;
        }
        if self.inner.stopping.load(Ordering::Acquire) {
            for mut entry in entries {
                cancel_entry(&mut entry, &self.inner.shared, &self.inner.sender, true);
            }
            return group_promise;
        }
        if let Err(mpsc::SendError(Command::EnqueueBatch(entries, _))) = self
            .inner
            .sender
            .send(Command::EnqueueBatch(entries, Instant::now()))
        {
            for mut entry in entries {
                release_entry(&mut entry, &self.inner.shared, &self.inner.sender, |_| {
                    Err(BatchError::Stopped)
                });
            }
        }
        group_promise
    }
    fn reserve_request_inner(
        &self,
        request: RequestKey,
        meta: Value,
        input_params: Value,
        lease: Option<InputLease>,
        inline_lease: Option<InlineLease>,
    ) -> (BatchReservation, BatchSubmission) {
        let seq = self.inner.next.fetch_add(1, Ordering::Relaxed);
        let dispatch = format_dispatch_id(self.inner.manager_id, seq);
        let (resolver, result) = promise();
        let entry = Entry {
            request: request.clone(),
            seq,
            dispatch: dispatch.clone(),
            input: BatchInput {
                request_key: request,
                meta,
                input_params,
            },
            result: Some(resolver),
            grouped: None,
            lease,
            inline_lease,
            shared_lease: None,
            state: BatchEntryState::Queued,
        };
        let reservation = BatchReservation {
            inner: self.inner.clone(),
            dispatch: dispatch.clone(),
        };
        {
            let mut shared = self.inner.shared.lock().unwrap();
            *shared.counts.entry(entry.request.clone()).or_default() += 1;
            shared.reserved.insert(dispatch.clone(), entry);
        }
        if self.inner.stopping.load(Ordering::Acquire) {
            reservation.reject();
        }
        (
            reservation,
            BatchSubmission {
                dispatch_id: dispatch,
                result,
            },
        )
    }
    pub fn cancel_request(&self, request: &RequestKey) {
        let reserved = {
            let mut shared = self.inner.shared.lock().unwrap();
            shared.cancelled.insert(request.clone());
            let ids: Vec<_> = shared
                .reserved
                .iter()
                .filter(|(_, entry)| &entry.request == request)
                .map(|(id, _)| id.clone())
                .collect();
            ids.into_iter()
                .map(|id| shared.reserved.remove(&id).unwrap())
                .collect::<Vec<_>>()
        };
        for mut entry in reserved {
            cancel_entry(&mut entry, &self.inner.shared, &self.inner.sender, false);
        }
        if self.inner.sender.send(Command::Cancel(request.clone())).is_err() {
            let mut shared = self.inner.shared.lock().unwrap();
            if !shared.counts.contains_key(request) {
                shared.cancelled.remove(request);
            }
        }
    }
    pub fn stop(&self) {
        self.inner.stopping.store(true, Ordering::Release);
        retire_reserved(&self.inner.shared, &self.inner.sender);
        let _ = self.inner.sender.send(Command::Stop(None));
    }
    pub async fn close(&self) {
        self.inner.stopping.store(true, Ordering::Release);
        retire_reserved(&self.inner.shared, &self.inner.sender);
        let (resolver, result) = promise();
        if self
            .inner
            .sender
            .send(Command::Stop(Some(resolver)))
            .is_ok()
        {
            result.await;
        }
    }
    pub fn is_stopping(&self) -> bool {
        self.inner.stopping.load(Ordering::Acquire)
    }
    pub fn active_input_count(&self) -> usize {
        self.inner.shared.lock().unwrap().counts.values().sum()
    }
    /// Intended for native process shutdown. Async embeddings should await close.
    pub fn join(&self) {
        self.stop();
        if let Some(coordinator) = self.inner.coordinator.lock().unwrap().take() {
            let _ = coordinator.join();
        }
    }
}

fn dispatch_entry(inner: &Inner, entry: Entry) {
    if let Err(mpsc::SendError(Command::Enqueue(mut entry, _))) =
        inner.sender.send(Command::Enqueue(entry, Instant::now()))
    {
        release_entry(&mut entry, &inner.shared, &inner.sender, |_| Err(BatchError::Stopped));
    }
}
fn retire_reserved(shared: &Arc<Mutex<Shared>>, sender: &mpsc::Sender<Command>) {
    let entries = shared
        .lock()
        .unwrap()
        .reserved
        .drain()
        .map(|(_, entry)| entry)
        .collect::<Vec<_>>();
    for mut entry in entries {
        cancel_entry(&mut entry, shared, sender, true);
    }
}

/// Transfer physical ownership to the shared Future runtime. Counts remain
/// live until release completes, even after public cancellation or actor stop.
fn release_entry(
    entry: &mut Entry,
    shared: &Arc<Mutex<Shared>>,
    sender: &mpsc::Sender<Command>,
    finish: impl FnOnce(Option<BatchError>) -> BatchResult<Value> + Send + 'static,
) {
    if entry.state == BatchEntryState::Releasing {
        return;
    }
    entry.state = BatchEntryState::Releasing;
    let mut lease = entry.lease.take();
    let inline_lease = entry
        .inline_lease
        .take()
        .or_else(|| entry.shared_lease.take().and_then(|s| s.take_if_last()));
    let resolver = entry.result.take();
    let grouped = entry.grouped.take();
    let request = entry.request.clone();
    if lease.is_none() {
        let inline_outcome = match inline_lease {
            None => Some(None),
            Some(func) => match std::panic::catch_unwind(std::panic::AssertUnwindSafe(func)) {
                Ok(Ok(Ok(()))) => Some(None),
                Ok(Ok(Err(error))) => Some(Some(error)),
                Ok(Err(async_lease)) => {
                    lease = Some(async_lease);
                    None
                }
                Err(_) => Some(Some(BatchError::Release(
                    "release callback panicked".into(),
                ))),
            },
        };
        if let Some(error) = inline_outcome {
            let was_cancelled = {
                let mut shared = shared.lock().unwrap();
                let was_cancelled = shared.cancelled.contains(&request);
                let remaining = shared.counts.get_mut(&request).expect("owned batch input");
                *remaining -= 1;
                if *remaining == 0 {
                    shared.counts.remove(&request);
                    shared.cancelled.remove(&request);
                }
                was_cancelled
            };
            resolve_entry_outcome(
                resolver,
                grouped,
                if was_cancelled {
                    Err(BatchError::Cancelled(request))
                } else {
                    finish(error)
                },
            );
            return;
        }
    }
    let shared = shared.clone();
    let sender = sender.clone();
    omni_native_runtime::task::Task::spawn_background(async move {
        let error = match lease {
            Some(lease) => match std::panic::AssertUnwindSafe(lease).catch_unwind().await {
                Ok(result) => result.err(),
                Err(_) => Some(BatchError::Release("release callback panicked".into())),
            },
            None => None,
        };
        let was_cancelled = {
            let mut shared = shared.lock().unwrap();
            let was_cancelled = shared.cancelled.contains(&request);
            let remaining = shared.counts.get_mut(&request).expect("owned batch input");
            *remaining -= 1;
            if *remaining == 0 {
                shared.counts.remove(&request);
                shared.cancelled.remove(&request);
            }
            was_cancelled
        };
        resolve_entry_outcome(
            resolver,
            grouped,
            if was_cancelled {
                Err(BatchError::Cancelled(request))
            } else {
                finish(error)
            },
        );
        let _ = sender.send(Command::Released);
    });
}
fn cancelled(shared: &Mutex<Shared>, request: &RequestKey) -> bool {
    shared.lock().unwrap().cancelled.contains(request)
}
fn cancel_entry(
    entry: &mut Entry,
    shared: &Arc<Mutex<Shared>>,
    sender: &mpsc::Sender<Command>,
    stopped: bool,
) {
    let error = if stopped {
        BatchError::Stopped
    } else {
        BatchError::Cancelled(entry.request.clone())
    };
    if matches!(entry.state, BatchEntryState::Queued | BatchEntryState::Collected) {
        release_entry(entry, shared, sender, move |_| Err(error));
    } else if entry.result.is_some() || entry.grouped.is_some() {
        // Running computation retains ownership but public cancellation is prompt.
        resolve_entry_outcome(entry.result.take(), entry.grouped.take(), Err(error));
    }
}
fn finish_batch(
    mut batch: Batch,
    frames: Vec<Value>,
    mut error: Option<BatchError>,
    entries: &mut AHashMap<u64, Entry>,
    shared: &Arc<Mutex<Shared>>,
    sender: &mpsc::Sender<Command>,
) {
    // Fast path: single emitted frame and no pre-buffered chunks (covers all
    // synchronous single-output batch backends without intermediate HashMaps).
    let mut single_frame = if error.is_none()
        && frames.len() == 1
        && batch.chunks.values().all(Vec::is_empty)
    {
        match frames.into_iter().next().unwrap() {
            Value::Object(map) => Some(map),
            _ => None,
        }
    } else {
        if error.is_none() {
            if batch.chunks.is_empty() && !frames.is_empty() {
                batch.chunks = batch
                    .dispatches
                    .iter()
                    .map(|(_, dispatch)| (dispatch.clone(), vec![]))
                    .collect();
            }
            for frame in frames {
                if let Value::Object(frame) = frame {
                    for (dispatch, value) in frame {
                        if let Some(chunks) = batch.chunks.get_mut(&dispatch) {
                            chunks.push(if value.is_null() {
                                Value::Object(Map::new())
                            } else {
                                value
                            });
                        }
                    }
                }
            }
        }
        None
    };
    let mut results = if single_frame.is_none() && error.is_none() {
        let mut map = HashMap::with_capacity(batch.chunks.len());
        for (dispatch, chunks) in batch.chunks {
            match merged_chunks(chunks) {
                Ok(result) => {
                    map.insert(dispatch, result);
                }
                Err(failure) => {
                    error = Some(failure);
                    break;
                }
            }
        }
        map
    } else {
        HashMap::new()
    };
    let mut inline_completions: Vec<(
        RequestKey,
        Option<Resolver<BatchResult<Value>>>,
        Option<(Arc<GroupedBatchState>, usize)>,
        BatchResult<Value>,
    )> = Vec::with_capacity(batch.dispatches.len());
    for (seq, dispatch) in batch.dispatches {
        let Some(mut entry) = entries.remove(&seq) else {
            continue;
        };
        let result = if let Some(error) = &error {
            Err(error.clone())
        } else if let Some(frame_map) = single_frame.as_mut() {
            let val = match frame_map.remove(&dispatch) {
                Some(Value::Null) | None => Value::Object(Map::new()),
                Some(v) => v,
            };
            Ok(val)
        } else {
            Ok(results
                .remove(&dispatch)
                .unwrap_or_else(|| Value::Object(Map::new())))
        };
        if entry.state != BatchEntryState::Releasing && entry.lease.is_none() {
            let inline_lease = entry
                .inline_lease
                .take()
                .or_else(|| entry.shared_lease.take().and_then(|s| s.take_if_last()));
            let inline_outcome = match inline_lease {
                None => Some(None),
                Some(func) => match std::panic::catch_unwind(std::panic::AssertUnwindSafe(func)) {
                    Ok(Ok(Ok(()))) => Some(None),
                    Ok(Ok(Err(err))) => Some(Some(err)),
                    Ok(Err(async_lease)) => {
                        entry.lease = Some(async_lease);
                        None
                    }
                    Err(_) => Some(Some(BatchError::Release(
                        "release callback panicked".into(),
                    ))),
                },
            };
            if let Some(release_err) = inline_outcome {
                entry.state = BatchEntryState::Releasing;
                let resolver = entry.result.take();
                let grouped = entry.grouped.take();
                let final_res = result.and_then(|value| release_err.map_or(Ok(value), Err));
                inline_completions.push((entry.request, resolver, grouped, final_res));
                continue;
            }
        }
        release_entry(&mut entry, shared, sender, move |error| {
            result.and_then(|value| error.map_or(Ok(value), Err))
        });
    }
    if !inline_completions.is_empty() {
        let mut resolved: Vec<(
            Option<Resolver<BatchResult<Value>>>,
            Option<(Arc<GroupedBatchState>, usize)>,
            BatchResult<Value>,
        )> =
            Vec::with_capacity(inline_completions.len());
        {
            let mut guard = shared.lock().unwrap();
            for (request, resolver, grouped, res) in inline_completions {
                let was_cancelled = guard.cancelled.contains(&request);
                let remaining = guard.counts.get_mut(&request).expect("owned batch input");
                *remaining -= 1;
                if *remaining == 0 {
                    guard.counts.remove(&request);
                    guard.cancelled.remove(&request);
                }
                if resolver.is_some() || grouped.is_some() {
                    let value = if was_cancelled {
                        Err(BatchError::Cancelled(request))
                    } else {
                        res
                    };
                    resolved.push((resolver, grouped, value));
                }
            }
        }
        // Coalesce contiguous items belonging to the same GroupedBatchState so
        // a full batch resolves under a single lock acquisition instead of N.
        let mut pending_group: Option<(Arc<GroupedBatchState>, Vec<(usize, BatchResult<Value>)>)> =
            None;
        for (resolver, grouped, value) in resolved {
            if let Some(resolver) = resolver {
                resolver.resolve(value);
            } else if let Some((state, index)) = grouped {
                match &mut pending_group {
                    Some((cur, items)) if Arc::ptr_eq(cur, &state) => {
                        items.push((index, value));
                    }
                    _ => {
                        if let Some((prev, items)) = pending_group.replace((state, vec![(index, value)])) {
                            prev.complete_many(items);
                        }
                    }
                }
            }
        }
        if let Some((prev, items)) = pending_group {
            prev.complete_many(items);
        }
    }
}

fn merged_chunks(chunks: Vec<Value>) -> BatchResult<Value> {
    if chunks.is_empty() {
        return Ok(Value::Object(Map::new()));
    }
    if chunks.len() == 1 {
        return Ok(chunks.into_iter().next().unwrap());
    }
    let mut fields = Map::new();
    for chunk in chunks {
        let Value::Object(chunk) = chunk else {
            return Err(BatchError::Backend(
                "batch partial result must be a mapping".into(),
            ));
        };
        for (key, value) in chunk {
            if let Value::Array(values) = fields.entry(key).or_insert_with(|| Value::Array(vec![]))
            {
                values.push(value);
            }
        }
    }
    Ok(Value::Object(fields))
}

fn run_coordinator(
    receiver: mpsc::Receiver<Command>,
    sender: mpsc::Sender<Command>,
    shared: Arc<Mutex<Shared>>,
    max_batch: usize,
    max_wait: Duration,
    max_active: usize,
    dispatch_immediately_when_idle: bool,
    backend: Arc<dyn BatchBackend>,
) {
    let async_backend = backend.is_async();
    let mut workers = vec![];
    let mut worker_senders: Vec<mpsc::Sender<Job>> = Vec::new();
    let mut free_workers: Vec<usize> = Vec::new();
    if !async_backend {
        worker_senders.reserve(max_active);
        free_workers = (0..max_active).rev().collect();
        for index in 0..max_active {
            let (w_tx, w_rx) = mpsc::channel::<Job>();
            worker_senders.push(w_tx);
            let sender = sender.clone();
            let backend = backend.clone();
            workers.push(
                thread::Builder::new()
                    .name(format!("dynamic-batch-backend-{index}"))
                    .spawn(move || loop {
                        let Ok(job) = w_rx.recv() else {
                            break;
                        };
                        let id = job.id;
                        let mut frames = Vec::with_capacity(1);
                        let mut emit = |frame| {
                            frames.push(frame);
                            Ok(())
                        };
                        let error =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                backend.execute(job.inputs, &mut emit)
                            })) {
                                Ok(Ok(())) => None,
                                Ok(Err(error)) => Some(error),
                                Err(_) => {
                                    Some(BatchError::Backend("backend callback panicked".into()))
                                }
                            };
                        let _ = sender.send(Command::CompleteWithFrames(id, index, frames, error));
                    })
                    .expect("native batch worker"),
            );
        }
    }
    let mut entries: AHashMap<u64, Entry> = AHashMap::new();
    let mut queue: VecDeque<(u64, Instant)> = VecDeque::new();
    let mut collecting: Option<Collection> = None;
    let mut batches: AHashMap<u64, Batch> = AHashMap::new();
    let mut next_batch = 0;
    let mut stopping = false;
    let mut closers: Vec<Resolver<()>> = vec![];
    loop {
        // Drain already-queued commands non-blockingly first so completed
        // batches free active slots and newly arrived items fill batches
        // before sleeping or evaluating deadlines; break early once a full
        // batch is ready to dispatch so active workers never sit idle.
        let mut drained = 0usize;
        while drained < 64 {
            if !stopping && batches.len() < max_active && queue.len() >= max_batch {
                break;
            }
            let Ok(command) = receiver.try_recv() else {
                break;
            };
            drained += 1;
            handle_coordinator_command(
                command,
                &mut stopping,
                &mut closers,
                &mut collecting,
                &mut queue,
                &mut entries,
                &mut batches,
                &mut free_workers,
                &shared,
                &sender,
            );
        }
        if !stopping && batches.len() < max_active {
            if collecting.is_none() {
                while let Some((seq, queued_at)) = queue.pop_front() {
                    if let Some(entry) = entries.get_mut(&seq) {
                        if entry.state != BatchEntryState::Queued {
                            continue;
                        }
                        entry.state = BatchEntryState::Collected;
                        let mut dispatches = Vec::with_capacity(max_batch.min(queue.len() + 1));
                        dispatches.push(seq);
                        let deadline = if dispatch_immediately_when_idle
                            && batches.is_empty()
                            && queue.is_empty()
                        {
                            Some(Instant::now())
                        } else {
                            queued_at.checked_add(max_wait)
                        };
                        collecting = Some(Collection {
                            dispatches,
                            // Ready queue time already consumed the collection budget.
                            // A reservation is not ready submission: time spent
                            // holding it before dispatch_entry is excluded.
                            deadline,
                        });
                        break;
                    }
                }
            }
            if let Some(collection) = collecting.as_mut() {
                // A busy backend may outlive the window. Gather inputs already
                // ready in FIFO order even then; expiry removes intentional
                // waiting, never turns a ready backlog into singleton batches.
                while collection.dispatches.len() < max_batch {
                    let Some((seq, _)) = queue.pop_front() else {
                        break;
                    };
                    if let Some(entry) = entries.get_mut(&seq) {
                        if entry.state == BatchEntryState::Queued {
                            entry.state = BatchEntryState::Collected;
                            collection.dispatches.push(seq);
                        }
                    }
                }
                if collection.dispatches.len() >= max_batch
                    || collection
                        .deadline
                        .is_some_and(|deadline| Instant::now() >= deadline)
                {
                    let collection = collecting.take().unwrap();
                    let mut inputs = IndexMap::with_capacity(collection.dispatches.len());
                    let mut live = Vec::with_capacity(collection.dispatches.len());
                    let mut to_cancel = Vec::new();
                    {
                        let guard = shared.lock().unwrap();
                        let any_cancelled = !guard.cancelled.is_empty();
                        for seq in collection.dispatches {
                            let Some(entry) = entries.get_mut(&seq) else {
                                continue;
                            };
                            if entry.state != BatchEntryState::Collected {
                                continue;
                            }
                            if any_cancelled && guard.cancelled.contains(&entry.request) {
                                to_cancel.push(seq);
                                continue;
                            }
                            entry.state = BatchEntryState::Running;
                            let input = std::mem::replace(
                                &mut entry.input,
                                BatchInput {
                                    request_key: entry.request.clone(),
                                    meta: Value::Null,
                                    input_params: Value::Null,
                                },
                            );
                            let dispatch = std::mem::take(&mut entry.dispatch);
                            inputs.insert(dispatch.clone(), input);
                            live.push((seq, dispatch));
                        }
                    }
                    for seq in to_cancel {
                        if let Some(mut entry) = entries.remove(&seq) {
                            cancel_entry(&mut entry, &shared, &sender, false);
                        }
                    }
                    if !live.is_empty() {
                        let chunks = if backend.is_async() {
                            live.iter()
                                .map(|(_, dispatch)| (dispatch.clone(), vec![]))
                                .collect::<HashMap<_, _>>()
                        } else {
                            HashMap::new()
                        };
                        batches.insert(
                            next_batch,
                            Batch {
                                dispatches: live,
                                chunks,
                            },
                        );
                        let id=next_batch;
                        if backend.is_async() {
                            let output_sender=sender.clone();
                            let output:BatchOutput=Arc::new(move|frame|output_sender.send(Command::Frame(id,frame)).map_err(|_|BatchError::Stopped));
                            if let Some(future)=backend.clone().execute_owned(inputs,output) {
                                let completed=sender.clone();
                                if let Err(error)=omni_native_runtime::task::Task::try_spawn(async move {
                                    let error=match omni_native_runtime::task::catch_unwind(future).await {
                                        Ok(Ok(()))=>None,Ok(Err(error))=>Some(error),
                                        Err(_)=>Some(BatchError::Backend("native async batch stage panicked".into())),
                                    };
                                    let _=completed.send(Command::Complete(id,error));
                                }) {let _=sender.send(Command::Complete(id,Some(BatchError::Backend(error.into()))));}
                            }
                        } else {
                            let worker_idx = free_workers.pop().expect("free backend worker");
                            worker_senders[worker_idx]
                                .send(Job { id, inputs })
                                .expect("backend workers alive");
                        }
                        next_batch += 1;
                    }
                    continue;
                }
            }
        }
        if stopping
            && entries.is_empty()
            && batches.is_empty()
            && shared.lock().unwrap().counts.is_empty()
        {
            for closer in closers {
                closer.resolve(());
            }
            break;
        }
        let command = match collecting
            .as_ref()
            .and_then(|collection| collection.deadline)
        {
            Some(deadline) => match receiver.recv_timeout(super::deadline::wait_slice(
                deadline.saturating_duration_since(Instant::now()),
            )) {
                Ok(command) => Some(command),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => Some(Command::Stop(None)),
            },
            None => receiver.recv().ok().or(Some(Command::Stop(None))),
        };
        let Some(command) = command else {
            continue;
        };
        let mut pending = Some(command);
        while let Some(command) = pending.take() {
            handle_coordinator_command(
                command,
                &mut stopping,
                &mut closers,
                &mut collecting,
                &mut queue,
                &mut entries,
                &mut batches,
                &mut free_workers,
                &shared,
                &sender,
            );
            if !stopping && batches.len() < max_active && queue.len() >= max_batch {
                break;
            }
            pending = receiver.try_recv().ok();
        }
    }
    drop(worker_senders);
    for worker in workers {
        let _ = worker.join();
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_coordinator_command(
    command: Command,
    stopping: &mut bool,
    closers: &mut Vec<Resolver<()>>,
    collecting: &mut Option<Collection>,
    queue: &mut VecDeque<(u64, Instant)>,
    entries: &mut AHashMap<u64, Entry>,
    batches: &mut AHashMap<u64, Batch>,
    free_workers: &mut Vec<usize>,
    shared: &Arc<Mutex<Shared>>,
    sender: &mpsc::Sender<Command>,
) {
    match command {
        Command::Enqueue(mut entry, queued_at) => {
            if *stopping || cancelled(shared, &entry.request) {
                cancel_entry(&mut entry, shared, sender, *stopping);
            } else {
                let seq = entry.seq;
                queue.push_back((seq, queued_at));
                entries.insert(seq, entry);
            }
        }
        Command::EnqueueBatch(batch_entries, queued_at) => {
            let req_cancelled = batch_entries
                .first()
                .is_some_and(|e| *stopping || cancelled(shared, &e.request));
            if !req_cancelled {
                queue.reserve(batch_entries.len());
                entries.reserve(batch_entries.len());
            }
            for mut entry in batch_entries {
                if req_cancelled {
                    cancel_entry(&mut entry, shared, sender, *stopping);
                } else {
                    let seq = entry.seq;
                    queue.push_back((seq, queued_at));
                    entries.insert(seq, entry);
                }
            }
        }
        Command::Cancel(request) => {
            let seqs: Vec<u64> = entries
                .iter()
                .filter(|(_, entry)| entry.request == request)
                .map(|(&seq, _)| seq)
                .collect();
            for seq in seqs {
                let entry = entries.get_mut(&seq).unwrap();
                cancel_entry(entry, shared, sender, false);
                if entry.state == BatchEntryState::Releasing {
                    entries.remove(&seq);
                }
            }
            let mut shared_guard = shared.lock().unwrap();
            if !shared_guard.counts.contains_key(&request) {
                shared_guard.cancelled.remove(&request);
            }
        }
        Command::Frame(id, frame) => {
            if let (Some(batch), Value::Object(frame)) = (batches.get_mut(&id), frame) {
                for (dispatch, value) in frame {
                    if let Some(chunks) = batch.chunks.get_mut(&dispatch) {
                        chunks.push(if value.is_null() {
                            Value::Object(Map::new())
                        } else {
                            value
                        });
                    }
                }
            }
        }
        Command::Complete(id, error) => {
            if let Some(batch) = batches.remove(&id) {
                finish_batch(batch, Vec::new(), error, entries, shared, sender);
            }
        }
        Command::CompleteWithFrames(id, worker_idx, frames, error) => {
            free_workers.push(worker_idx);
            if let Some(batch) = batches.remove(&id) {
                finish_batch(batch, frames, error, entries, shared, sender);
            }
        }
        Command::Released => {}
        Command::Stop(closer) => {
            *stopping = true;
            retire_reserved(shared, sender);
            if let Some(closer) = closer {
                closers.push(closer);
            }
            *collecting = None;
            queue.clear();
            let seqs: Vec<u64> = entries
                .iter()
                .filter(|(_, entry)| {
                    matches!(
                        entry.state,
                        BatchEntryState::Queued | BatchEntryState::Collected
                    )
                })
                .map(|(&seq, _)| seq)
                .collect();
            for seq in seqs {
                let mut entry = entries.remove(&seq).unwrap();
                cancel_entry(&mut entry, shared, sender, true);
            }
        }
    }
}

/// No/continue batching share a request fence; the embedding adapter owns
/// return-shape normalization and invokes check before each emitted frame.
#[derive(Clone, Default)]
pub struct NoBatchingManager {
    cancelled: Arc<Mutex<HashSet<RequestKey>>>,
}
impl NoBatchingManager {
    pub fn contains(&self, request: &RequestKey) -> bool {
        self.cancelled.lock().unwrap().contains(request)
    }
    pub fn len(&self) -> usize {
        self.cancelled.lock().unwrap().len()
    }
    pub fn cancel_request(&self, request: &RequestKey) {
        self.cancelled.lock().unwrap().insert(request.clone());
    }
    pub fn forget_request(&self, request: &RequestKey) {
        self.cancelled.lock().unwrap().remove(request);
    }
    pub fn close(&self) {
        self.cancelled.lock().unwrap().clear();
    }
    pub fn check(&self, request: &RequestKey) -> BatchResult<()> {
        if self.cancelled.lock().unwrap().contains(request) {
            Err(BatchError::Cancelled(request.clone()))
        } else {
            Ok(())
        }
    }
    pub fn execute<T>(
        &self,
        request: &RequestKey,
        forward: impl FnOnce() -> BatchResult<T>,
    ) -> BatchResult<T> {
        self.check(request)?;
        let result = forward()?;
        self.check(request)?;
        Ok(result)
    }
}
pub type ContinueBatchingManager = NoBatchingManager;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::{atomic::AtomicUsize, Condvar};
    use std::task::{Wake, Waker};
    struct ThreadWake(thread::Thread);
    impl Wake for ThreadWake {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    fn wait<F: Future>(future: F) -> F::Output {
        let waker = Waker::from(Arc::new(ThreadWake(thread::current())));
        let mut context = Context::from_waker(&waker);
        let mut future = Box::pin(future);
        let deadline = Instant::now() + Duration::from_secs(3);
        loop {
            if let Poll::Ready(value) = future.as_mut().poll(&mut context) {
                return value;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "native support test future timed out");
            thread::park_timeout(remaining);
        }
    }
    fn key(session: &str, gc: &str) -> RequestKey {
        RequestKey::new(session, gc).unwrap()
    }
    #[test]
    fn oversized_collection_wait_is_cancellable_without_starting_backend() {
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let manager = DynamicBatchingManager::new(
            2,
            Duration::MAX,
            1,
            Arc::new(
                move |_: IndexMap<String, BatchInput>,
                      _: &mut dyn FnMut(Value) -> BatchResult<()>| {
                    called.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                },
            ),
        )
        .unwrap();
        let request = key("far-future", "cancel");
        let submission = manager.enqueue_request(request.clone(), Value::Null, Value::Null, None);
        manager.cancel_request(&request);
        assert!(matches!(wait(submission), Err(BatchError::Cancelled(_))));
        wait(manager.close());
        manager.join();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(manager.active_input_count(), 0);
    }
    fn lease(counter: Arc<AtomicUsize>) -> InputLease {
        Box::pin(async move {
            counter.fetch_add(1, Ordering::SeqCst);
            Ok(())
        })
    }
    #[test]
    fn deferred_inputs_are_owned_until_submit_reject_cancel_or_stop() {
        let calls = Arc::new(AtomicUsize::new(0));
        let called = calls.clone();
        let backend = Arc::new(
            move |_: IndexMap<String, BatchInput>, _: &mut dyn FnMut(Value) -> BatchResult<()>| {
                called.fetch_add(1, Ordering::SeqCst);
                Ok(())
            },
        );
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, backend).unwrap();
        let releases = Arc::new(AtomicUsize::new(0));
        let (ticket, submission) = manager.reserve_request(
            key("s", "reject"),
            Value::Null,
            Value::Null,
            Some(lease(releases.clone())),
        );
        assert_eq!(manager.active_input_count(), 1);
        assert!(!submission.is_ready());
        ticket.reject();
        ticket.submit();
        assert!(matches!(wait(submission), Err(BatchError::Stopped)));
        assert_eq!(manager.active_input_count(), 0);
        let (one, first) = manager.reserve_request(
            key("s", "cancel"),
            Value::Null,
            Value::Null,
            Some(lease(releases.clone())),
        );
        let (two, second) = manager.reserve_request(
            key("s", "cancel"),
            Value::Null,
            Value::Null,
            Some(lease(releases.clone())),
        );
        manager.cancel_request(&key("s", "cancel"));
        one.submit();
        two.submit();
        assert!(matches!(wait(first), Err(BatchError::Cancelled(_))));
        assert!(matches!(wait(second), Err(BatchError::Cancelled(_))));
        let (late, last) = manager.reserve_request(
            key("s", "stop"),
            Value::Null,
            Value::Null,
            Some(lease(releases.clone())),
        );
        wait(manager.close());
        late.submit();
        late.reject();
        assert!(matches!(wait(last), Err(BatchError::Stopped)));
        assert_eq!(releases.load(Ordering::SeqCst), 4);
        assert_eq!(manager.active_input_count(), 0);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        manager.join();
    }
    fn gate() -> Arc<(Mutex<bool>, Condvar)> {
        Arc::new((Mutex::new(false), Condvar::new()))
    }
    fn wait_gate(gate: &(Mutex<bool>, Condvar)) {
        let (state, ready) = gate;
        let mut state = state.lock().unwrap();
        while !*state {
            state = ready.wait(state).unwrap();
        }
    }
    fn release_gate(gate: &(Mutex<bool>, Condvar)) {
        let (state, ready) = gate;
        *state.lock().unwrap() = true;
        ready.notify_all();
    }

    #[test]
    fn delayed_multi_yield_waits_for_exhaustion_then_releases_before_result() {
        let (entered, received) = mpsc::channel();
        let gate = gate();
        let backend_gate = gate.clone();
        let counter = Arc::new(AtomicUsize::new(0));
        let backend = move |batch: IndexMap<String, BatchInput>,
                            emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            emit(Value::Object(
                batch
                    .keys()
                    .map(|key| (key.clone(), json!({"part":1})))
                    .collect(),
            ))?;
            entered.send(()).unwrap();
            wait_gate(&backend_gate);
            emit(Value::Object(
                batch
                    .keys()
                    .map(|key| (key.clone(), json!({"part":2})))
                    .collect(),
            ))?;
            Ok(())
        };
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, Arc::new(backend)).unwrap();
        let submission = manager.enqueue_request(
            key("s", "g"),
            Value::Null,
            json!({}),
            Some(lease(counter.clone())),
        );
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(!submission.is_ready());
        assert_eq!(counter.load(Ordering::SeqCst), 0);
        release_gate(&gate);
        assert_eq!(wait(submission).unwrap(), json!({"part":[1,2]}));
        assert_eq!(counter.load(Ordering::SeqCst), 1);
        wait(manager.close());
        manager.join();
    }
    #[test]
    fn cancellation_of_running_member_is_prompt_and_preserves_peer_input() {
        let (entered, received) = mpsc::channel();
        let gate = gate();
        let backend_gate = gate.clone();
        let backend = move |batch: IndexMap<String, BatchInput>,
                            emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            entered.send(batch.len()).unwrap();
            wait_gate(&backend_gate);
            emit(Value::Object(
                batch
                    .into_iter()
                    .map(|(key, input)| (key, json!({"value":input.input_params})))
                    .collect(),
            ))
        };
        let manager =
            DynamicBatchingManager::new(2, Duration::from_millis(50), 1, Arc::new(backend))
                .unwrap();
        let one_count = Arc::new(AtomicUsize::new(0));
        let two_count = Arc::new(AtomicUsize::new(0));
        let one = manager.enqueue_request(
            key("one", "g"),
            Value::Null,
            json!(1),
            Some(lease(one_count.clone())),
        );
        let two = manager.enqueue_request(
            key("two", "g"),
            Value::Null,
            json!(2),
            Some(lease(two_count.clone())),
        );
        assert_eq!(received.recv_timeout(Duration::from_secs(1)).unwrap(), 2);
        manager.cancel_request(&key("one", "g"));
        assert!(matches!(wait(one), Err(BatchError::Cancelled(_))));
        assert!(!two.is_ready());
        assert_eq!(one_count.load(Ordering::SeqCst), 0);
        assert_eq!(manager.active_input_count(), 2);
        release_gate(&gate);
        assert_eq!(wait(two).unwrap(), json!({"value":2}));
        wait(manager.close());
        assert_eq!(one_count.load(Ordering::SeqCst), 1);
        assert_eq!(two_count.load(Ordering::SeqCst), 1);
        assert_eq!(manager.active_input_count(), 0);
        manager.join();
    }
    #[test]
    fn stop_retires_queued_inputs_and_waits_for_active_backend() {
        let (entered, received) = mpsc::channel();
        let gate = gate();
        let backend_gate = gate.clone();
        let backend = move |batch: IndexMap<String, BatchInput>,
                            emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            entered.send(()).unwrap();
            wait_gate(&backend_gate);
            emit(Value::Object(
                batch
                    .keys()
                    .map(|key| (key.clone(), json!({"ok":true})))
                    .collect(),
            ))
        };
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, Arc::new(backend)).unwrap();
        let running_count = Arc::new(AtomicUsize::new(0));
        let queued_count = Arc::new(AtomicUsize::new(0));
        let running = manager.enqueue_request(
            key("s", "running"),
            Value::Null,
            json!({}),
            Some(lease(running_count.clone())),
        );
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        let queued = manager.enqueue_request(
            key("s", "queued"),
            Value::Null,
            json!({}),
            Some(lease(queued_count.clone())),
        );
        manager.stop();
        assert_eq!(wait(queued), Err(BatchError::Stopped));
        assert_eq!(queued_count.load(Ordering::SeqCst), 1);
        assert_eq!(running_count.load(Ordering::SeqCst), 0);
        assert_eq!(manager.active_input_count(), 1);
        release_gate(&gate);
        assert_eq!(wait(running).unwrap(), json!({"ok":true}));
        wait(manager.close());
        assert_eq!(running_count.load(Ordering::SeqCst), 1);
        manager.join();
    }
    #[test]
    fn partial_output_then_failure_fails_every_pending_dispatch() {
        let backend = |batch: IndexMap<String, BatchInput>,
                       emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            let first = batch.keys().next().unwrap();
            emit(json!({first:{"answer":"partial"}}))?;
            Err(BatchError::Backend("failure after output".into()))
        };
        let manager =
            DynamicBatchingManager::new(2, Duration::from_millis(20), 1, Arc::new(backend))
                .unwrap();
        let one = manager.enqueue_request(key("s", "g"), Value::Null, json!({}), None);
        let two = manager.enqueue_request(key("s", "g"), Value::Null, json!({}), None);
        assert_ne!(one.dispatch_id, two.dispatch_id);
        assert_eq!(
            wait(one),
            Err(BatchError::Backend("failure after output".into()))
        );
        assert_eq!(
            wait(two),
            Err(BatchError::Backend("failure after output".into()))
        );
        wait(manager.close());
        manager.join();
    }
    #[test]
    fn release_failure_is_published_before_success_and_manager_remains_usable() {
        let backend = |batch: IndexMap<String, BatchInput>,
                       emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            emit(Value::Object(
                batch
                    .keys()
                    .map(|key| (key.clone(), json!({"ok":true})))
                    .collect(),
            ))
        };
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, Arc::new(backend)).unwrap();
        let bad = manager.enqueue_request(
            key("s", "one"),
            Value::Null,
            json!({}),
            Some(Box::pin(async { Err(BatchError::Release("broken".into())) })),
        );
        assert_eq!(wait(bad), Err(BatchError::Release("broken".into())));
        assert_eq!(
            wait(manager.enqueue_request(key("s", "two"), Value::Null, json!({}), None)).unwrap(),
            json!({"ok":true})
        );
        wait(manager.close());
        manager.join();
    }
    #[test]
    fn parallel_backend_workers_respect_configured_bound() {
        let (entered, received) = mpsc::channel();
        let gate = gate();
        let backend_gate = gate.clone();
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let backend_active = active.clone();
        let backend_peak = peak.clone();
        let backend = move |batch: IndexMap<String, BatchInput>,
                            emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            let count = backend_active.fetch_add(1, Ordering::SeqCst) + 1;
            backend_peak.fetch_max(count, Ordering::SeqCst);
            entered.send(()).unwrap();
            wait_gate(&backend_gate);
            emit(Value::Object(
                batch.keys().map(|key| (key.clone(), json!({}))).collect(),
            ))?;
            backend_active.fetch_sub(1, Ordering::SeqCst);
            Ok(())
        };
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 2, Arc::new(backend)).unwrap();
        let submissions: Vec<_> = (0..3)
            .map(|n| {
                manager.enqueue_request(key("s", &n.to_string()), Value::Null, json!({}), None)
            })
            .collect();
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        received.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(received.recv_timeout(Duration::from_millis(10)).is_err());
        assert_eq!(peak.load(Ordering::SeqCst), 2);
        release_gate(&gate);
        for submission in submissions {
            wait(submission).unwrap();
        }
        wait(manager.close());
        manager.join();
        assert_eq!(peak.load(Ordering::SeqCst), 2);
    }
    #[test]
    fn pending_release_does_not_block_peer_and_close_waits_for_physical_completion() {
        let backend = |_: IndexMap<String, BatchInput>, _: &mut dyn FnMut(Value) -> BatchResult<()>| Ok(());
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, Arc::new(backend)).unwrap();
        let (release, released) = promise();
        let (entered, started) = mpsc::channel();
        let pending = manager.enqueue_request(key("s", "slow-release"), Value::Null, Value::Null,
            Some(Box::pin(async move {
                entered.send(()).unwrap();
                released.await;
                Ok(())
            })));
        started.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(!pending.is_ready());
        // This completes while the first release Future is deliberately pending.
        wait(manager.enqueue_request(key("s", "peer"), Value::Null, Value::Null, None)).unwrap();
        assert_eq!(manager.active_input_count(), 1);
        let mut close = Box::pin(manager.close());
        assert!(close.as_mut().now_or_never().is_none());
        assert!(!pending.is_ready());
        release.resolve(());
        wait(pending).unwrap();
        wait(close);
        assert_eq!(manager.active_input_count(), 0);
        manager.join();
    }

    #[test]
    fn panicking_release_retires_input_and_does_not_strand_close() {
        let backend = |_: IndexMap<String, BatchInput>, _: &mut dyn FnMut(Value) -> BatchResult<()>| Ok(());
        let manager = DynamicBatchingManager::new(1, Duration::ZERO, 1, Arc::new(backend)).unwrap();
        let pending = manager.enqueue_request(key("s", "panic"), Value::Null, Value::Null,
            Some(Box::pin(async { panic!("release failure") })));
        assert_eq!(wait(pending), Err(BatchError::Release("release callback panicked".into())));
        wait(manager.close());
        assert_eq!(manager.active_input_count(), 0);
        manager.join();
    }

    #[test]
    fn owned_async_stage_cancellation_retains_input_until_its_real_completion() {
        struct Owned {
            gate:Mutex<Option<Promise<()>>>,
            entered:mpsc::Sender<()>,
        }
        impl BatchBackend for Owned {
            fn is_async(&self) -> bool { true }
            fn execute_owned(self:Arc<Self>,batch:IndexMap<String,BatchInput>,emit:BatchOutput)->Option<BatchFuture> {
                Some(Box::pin(async move {
                    let gate=self.gate.lock().unwrap().take().unwrap();
                    self.entered.send(()).unwrap();
                    gate.await;
                    emit(Value::Object(batch.keys().map(|dispatch|(dispatch.clone(),json!({"out":7}))).collect()))
                }))
            }
            fn execute(&self,_batch:IndexMap<String,BatchInput>,_emit:&mut dyn FnMut(Value)->BatchResult<()>)->BatchResult<()> {
                panic!("native async admission/resource stage entered a synchronous numerical worker");
            }
        }
        let (release,gate)=promise();let (entered,started)=mpsc::channel();
        let released=Arc::new(AtomicUsize::new(0));let released_lease=released.clone();
        let manager=DynamicBatchingManager::new(1,Duration::ZERO,1,Arc::new(Owned {gate:Mutex::new(Some(gate)),entered})).unwrap();
        let request=key("owned-async","cancel");
        let pending=manager.enqueue_request(request.clone(),Value::Null,Value::Null,Some(Box::pin(async move {
            released_lease.fetch_add(1,Ordering::SeqCst);Ok(())
        })));
        started.recv_timeout(Duration::from_secs(1)).unwrap();
        manager.cancel_request(&request);
        assert_eq!(wait(pending),Err(BatchError::Cancelled(request)));
        let mut close=Box::pin(manager.close());
        assert!(close.as_mut().now_or_never().is_none());
        assert_eq!(released.load(Ordering::SeqCst),0);
        release.resolve(());
        wait(close);manager.join();
        assert_eq!(released.load(Ordering::SeqCst),1);
        assert_eq!(manager.active_input_count(),0);
    }

    #[test]
    fn no_batching_checks_cancel_fence_after_backend() {
        let manager = NoBatchingManager::default();
        let request = key("s", "g");
        assert!(matches!(
            manager.execute(&request, || {
                manager.cancel_request(&request);
                Ok(1)
            }),
            Err(BatchError::Cancelled(_))
        ));
        manager.forget_request(&request);
        assert_eq!(manager.execute(&request, || Ok(2)), Ok(2));
    }

    #[test]
    fn expired_queue_window_keeps_ready_fifo_batch_and_original_reservation_ownership() {
        let blocked=gate();let backend_gate=blocked.clone();
        struct ReleaseOnDrop(Arc<(Mutex<bool>,Condvar)>);
        impl Drop for ReleaseOnDrop {fn drop(&mut self) {release_gate(&self.0);}}
        let _release=ReleaseOnDrop(blocked.clone());
        let (entered,observed)=mpsc::channel();let calls=Arc::new(AtomicUsize::new(0));let called=calls.clone();
        let backend=move |batch:IndexMap<String,BatchInput>,emit:&mut dyn FnMut(Value)->BatchResult<()>| {
            let call=called.fetch_add(1,Ordering::SeqCst);
            entered.send((call,batch.values().map(|input|input.input_params.clone()).collect::<Vec<_>>())).unwrap();
            if call==0 {wait_gate(&backend_gate);}
            emit(Value::Object(batch.iter().map(|(dispatch,input)|(dispatch.clone(),input.input_params.clone())).collect()))
        };
        let manager=DynamicBatchingManager::new(4,Duration::from_millis(5),1,Arc::new(backend)).unwrap();
        let first=manager.enqueue_request(key("expired-queue","first"),Value::Null,json!(0),None);
        assert_eq!(observed.recv_timeout(Duration::from_secs(3)).unwrap().0,0);
        let mut pending=Vec::new();
        for index in 1..=3 {
            let (reservation,submission)=manager.reserve_request(key("expired-queue",&index.to_string()),Value::Null,json!(index),None);
            let entry=manager.inner.shared.lock().unwrap().reserved.remove(&reservation.dispatch).unwrap();
            // Inject only the ready-queue clock; keep the real reservation,
            // input count and lease authority from reserve_request unchanged.
            assert!(manager.inner.sender.send(Command::Enqueue(entry,Instant::now()-Duration::from_secs(1))).is_ok());
            drop(reservation);pending.push(submission);
        }
        release_gate(&blocked);
        assert_eq!(observed.recv_timeout(Duration::from_secs(3)).unwrap(),(1,vec![json!(1),json!(2),json!(3)]));
        assert_eq!(wait(first).unwrap(),json!(0));
        for (index,submission) in pending.into_iter().enumerate(){assert_eq!(wait(submission).unwrap(),json!(index+1));}
        wait(manager.close());manager.join();assert_eq!(manager.active_input_count(),0);
        assert_eq!(calls.load(Ordering::SeqCst),2);
    }

    #[test]
    #[ignore="exclusive native queue-age baseline; no GPU/IO or end-to-end performance claim"]
    fn queued_batch_collection_wait_after_busy_worker() {
        for max_wait_ms in [10u64,20] {for pending in [1usize,8,32] {for round in 0..4 {
            let blocked=gate();let backend_gate=blocked.clone();
            struct ReleaseOnDrop(Arc<(Mutex<bool>,Condvar)>);
            impl Drop for ReleaseOnDrop {fn drop(&mut self) {release_gate(&self.0);}}
            let _release=ReleaseOnDrop(blocked.clone());
            let (entered,observed)=mpsc::channel();
            let calls=Arc::new(AtomicUsize::new(0));let backend_calls=calls.clone();
            let backend=move |batch:IndexMap<String,BatchInput>,emit:&mut dyn FnMut(Value)->BatchResult<()>| {
                let call=backend_calls.fetch_add(1,Ordering::SeqCst);
                entered.send((call,Instant::now(),batch.len())).unwrap();
                if call==0 {wait_gate(&backend_gate);}
                emit(Value::Object(batch.iter().map(|(dispatch,input)|(dispatch.clone(),input.input_params.clone())).collect()))
            };
            let manager=DynamicBatchingManager::new(64,Duration::from_millis(max_wait_ms),1,Arc::new(backend)).unwrap();
            let first=manager.enqueue_request(key("queue-age","first"),Value::Null,json!(0),None);
            assert_eq!(observed.recv_timeout(Duration::from_secs(3)).unwrap().0,0);
            let remaining=(0..pending).map(|index|manager.enqueue_request(key("queue-age",&format!("pending-{index}")),Value::Null,json!(index+1),None)).collect::<Vec<_>>();
            // The following ready inputs have already waited longer than the
            // collection budget while the physical backend is deliberately busy.
            thread::sleep(Duration::from_millis(max_wait_ms*3));
            let released=Instant::now();release_gate(&blocked);
            let (call,started,size)=observed.recv_timeout(Duration::from_secs(3)).unwrap();
            assert_eq!(call,1);assert_eq!(size,pending);
            assert_eq!(wait(first).unwrap(),json!(0));
            for (index,submission) in remaining.into_iter().enumerate() {assert_eq!(wait(submission).unwrap(),json!(index+1));}
            wait(manager.close());manager.join();assert_eq!(manager.active_input_count(),0);
            if round>0 {println!("queued_batch_age max_wait_ms={max_wait_ms} pending={pending} round={round} release_to_next_start_ns={} next_batch_size={size}",started.duration_since(released).as_nanos());}
        }}}
    }

    #[test]
    fn cancel_after_stop_does_not_leak_cancelled_set() {
        let manager = DynamicBatchingManager::new(
            4,
            Duration::from_millis(5),
            1,
            Arc::new(
                |_batch: IndexMap<String, BatchInput>,
                 _emit: &mut dyn FnMut(Value) -> BatchResult<()>| Ok(()),
            ),
        )
        .unwrap();
        wait(manager.close());
        manager.join();
        manager.cancel_request(&key("stopped", "gc-1"));
        assert!(manager.inner.shared.lock().unwrap().cancelled.is_empty());
    }

    #[test]
    fn submit_batch_shared_lease_coalesces_group_completion_and_releases_once() {
        let released = Arc::new(AtomicUsize::new(0));
        let backend = move |batch: IndexMap<String, BatchInput>,
                            emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
            let mut out = Map::with_capacity(batch.len());
            for (dispatch, input) in batch {
                out.insert(dispatch, input.input_params);
            }
            emit(Value::Object(out))
        };
        let manager =
            DynamicBatchingManager::new(4, Duration::from_millis(2), 2, Arc::new(backend)).unwrap();
        let rel = released.clone();
        let items: Vec<Value> = (0..10).map(|idx| json!({"idx": idx})).collect();
        let promise = manager.submit_batch_shared_lease(
            key("grouped", "gc-1"),
            items.clone(),
            Box::new(move || {
                rel.fetch_add(1, Ordering::SeqCst);
                Ok(Ok(()))
            }),
        );
        let results = wait(promise).expect("grouped batch resolved");
        assert_eq!(results.len(), 10);
        for (idx, res) in results.into_iter().enumerate() {
            assert_eq!(res.unwrap(), json!({"idx": idx}));
        }
        assert_eq!(released.load(Ordering::SeqCst), 1);
        assert_eq!(manager.active_input_count(), 0);
        wait(manager.close());
        manager.join();
    }
    #[test]
    fn idle_immediate_dispatches_first_without_wait_and_coalesces_while_busy() {
        let sizes = Arc::new(Mutex::new(Vec::<usize>::new()));
        let sizes_bg = sizes.clone();
        let (first_started_tx, first_started_rx) = mpsc::channel::<()>();
        let (release_first_tx, release_first_rx) = mpsc::channel::<()>();
        let first_started = Arc::new(Mutex::new(Some(first_started_tx)));
        let release_first = Arc::new(Mutex::new(Some(release_first_rx)));
        let manager = DynamicBatchingManager::new_with_options(
            8,
            Duration::from_millis(200),
            1,
            true,
            Arc::new(
                move |batch: IndexMap<String, BatchInput>,
                      emit: &mut dyn FnMut(Value) -> BatchResult<()>| {
                    let count = batch.len();
                    sizes_bg.lock().unwrap().push(count);
                    if let Some(tx) = first_started.lock().unwrap().take() {
                        let _ = tx.send(());
                        if let Some(rx) = release_first.lock().unwrap().take() {
                            let _ = rx.recv_timeout(Duration::from_secs(2));
                        }
                    }
                    let out: Map<String, Value> = batch
                        .keys()
                        .map(|dispatch| (dispatch.clone(), Value::from(count as u64)))
                        .collect();
                    emit(Value::Object(out))
                },
            ),
        )
        .unwrap();
        let started = Instant::now();
        let first = manager.enqueue_request(key("s", "r0"), Value::Null, Value::Null, None);
        first_started_rx
            .recv_timeout(Duration::from_millis(80))
            .expect("idle first request should dispatch immediately without waiting 200ms");
        assert!(started.elapsed() < Duration::from_millis(120));
        let second = manager.enqueue_request(key("s", "r1"), Value::Null, Value::Null, None);
        let third = manager.enqueue_request(key("s", "r2"), Value::Null, Value::Null, None);
        thread::sleep(Duration::from_millis(15));
        let _ = release_first_tx.send(());
        assert_eq!(wait(first).unwrap(), Value::from(1u64));
        assert_eq!(wait(second).unwrap(), Value::from(2u64));
        assert_eq!(wait(third).unwrap(), Value::from(2u64));
        assert_eq!(*sizes.lock().unwrap(), vec![1, 2]);
        wait(manager.close());
        manager.join();
    }
}
