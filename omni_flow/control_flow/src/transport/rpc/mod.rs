//! Native ZMQ wire I/O. Each socket has exactly one owner thread; replies and
//! shutdown wake that owner through a pipe rather than a periodic poll timeout.
#[path = "client.rs"]
mod client;
pub(crate) mod worker_profile;
use crate::{Error, Result};
pub use client::{request_async, request_physical_async};
pub(crate) use client::request_traced_serializable_async;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::fd::AsRawFd;
use omni_native_runtime::unix_mailbox::{mailbox, MailboxSender};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc, Condvar, Mutex,
};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn io_error(error: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("ZMQ RPC: {error}"))
}
pub(super) const BATCH_FRAME_MAGIC: &[u8] = b"OMNIBAT1";

#[derive(Clone, Copy, Debug)]
pub enum Encoding {
    Json,
    MessagePack,
}
impl Encoding {
    pub fn encode(self, value: &Value) -> Result<Vec<u8>> {
        match self {
            Self::Json => serde_json::to_vec(value).map_err(io_error),
            Self::MessagePack => {
                let mut bytes = Vec::with_capacity(256);
                encode_msgpack(&mut bytes, value)?;
                Ok(bytes)
            }
        }
    }
    pub(crate) fn encode_serializable<T: serde::Serialize + ?Sized>(self, value: &T) -> Result<Vec<u8>> {
        match self {
            Self::Json => serde_json::to_vec(value).map_err(io_error),
            Self::MessagePack => {
                let mut bytes = Vec::with_capacity(2048);
                direct_msgpack::encode_direct(&mut bytes, value)?;
                Ok(bytes)
            }
        }
    }
    pub fn decode(self, bytes: &[u8]) -> Result<Value> {
        match self {
            Self::Json => serde_json::from_slice(bytes).map_err(io_error),
            Self::MessagePack => {
                if let Some(value) = borrowed_msgpack::decode(bytes)? {
                    return Ok(value);
                }
                let mut reader = bytes;
                let value = rmpv::decode::read_value(&mut reader).map_err(io_error)?;
                if !reader.is_empty() {
                    return Err(io_error("trailing MessagePack bytes"));
                }
                from_msgpack(value)
            }
        }
    }
}
// Write from the borrowed JSON tree. The wire format is still rmpv-compatible,
// including f64 floats and rejection of integers outside MessagePack's range.
fn encode_msgpack(bytes: &mut Vec<u8>, value: &Value) -> Result<()> {
    use rmp::encode;
    match value {
        Value::Null => encode::write_nil(bytes).map_err(io_error)?,
        Value::Bool(value) => encode::write_bool(bytes, *value).map_err(io_error)?,
        Value::String(value) => encode::write_str(bytes, value).map_err(io_error)?,
        Value::Number(value) => {
            if let Some(integer) = value.as_i64() {
                encode::write_sint(bytes, integer).map_err(io_error)?;
            } else if let Some(integer) = value.as_u64() {
                encode::write_uint(bytes, integer).map_err(io_error)?;
            } else if value.is_f64() {
                encode::write_f64(bytes, value.as_f64().ok_or_else(|| io_error("invalid float"))?)
                    .map_err(io_error)?;
            } else {
                return Err(io_error("MessagePack integer out of range"));
            }
        }
        Value::Array(values) => {
            let len = u32::try_from(values.len()).map_err(io_error)?;
            encode::write_array_len(bytes, len).map_err(io_error)?;
            for value in values { encode_msgpack(bytes, value)?; }
        }
        Value::Object(values) => {
            let len = u32::try_from(values.len()).map_err(io_error)?;
            encode::write_map_len(bytes, len).map_err(io_error)?;
            for (key, value) in values {
                encode::write_str(bytes, key).map_err(io_error)?;
                encode_msgpack(bytes, value)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
fn to_msgpack(value: &Value) -> Result<rmpv::Value> {
    Ok(match value {
        Value::Null => rmpv::Value::Nil,
        Value::Bool(v) => rmpv::Value::Boolean(*v),
        Value::String(v) => rmpv::Value::String(v.clone().into()),
        Value::Number(v) => {
            if let Some(n) = v.as_i64() {
                n.into()
            } else if let Some(n) = v.as_u64() {
                n.into()
            } else if v.is_f64() {
                rmpv::Value::F64(v.as_f64().ok_or_else(|| io_error("invalid float"))?)
            } else {
                return Err(io_error("MessagePack integer out of range"));
            }
        }
        Value::Array(v) => rmpv::Value::Array(v.iter().map(to_msgpack).collect::<Result<_>>()?),
        Value::Object(v) => rmpv::Value::Map(
            v.iter()
                .map(|(k, v)| Ok((rmpv::Value::String(k.clone().into()), to_msgpack(v)?)))
                .collect::<Result<_>>()?,
        ),
    })
}

fn from_msgpack(value: rmpv::Value) -> Result<Value> {
    Ok(match value {
        rmpv::Value::Nil => Value::Null,
        rmpv::Value::Boolean(v) => v.into(),
        rmpv::Value::Integer(v) => {
            if let Some(n) = v.as_i64() {
                n.into()
            } else {
                v.as_u64().unwrap().into()
            }
        }
        rmpv::Value::F32(v) => serde_json::Number::from_f64(v as f64)
            .ok_or_else(|| io_error("non-finite float"))?
            .into(),
        rmpv::Value::F64(v) => serde_json::Number::from_f64(v)
            .ok_or_else(|| io_error("non-finite float"))?
            .into(),
        rmpv::Value::String(v) => v
            .into_str()
            .ok_or_else(|| io_error("non-UTF8 string"))?
            .into(),
        rmpv::Value::Array(v) => {
            Value::Array(v.into_iter().map(from_msgpack).collect::<Result<_>>()?)
        }
        rmpv::Value::Map(v) => Value::Object(
            v.into_iter()
                .map(|(k, v)| {
                    Ok((
                        match k {
                            rmpv::Value::String(key) => key.into_str(),
                            _ => None,
                        }.ok_or_else(|| io_error("non-string map key"))?,
                        from_msgpack(v)?,
                    ))
                })
                .collect::<Result<_>>()?,
        ),
        rmpv::Value::Binary(_) | rmpv::Value::Ext(_, _) => {
            return Err(io_error(
                "binary/extension value requires an explicit payload adapter",
            ))
        }
    })
}
struct ClientState {
    dealers: HashMap<String, zmq::Socket>,
    context: zmq::Context,
}
impl Default for ClientState {
    fn default() -> Self {
        Self {
            dealers: HashMap::new(),
            context: zmq::Context::new(),
        }
    }
}
thread_local! {static CLIENT:RefCell<ClientState>=RefCell::new(ClientState::default());}
pub(super) fn timeout_context(error: Error, endpoint: &str, path: &str, timeout: Duration, mode: &str) -> Error {
    match error {
        Error::RpcTimeout(message) => Error::RpcTimeout(format!(
            "{message} [mode={mode}, endpoint={endpoint}, path={path}, timeout_ms={}]",
            timeout.as_millis()
        )),
        other => other,
    }
}

fn request_frame(path: &str, data: Value, timeout: Duration) -> Value {
    // json! serializes its expressions by reference; inserting the owned body
    // avoids cloning every nested string/container before encoding the frame.
    let mut fields = serde_json::Map::with_capacity(5);
    fields.insert("__path__".into(), path.into());
    fields.insert("data".into(), data);
    fields.insert("__ts__".into(), SystemTime::now()
        .duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64().into());
    let milliseconds = Value::from(timeout.as_secs_f64() * 1000.0);
    fields.insert("__timeout_ms__".into(), milliseconds.clone());
    fields.insert("__observer_timeout_ms__".into(), milliseconds);
    Value::Object(fields)
}

/// A DEALER is exclusively borrowed until its response completes. On timeout or
/// any I/O failure it is discarded, so a late response cannot satisfy a retry.
pub fn request(
    endpoint: &str,
    path: &str,
    data: Value,
    timeout: Duration,
    encoding: Encoding,
) -> Result<Value> {
    if timeout.is_zero() {
        return Err(io_error("timeout must be positive"));
    }
    let frame = request_frame(path, data, timeout);
    let payload = encoding.encode(&frame)?;
    drop(frame);
    let response = CLIENT.with(|state| {
        let mut state = state.borrow_mut();
        if !state.dealers.contains_key(endpoint) {
            let dealer = state.context.socket(zmq::DEALER).map_err(io_error)?;
            dealer.set_linger(0).map_err(io_error)?;
            dealer.connect(endpoint).map_err(io_error)?;
            state.dealers.insert(endpoint.into(), dealer);
        }
        let dealer = &state.dealers[endpoint];
        let deadline = crate::support::deadline::after(timeout);
        let exchange = (|| {
            dealer
                .set_sndtimeo(if deadline.is_none() {
                    -1
                } else {
                    timeout.as_millis().min(i32::MAX as u128).max(1) as i32
                })
                .map_err(io_error)?;
            dealer
                .send_multipart([b"".as_slice(), &payload], 0)
                .map_err(io_error)?;
            loop {
                let remaining =
                    deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
                if remaining.is_some_and(|remaining| remaining.is_zero()) {
                    return Err(Error::RpcTimeout("reply deadline exceeded".into()));
                }
                let mut items = [dealer.as_poll_item(zmq::POLLIN)];
                match zmq::poll(
                    &mut items,
                    remaining.map_or(-1, |remaining| {
                        remaining.as_millis().min(i64::MAX as u128).max(1) as i64
                    }),
                ) {
                    Ok(0) => return Err(Error::RpcTimeout("reply deadline exceeded".into())),
                    Ok(_) => {
                        if items[0].is_readable() {
                            return dealer
                                .recv_multipart(0)
                                .map_err(io_error)?
                                .pop()
                                .ok_or_else(|| io_error("empty reply multipart"));
                        }
                    }
                    Err(zmq::Error::EINTR) => continue,
                    Err(e) => return Err(io_error(e)),
                }
            }
        })();
        if exchange.is_err() {
            state.dealers.remove(endpoint);
        }
        exchange
    }).map_err(|error| timeout_context(error, endpoint, path, timeout, "sync"))?;
    let response = encoding.decode(&response)?;
    match response.get("error_code").and_then(Value::as_str) {
        Some("rpc_overloaded") => {
            return Err(Error::RpcBusy(
                response
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("remote RPC ingress is full")
                    .into(),
            ))
        }
        Some("rpc_timeout") => {
            return Err(Error::RpcTimeout(
                response
                    .get("error")
                    .and_then(Value::as_str)
                    .unwrap_or("remote RPC observer expired")
                    .into(),
            ))
        }
        _ => {}
    }
    Ok(response)
}
pub fn close_thread_clients() {
    CLIENT.with(|state| state.borrow_mut().dealers.clear());
    client::close_idle_clients();
}

pub type Handler = Arc<dyn Fn(&str, Value) -> Result<Value> + Send + Sync>;
pub type DeferredHandler = Arc<dyn Fn(&str, Value, ReplyHandle) -> Result<()> + Send + Sync>;
struct Outstanding {
    count: std::sync::atomic::AtomicUsize,
    stopping: AtomicBool,
    drain_lock: Mutex<()>,
    ready: Condvar,
}
impl Default for Outstanding {
    fn default() -> Self {
        Self {
            count: std::sync::atomic::AtomicUsize::new(0),
            stopping: AtomicBool::new(false),
            drain_lock: Mutex::new(()),
            ready: Condvar::new(),
        }
    }
}
impl Outstanding {
    fn try_acquire(self: &Arc<Self>, limit: usize) -> Option<Permit> {
        let mut current = self.count.load(Ordering::Acquire);
        loop {
            if current >= limit {
                return None;
            }
            match self.count.compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Permit(self.clone())),
                Err(actual) => current = actual,
            }
        }
    }
}
struct Permit(Arc<Outstanding>);
impl Drop for Permit {
    fn drop(&mut self) {
        let prev = self.0.count.fetch_sub(1, Ordering::SeqCst);
        if prev == 1 && self.0.stopping.load(Ordering::SeqCst) {
            let _guard = self.0.drain_lock.lock().unwrap();
            self.0.ready.notify_all();
        }
    }
}
struct ReplyState {
    delivery: parking_lot::Mutex<(Option<Permit>, Vec<Vec<u8>>)>,
    commands: MailboxSender<Command>,
    encoding: Encoding,
    completed: AtomicBool,
    has_progress: AtomicBool,
    progress: Mutex<Option<(String, Duration)>>,
    ingress_trace: Option<Box<IngressTrace>>,
}
struct IngressTrace {admitted:f64,dequeued:f64,decoded:std::sync::atomic::AtomicU64}
#[derive(Clone)]
pub struct ReplyHandle(Arc<ReplyState>);
impl ReplyHandle {
    pub(crate) fn ingress_timestamps(&self)->Option<[f64;3]> {
        self.0.ingress_trace.as_ref().map(|trace|[trace.admitted,trace.dequeued,
            f64::from_bits(trace.decoded.load(Ordering::Relaxed))])
    }
    /// Keep ingress capacity and shutdown ownership until the physical reply,
    /// without occupying a socket ingress worker during asynchronous work.
    pub fn complete_future(self, future: impl std::future::Future<Output = Result<Value>> + Send + 'static) {
        self.complete_future_started(future, false);
    }
    /// Begin an explicitly nonblocking native receiver on the admitted ingress
    /// worker. Pending IO resumes on the shared future executor; the same reply
    /// owner retains ingress capacity and the shutdown fence until completion.
    /// Callers must not acquire the GIL or wait synchronously in the first poll.
    pub fn complete_native_future(self, future: impl std::future::Future<Output = Result<Value>> + Send + 'static) {
        self.complete_future_started(future, true);
    }
    fn complete_future_started(self, future: impl std::future::Future<Output = Result<Value>> + Send + 'static, eager: bool) {
        let operation = async move {
            let operation = crate::support::task::catch_result(future, "RPC handler panicked");
            let progress = if self.0.has_progress.load(Ordering::Acquire) {
                self.0.progress.lock().unwrap().clone()
            } else {
                None
            };
            let result = if let Some((token, interval)) = progress {
                let mut operation = Box::pin(operation);
                let mut immediate = None;
                std::future::poll_fn(|cx| {
                    match std::future::Future::poll(operation.as_mut(), cx) {
                        std::task::Poll::Ready(result) => {
                            immediate = Some(result);
                            std::task::Poll::Ready(())
                        }
                        std::task::Poll::Pending => std::task::Poll::Ready(()),
                    }
                })
                .await;
                if let Some(result) = immediate {
                    result
                } else {
                loop {
                    let tick = Box::pin(omni_native_runtime::io::deadline_future(interval));
                    match futures_util::future::select(operation, tick).await {
                        futures_util::future::Either::Left((result, _)) => break result,
                        futures_util::future::Either::Right((tick, remaining)) => {
                            operation = remaining;
                            // A timer failure cannot discard accepted physical IO.
                            if tick.is_err() { break operation.await; }
                            // Same task orders progress before the final reply.
                            // Keep the ingress permit and physical operation owned.
                            if let Ok(payload) = self.0.encoding.encode(&json!({"__rpc_progress_v1__": token})) {
                                let env = self.0.delivery.lock().1.clone();
                                if !env.is_empty() {
                                    let _ = self.0.commands.send(Command::Reply(env, payload));
                                }
                            }
                        }
                    }
                }
                }
            } else {
                operation.await
            };
            let _ = match result {
                Ok(value) => self.complete(value),
                Err(Error::RpcTimeout(message)) => self.fail(&message),
                Err(error) => self.fail(&error.to_string()),
            };
        };
        if eager {crate::support::task::Task::spawn(operation);}
        else {crate::support::task::Task::spawn_background(operation);}
    }
    pub fn complete(&self, value: Value) -> Result<()> {
        let payload = if matches!(&value, Value::Object(map) if map.is_empty()) {
            match self.0.encoding {
                Encoding::Json => b"{}".to_vec(),
                Encoding::MessagePack => vec![0x80],
            }
        } else {
            self.0.encoding.encode(&value)?
        };
        if self.0.completed.swap(true, Ordering::AcqRel) {
            return Err(Error::Runtime("RPC reply already completed".into()));
        }
        let (permit, envelope) = {
            let mut delivery = self.0.delivery.lock();
            (delivery.0.take(), std::mem::take(&mut delivery.1))
        };
        let result = self
            .0
            .commands
            .send(Command::Reply(envelope, payload))
            .map_err(|_| Error::RpcConnection("RPC server closed".into()));
        drop(permit);
        result
    }
    pub fn fail(&self, error: &str) -> Result<()> {
        self.complete(json!({"success":false,"error":error}))
    }
}
impl Drop for ReplyState {
    fn drop(&mut self) {
        if !self.completed.swap(true, Ordering::AcqRel) {
            if let Ok(payload) = self
                .encoding
                .encode(&json!({"success":false,"error":"RPC handler dropped without a reply"}))
            {
                let envelope = std::mem::take(&mut self.delivery.get_mut().1);
                let _ = self
                    .commands
                    .send(Command::Reply(envelope, payload));
            }
        }
    }
}
struct Job {
    envelope: Vec<Vec<u8>>,
    payload: Vec<u8>,
    permit: Permit,
    ingress_trace: Option<Box<IngressTrace>>,
}
/// Lightweight O(1) prefix inspection of a MessagePack RPC frame's first map
/// entry (`__path__`). Control-plane routes (`/_control_flow_work_`,
/// `/_control_flow_lease_`, `/_graph_call_callback_`, `/_cancel_graph_call_`)
/// are small and latency-critical (blocking upstream send/result delivery);
/// giving them bounded priority prevents head-of-line queuing behind large
/// data batches without ever starving regular traffic.
#[inline]
fn is_priority_control_payload(encoding: Encoding, payload: &[u8]) -> bool {
    if !matches!(encoding, Encoding::MessagePack) || payload.len() < 12 {
        return false;
    }
    let first = payload[0];
    let pos = if (0x80..=0x8f).contains(&first) {
        1usize
    } else if first == 0xde {
        3usize
    } else {
        return false;
    };
    // Check key == "__path__" (fixstr len 8 => 0xa8).
    const KEY: &[u8] = b"\xa8__path__";
    if payload.len() < pos + KEY.len() + 1 || &payload[pos..pos + KEY.len()] != KEY {
        return false;
    }
    let vpos = pos + KEY.len();
    let vb = payload[vpos];
    let (vstart, vlen) = if (0xa0..=0xbf).contains(&vb) {
        (vpos + 1, (vb & 0x1f) as usize)
    } else if vb == 0xd9 && payload.len() > vpos + 1 {
        (vpos + 2, payload[vpos + 1] as usize)
    } else {
        return false;
    };
    if payload.len() < vstart + vlen {
        return false;
    }
    matches!(
        &payload[vstart..vstart + vlen],
        b"/_control_flow_work_"
            | b"/_control_flow_lease_"
            | b"/_graph_call_callback_"
            | b"/_cancel_graph_call_"
    )
}
struct JobQueueState {
    priority: std::collections::VecDeque<Job>,
    regular: std::collections::VecDeque<Job>,
    priority_streak: usize,
    sleeping: usize,
    closed: bool,
}
impl JobQueueState {
    #[inline]
    fn len(&self) -> usize {
        self.priority.len() + self.regular.len()
    }
    #[inline]
    fn pop_fair(&mut self) -> Option<Job> {
        // Bounded 4:1 priority ratio so small control/result frames bypass
        // bulk data queues while regular traffic is guaranteed forward progress.
        const MAX_PRIORITY_STREAK: usize = crate::hyperparams::transport::RPC_SERVER_MAX_PRIORITY_STREAK;
        if !self.priority.is_empty()
            && (self.regular.is_empty() || self.priority_streak < MAX_PRIORITY_STREAK)
        {
            self.priority_streak += 1;
            return self.priority.pop_front();
        }
        self.priority_streak = 0;
        if let Some(job) = self.regular.pop_front() {
            return Some(job);
        }
        self.priority.pop_front()
    }
}
struct JobQueue {
    capacity: usize,
    priority_reserve: usize,
    state: parking_lot::Mutex<JobQueueState>,
    ready: parking_lot::Condvar,
}
impl JobQueue {
    fn new(capacity: usize) -> Self {
        let priority_reserve = if capacity <= 1 {
            0
        } else {
            (capacity / crate::hyperparams::transport::RPC_SERVER_PRIORITY_RESERVE_DIVISOR)
                .max(crate::hyperparams::transport::RPC_SERVER_PRIORITY_RESERVE_MIN)
                .min(capacity / 2)
        };
        Self {
            capacity,
            priority_reserve,
            state: parking_lot::Mutex::new(JobQueueState {
                priority: std::collections::VecDeque::with_capacity(capacity.min(64)),
                regular: std::collections::VecDeque::with_capacity(capacity.min(256)),
                priority_streak: 0,
                sleeping: 0,
                closed: false,
            }),
            ready: parking_lot::Condvar::new(),
        }
    }
    fn try_push(&self, job: Job, high_priority: bool) -> std::result::Result<(), Job> {
        let should_wake = {
            let mut state = self.state.lock();
            if state.closed || state.len() >= self.capacity {
                return Err(job);
            }
            if high_priority {
                state.priority.push_back(job);
            } else {
                let regular_limit = self.capacity.saturating_sub(self.priority_reserve).max(1);
                if state.regular.len() >= regular_limit {
                    return Err(job);
                }
                state.regular.push_back(job);
            }
            state.sleeping > 0
        };
        if should_wake {
            self.ready.notify_one();
        }
        Ok(())
    }
    fn pop(&self) -> Option<Job> {
        let mut state = self.state.lock();
        loop {
            if let Some(job) = state.pop_fair() {
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state.sleeping += 1;
            self.ready.wait(&mut state);
            state.sleeping -= 1;
        }
    }
    fn close(&self) {
        let mut state = self.state.lock();
        state.closed = true;
        drop(state);
        self.ready.notify_all();
    }
}
enum Command {
    Reply(Vec<Vec<u8>>, Vec<u8>),
    Quiesce(mpsc::Sender<()>),
    Stop,
}
/// Native RPC primitive; control-flow admission remains in the transport
/// state machine above this layer. Queue capacity is explicit backpressure.
pub struct RpcServer {
    outstanding: Arc<Outstanding>,
    endpoint: String,
    commands: MailboxSender<Command>,
    owner: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    ingress: Option<Arc<JobQueue>>,
}
pub type DirectControlHandler = Arc<
    dyn Fn(&[u8], &ReplyHandle, &mut dyn FnMut()) -> Option<Result<()>> + Send + Sync,
>;

impl ReplyHandle {
    pub(crate) fn set_progress(&self, progress: Option<(String, Duration)>) {
        if let Some(progress) = progress {
            *self.0.progress.lock().unwrap() = Some(progress);
            self.0.has_progress.store(true, Ordering::Release);
        }
    }
    pub(crate) fn mark_decoded_trace(&self) {
        if let Some(trace) = &self.0.ingress_trace {
            trace.decoded.store(
                crate::observability::monotonic_now().to_bits(),
                Ordering::Relaxed,
            );
        }
    }
}

impl RpcServer {
    pub fn start(
        endpoint: &str,
        encoding: Encoding,
        worker_count: usize,
        capacity: usize,
        handler: Handler,
    ) -> Result<Self> {
        Self::start_deferred(
            endpoint,
            encoding,
            worker_count,
            capacity,
            Arc::new(move |path, value, reply| {
                reply.complete(handler(path, value)?)?;
                Ok(())
            }),
        )
    }
    pub fn start_deferred(
        endpoint: &str,
        encoding: Encoding,
        worker_count: usize,
        capacity: usize,
        handler: DeferredHandler,
    ) -> Result<Self> {
        Self::start_deferred_with_direct(endpoint, encoding, worker_count, capacity, handler, None)
    }
    pub fn start_deferred_with_direct(
        endpoint: &str,
        encoding: Encoding,
        worker_count: usize,
        capacity: usize,
        handler: DeferredHandler,
        direct_handler: Option<DirectControlHandler>,
    ) -> Result<Self> {
        if worker_count == 0 || capacity == 0 {
            return Err(io_error("workers and ingress capacity must be positive"));
        }
        let outstanding = Arc::new(Outstanding::default());
        let owner_outstanding = outstanding.clone();
        let (tx, mut rx) = mailbox().map_err(io_error)?;
        let jobs = Arc::new(JobQueue::new(capacity));
        let recv = jobs.clone();
        let (start_tx, start_rx) = mpsc::sync_channel(1);
        let endpoint_owned = endpoint.to_owned();
        let mut owner_jobs = Some(jobs.clone());
        let owner=thread::Builder::new().name("control-flow-zmq-owner".into()).spawn(move||{
            let context=zmq::Context::new();
            let setup=(||{let router=context.socket(zmq::ROUTER)?;router.set_linger(0)?;router.set_rcvhwm(0)?;router.set_sndhwm(0)?;router.bind(&endpoint_owned)?;let bound=router.get_last_endpoint()?.map_err(|_|zmq::Error::EINVAL)?;Ok::<_,zmq::Error>((router,bound))})();
            let(router,bound)=match setup{Ok(v)=>v,Err(e)=>{let _=start_tx.send(Err(io_error(e)));return;}};
            let _=start_tx.send(Ok(bound));
            let overloaded_reply = encoding
                .encode(&json!({"success":false,"error_code":"rpc_overloaded","error":"server overloaded, please retry"}))
                .expect("static overloaded reply");
            let mut batched_replies: ahash::AHashMap<Vec<u8>, Vec<(Vec<u8>, Vec<u8>)>> =
                ahash::AHashMap::with_capacity(16);
            'owner:loop{
                let commands=match rx.drain_limit(256){Ok(commands)=>commands,Err(_)=>break};
                let mut stop_owner = false;
                let flush_peer_replies = |peer_id: Vec<u8>, items: Vec<(Vec<u8>, Vec<u8>)>| {
                    if items.len() == 1 {
                        let (req_id, payload) = items.into_iter().next().unwrap();
                        let _ = router.send_multipart([peer_id.as_slice(), req_id.as_slice(), b"".as_slice(), payload.as_slice()], zmq::DONTWAIT);
                    } else {
                        for chunk in items.chunks(32) {
                            let mut out: Vec<&[u8]> = Vec::with_capacity(2 + chunk.len() * 2);
                            out.push(peer_id.as_slice());
                            out.push(BATCH_FRAME_MAGIC);
                            for (req_id, payload) in chunk {
                                out.push(req_id.as_slice());
                                out.push(payload.as_slice());
                            }
                            let _ = router.send_multipart(out, zmq::DONTWAIT);
                        }
                    }
                };
                for command in commands {
                    match command {
                        Command::Reply(mut envelope, payload) => {
                            if envelope.len() == 3 && envelope[1].len() == 8 && envelope[2].is_empty() {
                                let mut iter = envelope.into_iter();
                                let peer_id = iter.next().unwrap();
                                let req_id = iter.next().unwrap();
                                batched_replies.entry(peer_id).or_default().push((req_id, payload));
                            } else {
                                envelope.push(payload);
                                let _ = router.send_multipart(envelope, zmq::DONTWAIT);
                            }
                        }
                        Command::Quiesce(ack) => {
                            for (peer_id, items) in batched_replies.drain() {
                                flush_peer_replies(peer_id, items);
                            }
                            if let Some(queue) = owner_jobs.take() {
                                queue.close();
                            }
                            let _ = ack.send(());
                        }
                        Command::Stop => {
                            stop_owner = true;
                            break;
                        }
                    }
                }
                for (peer_id, items) in batched_replies.drain() {
                    flush_peer_replies(peer_id, items);
                }
                if stop_owner {
                    break 'owner;
                }
                let mut items=[router.as_poll_item(if owner_jobs.is_some(){zmq::POLLIN}else{zmq::PollEvents::empty()}),zmq::PollItem::from_fd(rx.as_raw_fd(),zmq::POLLIN)];
                match zmq::poll(&mut items,-1){Err(zmq::Error::EINTR)=>continue,Err(_)=>break,Ok(_)=>{}}
                if items[0].is_readable() && owner_jobs.is_some(){for _ in 0..256{let mut frames=match router.recv_multipart(zmq::DONTWAIT){Ok(v)=>v,Err(zmq::Error::EAGAIN)=>break,Err(_)=>break};if frames.len()<2{continue;}
                    if frames.len() >= 4 && frames[1].as_slice() == BATCH_FRAME_MAGIC && (frames.len() - 2) % 2 == 0 {
                        let peer_id = frames[0].clone();
                        let mut iter = frames.into_iter().skip(2);
                        while let (Some(req_id_frame), Some(payload)) = (iter.next(), iter.next()) {
                            let envelope = vec![peer_id.clone(), req_id_frame, Vec::new()];
                            let permit = owner_outstanding.try_acquire(capacity + worker_count);
                            let rejected_envelope = match permit {
                                Some(permit) => {
                                    let prio = is_priority_control_payload(encoding, &payload);
                                    match owner_jobs.as_ref().unwrap().try_push(Job {
                                        envelope,
                                        payload,
                                        permit,
                                        ingress_trace: crate::observability::first_output::FirstOutput::enabled().then(|| Box::new(IngressTrace {
                                            admitted: crate::observability::monotonic_now(),
                                            dequeued: 0.,
                                            decoded: std::sync::atomic::AtomicU64::new(0),
                                        })),
                                    }, prio) {
                                    Ok(()) => None,
                                    Err(job) => Some(job.envelope),
                                    }
                                }
                                None => Some(envelope),
                            };
                            if let Some(mut envelope) = rejected_envelope {envelope.push(overloaded_reply.clone());let _=router.send_multipart(envelope,zmq::DONTWAIT);}
                        }
                        continue;
                    }
                    let payload=frames.pop().unwrap();let envelope=frames;
                    let permit = owner_outstanding.try_acquire(capacity + worker_count);
                    let rejected_envelope = match permit {
                        Some(permit) => {
                            let prio = is_priority_control_payload(encoding, &payload);
                            match owner_jobs.as_ref().unwrap().try_push(Job {
                                envelope,
                                payload,
                                permit,
                                ingress_trace: crate::observability::first_output::FirstOutput::enabled().then(|| Box::new(IngressTrace {
                                    admitted: crate::observability::monotonic_now(),
                                    dequeued: 0.,
                                    decoded: std::sync::atomic::AtomicU64::new(0),
                                })),
                            }, prio) {
                            Ok(()) => None,
                            Err(job) => Some(job.envelope),
                            }
                        }
                        None => Some(envelope),
                    };
                    if let Some(mut envelope) = rejected_envelope {envelope.push(overloaded_reply.clone());let _=router.send_multipart(envelope,zmq::DONTWAIT);}
                }}
            }
        }).map_err(io_error)?;
        let bound = match start_rx.recv_timeout(Duration::from_secs(10)) {
            Ok(Ok(v)) => v,
            Ok(Err(e)) => {
                let _ = owner.join();
                return Err(e);
            }
            Err(e) => {
                let _ = tx.send(Command::Stop);
                let _ = owner.join();
                return Err(io_error(e));
            }
        };
        let mut server = Self {
            outstanding,
            endpoint: bound,
            commands: tx,
            owner: Some(owner),
            workers: vec![],
            ingress: Some(jobs),
        };
        for index in 0..worker_count {
            let rx = recv.clone();
            let tx = server.commands.clone();
            let handler = handler.clone();
            let direct_handler = direct_handler.clone();
            let profile = worker_profile::Profile::new(&server.endpoint, index);
            let worker = thread::Builder::new()
                .name(format!("control-flow-rpc-{index}"))
                .spawn(move || loop {
                    let waiting = worker_profile::Profile::stamp(&profile);
                    let Some(job) = rx.pop() else {
                        break;
                    };
                    let dequeued = worker_profile::Profile::stamp(&profile);
                    let mut ingress_trace=job.ingress_trace;
                    if let Some(trace)=&mut ingress_trace {trace.dequeued=crate::observability::monotonic_now();}
                    let reply = ReplyHandle(Arc::new(ReplyState {
                        ingress_trace,
                        delivery: parking_lot::Mutex::new((Some(job.permit), job.envelope)),
                        commands: tx.clone(),
                        encoding,
                        completed: AtomicBool::new(false),
                        has_progress: AtomicBool::new(false),
                        progress: Mutex::new(None),
                    }));
                    let mut decoded = None;
                    let mut dispatching = None;
                    let response =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
                            if matches!(encoding, Encoding::MessagePack) {
                                if let Some(direct) = &direct_handler {
                                    let mut on_decoded = || {
                                        let stamp = worker_profile::Profile::stamp(&profile);
                                        decoded = stamp;
                                        dispatching = stamp;
                                        reply.mark_decoded_trace();
                                    };
                                    if let Some(outcome) =
                                        direct(&job.payload, &reply, &mut on_decoded)
                                    {
                                        return outcome;
                                    }
                                }
                            }
                            let mut frame = encoding.decode(&job.payload)?;
                            decoded = worker_profile::Profile::stamp(&profile);
                            if let Some(trace)=&reply.0.ingress_trace {
                                trace.decoded.store(crate::observability::monotonic_now().to_bits(),Ordering::Relaxed);
                            }
                            if let (Some(token), Some(milliseconds)) = (
                                frame.get("__rpc_progress_v1__").and_then(Value::as_str),
                                frame.get("__observer_timeout_ms__").and_then(Value::as_f64),
                            ) {
                                if milliseconds.is_finite() && milliseconds > 0.0 {
                                    let interval = crate::support::deadline::duration_from_seconds(milliseconds / 3000.0)?;
                                    reply.set_progress(Some((token.to_owned(), interval.max(Duration::from_millis(1)))));
                                }
                            }
                            let data = frame.as_object_mut()
                                .and_then(|fields| fields.remove("data"))
                                .unwrap_or_else(|| json!({}));
                            let path = frame
                                .get("__path__")
                                .and_then(Value::as_str)
                                .ok_or_else(|| Error::Protocol("missing __path__ field".into()))?;
                            dispatching = worker_profile::Profile::stamp(&profile);
                            handler(
                                path,
                                data,
                                reply.clone(),
                            )
                        }));
                    let returned = worker_profile::Profile::stamp(&profile);
                    match response {
                        Ok(Ok(())) => {}
                        Ok(Err(error)) => {
                            let _ = reply.fail(&error.to_string());
                        }
                        Err(_) => {
                            let _ = reply.fail("RPC handler panicked");
                        }
                    }
                    drop(reply);
                    drop(job.payload);
                    let handed_off = worker_profile::Profile::stamp(&profile);
                    if let Some(profile) = &profile {
                        profile.record([waiting,dequeued,decoded.or(returned),dispatching.or(returned),returned,handed_off]);
                    }
                })
                .map_err(io_error)?;
            server.workers.push(worker);
        }
        Ok(server)
    }
    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
    /// Stop ingress first, finish accepted handlers and submit their replies,
    /// then stop the socket owner. `stop` is idempotent.
    pub fn stop(&mut self) {
        if self.owner.is_none() {
            return;
        }
        if let Some(queue) = self.ingress.take() {
            queue.close();
        }
        let (tx, rx) = mpsc::channel();
        let _ = self.commands.send(Command::Quiesce(tx));
        let _ = rx.recv();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
        self.outstanding.stopping.store(true, Ordering::SeqCst);
        let mut guard = self.outstanding.drain_lock.lock().unwrap();
        while self.outstanding.count.load(Ordering::SeqCst) > 0 {
            guard = self.outstanding.ready.wait(guard).unwrap();
        }
        drop(guard);
        let _ = self.commands.send(Command::Stop);
        if let Some(owner) = self.owner.take() {
            let _ = owner.join();
        }
    }
}
impl Drop for RpcServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod codec_tests {
    use super::*;

    fn previous_encoding(value: &Value) -> Result<Vec<u8>> {
        let mut bytes = Vec::new();
        rmpv::encode::write_value(&mut bytes, &to_msgpack(value)?).map_err(io_error)?;
        Ok(bytes)
    }

    #[test]
    fn borrowed_encoder_matches_previous_wire_bytes_at_marker_boundaries() {
        let mut values = vec![json!(null), json!(false), json!(true), json!(-0.0),
            json!(1.25), json!(f64::MAX), json!(f64::MIN_POSITIVE), json!({}), json!([])];
        for value in [i64::MIN, -2147483649, -2147483648, -32769, -32768,
            -129, -128, -33, -32, -1, 0, 127, 128, 255, 256, 65535, 65536,
            4294967295, 4294967296, i64::MAX] {
            values.push(json!(value));
        }
        values.extend([json!(i64::MAX as u64 + 1), json!(u64::MAX)]);
        for len in [0, 1, 15, 16, 31, 32, 255, 256, 65535, 65536] {
            values.push(json!("x".repeat(len)));
            values.push(json!(vec![json!(null); len]));
        }
        for len in [0, 1, 15, 16, 255, 256] {
            let fields = (0..len).map(|i| (format!("键{i}"), json!([i, "文本", null])))
                .collect::<serde_json::Map<_, _>>();
            values.push(Value::Object(fields));
        }
        values.push(json!({"nested": [{"a": [1, true, "\u{0000}雪", 1.5]}], "z": null}));
        for value in values {
            let encoded = Encoding::MessagePack.encode(&value).unwrap();
            assert_eq!(encoded, previous_encoding(&value).unwrap());
            assert_eq!(Encoding::MessagePack.decode(&encoded).unwrap(), value);
        }
        for text in ["18446744073709551616", "-9223372036854775809"] {
            let value: Value = serde_json::from_str(text).unwrap();
            assert!(previous_encoding(&value).is_err());
            assert!(Encoding::MessagePack.encode(&value).is_err());
            assert!(Encoding::MessagePack.encode(&json!({"nested": [value]})).is_err());
        }
    }

    #[test]
    fn owned_request_body_keeps_storage_and_timeout_contract() {
        let body = json!({"text": "an owned body", "rows": [1, 2, 3]});
        let text = body["text"].as_str().unwrap().as_ptr();
        let rows = body["rows"].as_array().unwrap().as_ptr();
        let frame = request_frame("/owned", body, Duration::from_micros(12345));
        assert_eq!(frame["data"]["text"].as_str().unwrap().as_ptr(), text);
        assert_eq!(frame["data"]["rows"].as_array().unwrap().as_ptr(), rows);
        assert_eq!(frame["__path__"], "/owned");
        assert_eq!(frame["__timeout_ms__"], json!(12.345));
        assert_eq!(frame["__observer_timeout_ms__"], frame["__timeout_ms__"]);
        assert!(frame["__ts__"].as_f64().unwrap() > 0.0);
        assert_eq!(frame.as_object().unwrap().keys().map(String::as_str).collect::<Vec<_>>(),
            ["__path__", "data", "__ts__", "__timeout_ms__", "__observer_timeout_ms__"]);
    }

    #[test]
    fn decoder_retains_malformed_frame_rejections() {
        for bytes in [vec![0x81, 0x01, 0xc0], vec![0x81, 0xa1, 0xff, 0xc0],
            vec![0xcb, 0x7f, 0xf0, 0, 0, 0, 0, 0, 0], vec![0xc0, 0xc0],
            vec![0xc4, 0x01, 0x01], vec![0xd4, 0, 1]] {
            assert!(Encoding::MessagePack.decode(&bytes).is_err(), "{bytes:?}");
        }
    }

    #[test]
    fn priority_control_payload_classification_and_fair_queue_progress() {
        for route in [
            "/_control_flow_work_",
            "/_control_flow_lease_",
            "/_graph_call_callback_",
            "/_cancel_graph_call_",
        ] {
            let frame = request_frame(route, json!({}), Duration::from_secs(1));
            let bytes = Encoding::MessagePack.encode(&frame).unwrap();
            assert!(is_priority_control_payload(Encoding::MessagePack, &bytes));
            assert!(!is_priority_control_payload(Encoding::Json, &bytes));
        }
        let data_frame = request_frame("/_omni_flow_", json!({}), Duration::from_secs(1));
        let data_bytes = Encoding::MessagePack.encode(&data_frame).unwrap();
        assert!(!is_priority_control_payload(Encoding::MessagePack, &data_bytes));
        // Malformed / truncated buffers never panic and classify as regular.
        assert!(!is_priority_control_payload(Encoding::MessagePack, &[]));
        assert!(!is_priority_control_payload(Encoding::MessagePack, &[0x81, 0xa8]));

        let queue = JobQueue::new(16);
        let outstanding = Arc::new(Outstanding::default());
        let make_job = |tag: u8| Job {
            envelope: vec![vec![tag]],
            payload: vec![tag],
            permit: outstanding.try_acquire(32).unwrap(),
            ingress_trace: None,
        };
        assert!(queue.try_push(make_job(10), false).is_ok());
        assert!(queue.try_push(make_job(11), false).is_ok());
        for prio_tag in 1..=6 {
            assert!(queue.try_push(make_job(prio_tag), true).is_ok());
        }
        // Bounded 4:1 ratio: 4 priority jobs, then 1 regular job, then remaining 2 priority, then regular.
        let order: Vec<u8> = (0..8).map(|_| queue.pop().unwrap().payload[0]).collect();
        assert_eq!(order, vec![1, 2, 3, 4, 10, 5, 6, 11]);

        // Regular data frames must stop at `capacity - priority_reserve` so
        // cancel/work/lease control frames are never starved under saturation.
        let saturated = JobQueue::new(16);
        let mut regular_accepted = 0usize;
        for idx in 0..16u8 {
            if saturated.try_push(make_job(idx), false).is_ok() {
                regular_accepted += 1;
            }
        }
        assert_eq!(regular_accepted, 8);
        for idx in 100..108u8 {
            assert!(saturated.try_push(make_job(idx), true).is_ok());
        }
        assert!(saturated.try_push(make_job(200), true).is_err());
    }

    #[test]
    #[ignore = "manual release-mode timing; no machine-specific timing gate"]
    fn encoding_cost_comparison() {
        use std::hint::black_box;
        for width in [1, 32, 256] {
            let value = json!({"__path__": "/event", "data": (0..width).map(|i|
                json!({"id":i,"text":"nested payload".repeat(8),"values":[1,2,3,4,5]}))
                .collect::<Vec<_>>()});
            assert_eq!(previous_encoding(&value).unwrap(), Encoding::MessagePack.encode(&value).unwrap());
            let count = 5000;
            for round in 0..6 {
                let mut times = [0.0; 2];
                for method in if round % 2 == 0 { [0, 1] } else { [1, 0] } {
                    let start = Instant::now();
                    for _ in 0..count {
                        let bytes = if method == 0 { previous_encoding(black_box(&value)) }
                            else { Encoding::MessagePack.encode(black_box(&value)) }.unwrap();
                        black_box(bytes);
                    }
                    times[method] = start.elapsed().as_secs_f64() * 1e9 / count as f64;
                }
                println!("width={width} round={round} previous_ns={:.1} borrowed_ns={:.1}", times[0], times[1]);
            }
        }
    }
}

#[cfg(test)]
#[path = "tests.rs"]
mod extended_codec_tests;

mod borrowed_msgpack;
#[allow(dead_code)]
pub(crate) mod direct_decode;
mod direct_msgpack;
mod msgpack_reader;
#[cfg(test)]
mod msgpack_decode_tests;
