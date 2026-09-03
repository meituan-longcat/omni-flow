//! Optional Rust ZMQ transport primitives for omni-flow.
//!
//! `ipc_rpc` is the Phase 1 thread-local IPC DEALER client. `RustIpcRouter` is
//! the Phase 2 IPC ROUTER: one Rust owner thread exclusively polls/uses the
//! ROUTER socket while Python continues to own route lookup and async handler
//! scheduling. Python workers submit encoded replies back through a bounded
//! channel; they never access the ROUTER socket.

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::net::UnixStream;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use pyo3::exceptions::{PyRuntimeError, PyTimeoutError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList};

struct ThreadLocalState {
    // Fields drop in declaration order: sockets must therefore precede the
    // context, so `zmq_ctx_term` never waits for still-live DEALER sockets.
    dealers: HashMap<String, zmq::Socket>,
    context: zmq::Context,
}

impl Default for ThreadLocalState {
    fn default() -> Self {
        Self {
            dealers: HashMap::new(),
            context: zmq::Context::new(),
        }
    }
}

thread_local! {
    static STATE: RefCell<ThreadLocalState> = RefCell::new(ThreadLocalState::default());
}

fn rpc(endpoint: &str, payload: &[u8], timeout: Duration) -> Result<Vec<u8>, RpcError> {
    STATE.with(|state| {
        let mut state = state.borrow_mut();
        if !state.dealers.contains_key(endpoint) {
            let dealer = state.context.socket(zmq::DEALER)?;
            dealer.set_linger(0)?;
            dealer.connect(endpoint)?;
            state.dealers.insert(endpoint.to_owned(), dealer);
        }
        let dealer = state
            .dealers
            .get(endpoint)
            .expect("dealer inserted before use");
        let result = (|| {
            dealer.send_multipart([b"".as_slice(), payload], 0)?;
            let mut items = [dealer.as_poll_item(zmq::POLLIN)];
            let timeout_ms = timeout.as_millis().min(i64::MAX as u128) as i64;
            if zmq::poll(&mut items, timeout_ms)? == 0 || !items[0].is_readable() {
                return Err(RpcError::Timeout);
            }
            dealer
                .recv_multipart(0)?
                .last()
                .cloned()
                .ok_or(RpcError::Protocol("empty response multipart message"))
        })();
        // A transport error can leave a late reply queued on the DEALER.
        if result.is_err() {
            state.dealers.remove(endpoint);
        }
        result
    })
}

#[derive(Debug)]
enum RpcError {
    Zmq(zmq::Error),
    Timeout,
    Protocol(&'static str),
}
impl From<zmq::Error> for RpcError {
    fn from(error: zmq::Error) -> Self {
        Self::Zmq(error)
    }
}
impl std::fmt::Display for RpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zmq(error) => write!(f, "ZMQ IPC RPC failed: {error}"),
            Self::Timeout => write!(f, "IPC ZMQ request timed out"),
            Self::Protocol(detail) => write!(f, "IPC ZMQ protocol error: {detail}"),
        }
    }
}

#[pyfunction]
fn ipc_rpc<'py>(
    py: Python<'py>,
    ipc_path: &str,
    payload: &[u8],
    timeout_ms: u64,
) -> PyResult<Bound<'py, PyBytes>> {
    let endpoint = format!("ipc://{ipc_path}");
    match py.allow_threads(|| rpc(&endpoint, payload, Duration::from_millis(timeout_ms))) {
        Ok(response) => Ok(PyBytes::new(py, &response)),
        Err(RpcError::Timeout) => Err(PyTimeoutError::new_err(format!(
            "IPC ZMQ request timed out after {timeout_ms}ms"
        ))),
        Err(error) => Err(PyRuntimeError::new_err(error.to_string())),
    }
}

#[pyfunction]
fn discard_thread_local_dealer(ipc_path: &str) {
    let endpoint = format!("ipc://{ipc_path}");
    STATE.with(|state| {
        state.borrow_mut().dealers.remove(&endpoint);
    });
}

#[pyfunction]
fn close_thread_local_dealers() {
    STATE.with(|state| state.borrow_mut().dealers.clear());
}

enum RouterCommand {
    Reply(Vec<u8>, Vec<u8>, Instant),
    Stop,
}

#[derive(Default)]
struct RouterMetrics {
    reply_count: AtomicU64,
    reply_queue_wait_ns_total: AtomicU64,
    reply_queue_wait_ns_max: AtomicU64,
}

impl RouterMetrics {
    fn record_reply_queue_wait(&self, elapsed: Duration) {
        let elapsed_ns = elapsed.as_nanos().min(u64::MAX as u128) as u64;
        self.reply_count.fetch_add(1, Ordering::Relaxed);
        self.reply_queue_wait_ns_total
            .fetch_add(elapsed_ns, Ordering::Relaxed);
        self.reply_queue_wait_ns_max
            .fetch_max(elapsed_ns, Ordering::Relaxed);
    }
}

type IngressRequest = (Vec<u8>, Vec<u8>);

struct RouterState {
    command_tx: Option<mpsc::SyncSender<RouterCommand>>,
    // Python owns consumption of this mailbox. The ROUTER owner only uses
    // try_send, so it never waits for the GIL or Python dispatch work.
    ingress_rx: Option<Arc<Mutex<mpsc::Receiver<IngressRequest>>>>,
    // A byte written here makes the Rust owner thread immediately poll the
    // command queue. `mpsc::Receiver` itself cannot be included in zmq::poll.
    wake_writer: Option<UnixStream>,
    owner: Option<JoinHandle<()>>,
    metrics: Arc<RouterMetrics>,
}

/// Rust-owned IPC ROUTER. The owner receives raw ingress into a bounded
/// mailbox; Python pulls that mailbox separately and submits eventual replies
/// through `send_reply`. Thus the ROUTER socket remains single-owner in Rust
/// and never synchronously enters Python.
#[pyclass]
struct RustIpcRouter {
    state: Arc<Mutex<RouterState>>,
}

#[pymethods]
impl RustIpcRouter {
    #[new]
    fn new() -> Self {
        Self {
            state: Arc::new(Mutex::new(RouterState {
                command_tx: None,
                ingress_rx: None,
                wake_writer: None,
                owner: None,
                metrics: Arc::new(RouterMetrics::default()),
            })),
        }
    }

    fn start(
        &self,
        py: Python<'_>,
        ipc_path: String,
        reply_queue_capacity: usize,
        ingress_queue_capacity: usize,
        max_ingress_batch: usize,
    ) -> PyResult<()> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Rust IPC router state poisoned"))?;
        if state.owner.is_some() {
            return Err(PyRuntimeError::new_err("Rust IPC router already started"));
        }
        let (command_tx, command_rx) = mpsc::sync_channel(reply_queue_capacity.max(1));
        let (ingress_tx, ingress_rx) = mpsc::sync_channel(ingress_queue_capacity.max(1));
        let ingress_rx = Arc::new(Mutex::new(ingress_rx));
        let (wake_reader, wake_writer) = UnixStream::pair().map_err(|error| {
            PyRuntimeError::new_err(format!("Rust IPC router wakeup pipe failed: {error}"))
        })?;
        wake_reader.set_nonblocking(true).map_err(|error| {
            PyRuntimeError::new_err(format!("Rust IPC router wakeup setup failed: {error}"))
        })?;
        wake_writer.set_nonblocking(true).map_err(|error| {
            PyRuntimeError::new_err(format!("Rust IPC router wakeup setup failed: {error}"))
        })?;
        let metrics = state.metrics.clone();
        let max_ingress_batch = max_ingress_batch.max(1);
        let (started_tx, started_rx) = mpsc::sync_channel(1);
        let endpoint = format!("ipc://{ipc_path}");
        let owner = thread::Builder::new()
            .name("omni-flow-rust-ipc-router".into())
            .spawn(move || {
                let startup = (|| -> Result<(zmq::Context, zmq::Socket), zmq::Error> {
                    let context = zmq::Context::new();
                    let router = context.socket(zmq::ROUTER)?;
                    router.set_linger(0)?;
                    router.bind(&endpoint)?;
                    Ok((context, router))
                })();
                match startup {
                    Err(error) => {
                        let _ = started_tx.send(Err(error.to_string()));
                        return;
                    }
                    Ok((_context, router)) => {
                        let _ = started_tx.send(Ok(()));
                        let mut running = true;
                        while running {
                            // Match the Python implementation's reply-first behavior: drain all
                            // completed replies before sleeping or accepting another ingress frame.
                            // Unlike the former mpsc-only design, wake_reader makes this immediate.
                            loop {
                                match command_rx.try_recv() {
                                    Ok(RouterCommand::Reply(identity, payload, queued_at)) => {
                                        metrics.record_reply_queue_wait(queued_at.elapsed());
                                        let _ =
                                            router.send_multipart([identity, vec![], payload], 0);
                                    }
                                    Ok(RouterCommand::Stop)
                                    | Err(mpsc::TryRecvError::Disconnected) => {
                                        running = false;
                                        break;
                                    }
                                    Err(mpsc::TryRecvError::Empty) => break,
                                }
                            }
                            if !running {
                                break;
                            }

                            let mut items = [
                                router.as_poll_item(zmq::POLLIN),
                                zmq::PollItem::from_fd(wake_reader.as_raw_fd(), zmq::POLLIN),
                            ];
                            // Both ingress and egress are event sources. There is intentionally
                            // no periodic timeout: it previously imposed up to 10ms per reply burst.
                            if zmq::poll(&mut items, -1).is_err() {
                                break;
                            }
                            if items[1].is_readable() {
                                let mut wake_bytes = [0_u8; 256];
                                loop {
                                    match (&wake_reader).read(&mut wake_bytes) {
                                        Ok(0) => {
                                            running = false;
                                            break;
                                        }
                                        Ok(_) => continue,
                                        Err(error) if error.kind() == ErrorKind::WouldBlock => {
                                            break
                                        }
                                        Err(_) => {
                                            running = false;
                                            break;
                                        }
                                    }
                                }
                            }
                            if !running || !items[0].is_readable() {
                                continue;
                            }
                            let mut ingress_batch = Vec::with_capacity(max_ingress_batch);
                            while ingress_batch.len() < max_ingress_batch {
                                let frames = match router.recv_multipart(zmq::DONTWAIT) {
                                    Ok(frames) => frames,
                                    Err(zmq::Error::EAGAIN) => break,
                                    Err(_) => break,
                                };
                                if frames.len() < 2 {
                                    continue;
                                }
                                let Some(payload) = frames.last() else {
                                    continue;
                                };
                                ingress_batch.push((frames[0].clone(), payload.clone()));
                            }
                            for (identity, payload) in ingress_batch {
                                // Never block the socket owner here: a full Python-facing
                                // mailbox is explicit admission control, not a reason to wait
                                // for the GIL. Reply directly while the ROUTER is owned here.
                                if ingress_tx.try_send((identity.clone(), payload)).is_err() {
                                    let overload = b"\x82\xa7success\xc2\xa5error\xdb\x00\x1fserver overloaded, please retry";
                                    let _ = router.send_multipart(
                                        [identity, vec![], overload.to_vec()],
                                        0,
                                    );
                                }
                            }
                        }
                        // During graceful shutdown, dispatchers can still submit replies before Python joins them.
                        while let Ok(RouterCommand::Reply(identity, payload, queued_at)) =
                            command_rx.try_recv()
                        {
                            metrics.record_reply_queue_wait(queued_at.elapsed());
                            let _ = router.send_multipart([identity, vec![], payload], 0);
                        }
                    }
                }
            })
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        // `Receiver` is Send but not Sync; move it into the GIL-free closure
        // rather than capturing it by shared reference.
        match py.allow_threads(move || started_rx.recv_timeout(Duration::from_secs(10))) {
            Ok(Ok(())) => {
                state.command_tx = Some(command_tx);
                state.ingress_rx = Some(ingress_rx);
                state.wake_writer = Some(wake_writer);
                state.owner = Some(owner);
                Ok(())
            }
            Ok(Err(error)) => {
                let _ = owner.join();
                Err(PyRuntimeError::new_err(format!(
                    "Rust IPC router bind failed: {error}"
                )))
            }
            Err(error) => {
                let _ = owner.join();
                Err(PyRuntimeError::new_err(format!(
                    "Rust IPC router startup failed: {error}"
                )))
            }
        }
    }

    /// Waits for one ingress item without holding the GIL, then drains further
    /// items already queued. Only the Python dispatcher calls this method.
    fn recv_ingress_batch<'py>(
        &self,
        py: Python<'py>,
        max_items: usize,
        timeout_ms: u64,
    ) -> PyResult<Bound<'py, PyList>> {
        let receiver = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Rust IPC router state poisoned"))?
            .ingress_rx
            .clone()
            .ok_or_else(|| PyRuntimeError::new_err("Rust IPC router ingress is not running"))?;
        let max_items = max_items.max(1);
        let batch: Vec<IngressRequest> = py
            .allow_threads(move || {
                let receiver = receiver
                    .lock()
                    .map_err(|_| "Rust IPC ingress receiver poisoned")?;
                let mut batch = Vec::with_capacity(max_items);
                match receiver.recv_timeout(Duration::from_millis(timeout_ms)) {
                    Ok(request) => batch.push(request),
                    Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                        return Ok(batch)
                    }
                }
                while batch.len() < max_items {
                    match receiver.try_recv() {
                        Ok(request) => batch.push(request),
                        Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected) => break,
                    }
                }
                Ok(batch)
            })
            .map_err(|error: &'static str| PyRuntimeError::new_err(error))?;
        let result = PyList::empty(py);
        for (identity, payload) in batch {
            result.append((PyBytes::new(py, &identity), PyBytes::new(py, &payload)))?;
        }
        Ok(result)
    }

    fn send_reply(&self, py: Python<'_>, identity: &[u8], payload: &[u8]) -> PyResult<()> {
        let (tx, wake_writer) = {
            let state = self
                .state
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Rust IPC router state poisoned"))?;
            (
                state
                    .command_tx
                    .clone()
                    .ok_or_else(|| PyRuntimeError::new_err("Rust IPC router is not running"))?,
                state
                    .wake_writer
                    .as_ref()
                    .ok_or_else(|| {
                        PyRuntimeError::new_err("Rust IPC router wakeup is not running")
                    })?
                    .try_clone()
                    .map_err(|error| {
                        PyRuntimeError::new_err(format!(
                            "Rust IPC router wakeup clone failed: {error}"
                        ))
                    })?,
            )
        };
        let command = RouterCommand::Reply(identity.to_vec(), payload.to_vec(), Instant::now());
        // Bounded egress provides backpressure while preserving request/reply
        // correctness. The wakeup byte is sent only after the command is visible.
        py.allow_threads(move || {
            tx.send(command)
                .map_err(|_| "Rust IPC router reply channel is closed")?;
            let mut wake_writer = wake_writer;
            match wake_writer.write(&[1]) {
                Ok(_) => Ok(()),
                Err(error) if error.kind() == ErrorKind::WouldBlock => Ok(()),
                Err(_) => Err("Rust IPC router wakeup channel is closed"),
            }
        })
        .map_err(PyRuntimeError::new_err)
    }

    /// Returns (reply_count, average_queue_to_router_send_us, max_queue_to_router_send_us).
    /// These counters are cumulative for one router lifetime and are intended
    /// for e2e diagnostics without adding per-frame Python logging overhead.
    fn egress_stats(&self) -> PyResult<(u64, f64, f64)> {
        let metrics = self
            .state
            .lock()
            .map_err(|_| PyRuntimeError::new_err("Rust IPC router state poisoned"))?
            .metrics
            .clone();
        let count = metrics.reply_count.load(Ordering::Relaxed);
        let total = metrics.reply_queue_wait_ns_total.load(Ordering::Relaxed);
        let max = metrics.reply_queue_wait_ns_max.load(Ordering::Relaxed);
        let average_us = if count == 0 {
            0.0
        } else {
            total as f64 / count as f64 / 1_000.0
        };
        Ok((count, average_us, max as f64 / 1_000.0))
    }

    fn stop(&self, py: Python<'_>) -> PyResult<()> {
        let (tx, _ingress_rx, mut wake_writer, owner) = {
            let mut state = self
                .state
                .lock()
                .map_err(|_| PyRuntimeError::new_err("Rust IPC router state poisoned"))?;
            (
                state.command_tx.take(),
                state.ingress_rx.take(),
                state.wake_writer.take(),
                state.owner.take(),
            )
        };
        if let Some(tx) = tx {
            let _ = tx.send(RouterCommand::Stop);
        }
        if let Some(wake_writer) = wake_writer.as_mut() {
            let _ = wake_writer.write(&[1]);
        }
        if let Some(owner) = owner {
            py.allow_threads(|| owner.join())
                .map_err(|_| PyRuntimeError::new_err("Rust IPC router owner thread panicked"))?;
        }
        Ok(())
    }
}

#[pymodule]
fn omni_flow_zmq_rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(ipc_rpc, module)?)?;
    module.add_function(wrap_pyfunction!(discard_thread_local_dealer, module)?)?;
    module.add_function(wrap_pyfunction!(close_thread_local_dealers, module)?)?;
    module.add_class::<RustIpcRouter>()?;
    Ok(())
}
