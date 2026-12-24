//! Multiplex native outbound RPCs on one socket owner. A blocked peer never
//! occupies a future worker or prevents a sibling fence from being sent.
use super::{request_frame, Encoding};
use crate::support::promise::{promise, Resolver};
use crate::{Error, Result};
use ahash::AHashMap;
use serde_json::{json, Value};
use std::collections::VecDeque;
use std::os::fd::AsRawFd;
use std::sync::OnceLock;
use omni_native_runtime::unix_mailbox::{mailbox, MailboxReceiver, MailboxSender};
use std::time::{Duration, Instant};

fn io_error(error: impl std::fmt::Display) -> Error {
    Error::Runtime(format!("ZMQ RPC: {error}"))
}
struct Request {
    endpoint: String,
    payload: Vec<u8>,
    encoding: Encoding,
    deadline: Option<Instant>,
    progress: Option<(String, Duration)>,
    reply: Resolver<Result<Value>>,
    diagnostic: Option<RequestDiagnostic>,
    causal: crate::observability::first_output::FirstOutput,
}
// Temporary bounded, opt-in diagnostics. connect() only queues ZMQ's
// asynchronous handshake; its API duration is not network-ready latency.
struct RequestDiagnostic {
    submitted: Instant,
    queue_us: f64,
    create_us: f64,
    connect_api_us: f64,
    send_api_us: f64,
    reused: bool,
    pending_at_send: usize,
}
impl RequestDiagnostic {
    fn new() -> Option<Self> {
        static ON: OnceLock<bool> = OnceLock::new();
        ON.get_or_init(|| std::env::var_os("OMNI_FLOW_RPC_DIAGNOSTICS").is_some())
            .then(|| Self { submitted: Instant::now(), queue_us: 0., create_us: 0.,
                connect_api_us: 0., send_api_us: 0., reused: false, pending_at_send: 0 })
    }
}
#[derive(Default)]
struct RpcDiagnostics {
    rows: Vec<(String, RequestDiagnostic, f64, bool)>,
    reported: usize,
}
impl RpcDiagnostics {
    const LIMIT: usize = crate::hyperparams::transport::RPC_CLIENT_DIAGNOSTICS_LIMIT;
    fn record(&mut self, request: &mut Request, ok: bool) {
        if let Some(diagnostic) = request.diagnostic.take() {
            if self.rows.len() < Self::LIMIT {
                let total_us = diagnostic.submitted.elapsed().as_secs_f64() * 1e6;
                self.rows.push((request.endpoint.clone(), diagnostic, total_us, ok));
                if self.rows.len() == Self::LIMIT { self.report(); }
            }
        }
    }
    fn report(&mut self) {
        if self.rows.is_empty() || self.rows.len() == self.reported { return; }
        self.reported = self.rows.len();
        let mut endpoints = std::collections::BTreeMap::<&str, Vec<_>>::new();
        for row in &self.rows { endpoints.entry(&row.0).or_default().push(row); }
        let stats = |mut values: Vec<f64>| {
            if values.is_empty() { return Value::Null; }
            values.sort_by(f64::total_cmp);
            let n = values.len();
            let quantile = |p: f64| values[((n as f64 * p).ceil() as usize).saturating_sub(1).min(n-1)];
            json!({"avg":values.iter().sum::<f64>() / n as f64,"p95":quantile(0.95),"p99":quantile(0.99),"max":values[n-1]})
        };
        let endpoints: Vec<_> = endpoints.into_iter().map(|(endpoint, rows)| {
            json!({"endpoint":endpoint,"count":rows.len(),"created":rows.iter().filter(|r|!r.1.reused).count(),
                "reused":rows.iter().filter(|r|r.1.reused).count(),"errors":rows.iter().filter(|r|!r.3).count(),
                "max_pending_at_send":rows.iter().map(|r|r.1.pending_at_send).max(),
                "queue_us":stats(rows.iter().map(|r|r.1.queue_us).collect()),
                "create_us":stats(rows.iter().filter(|r|!r.1.reused).map(|r|r.1.create_us).collect()),
                "connect_api_us":stats(rows.iter().filter(|r|!r.1.reused).map(|r|r.1.connect_api_us).collect()),
                "send_api_us":stats(rows.iter().map(|r|r.1.send_api_us).collect()),
                "roundtrip_us":stats(rows.iter().map(|r|r.2).collect())})
        }).collect();
        eprintln!("OMNI_FLOW_RPC_DIAGNOSTICS {}",json!({"limit":Self::LIMIT,"sampled":self.rows.len(),"endpoints":endpoints}));
    }
}
struct Peer {
    endpoint: String,
    socket: zmq::Socket,
    cache_epoch: u64,
    pending: AHashMap<u64, Request>,
    send_queue: VecDeque<(u64, Request)>,
    earliest_deadline: Option<Instant>,
}
impl Peer {
    fn is_idle(&self) -> bool {
        self.pending.is_empty() && self.send_queue.is_empty()
    }
    fn note_deadline(&mut self, deadline: Option<Instant>) {
        if let Some(deadline) = deadline {
            self.earliest_deadline = Some(match self.earliest_deadline {
                Some(current) => current.min(deadline),
                None => deadline,
            });
        }
    }
    fn recompute_deadline(&mut self) {
        self.earliest_deadline = self
            .pending
            .values()
            .chain(self.send_queue.iter().map(|(_, req)| req))
            .filter_map(|req| req.deadline)
            .min();
    }
}

const MAX_WIRE_BATCH: usize = crate::hyperparams::transport::RPC_CLIENT_MAX_WIRE_BATCH;

fn handle_reply_frame(
    peer: &mut Peer,
    req_id: u64,
    payload: &[u8],
    diagnostics: &mut RpcDiagnostics,
) {
    let Some(mut request) = peer.pending.remove(&req_id) else {
        return;
    };
    let mut response = if matches!(request.encoding, Encoding::MessagePack) && payload == [0x80] {
        Ok(Value::Object(serde_json::Map::new()))
    } else {
        decode(request.encoding, payload)
    };
    if let Ok(value) = &response {
        if value.get("__rpc_progress_v1__").is_some() {
            if let Some((token, timeout)) = &request.progress {
                if *value == json!({"__rpc_progress_v1__": token}) {
                    request.deadline = crate::support::deadline::after(*timeout);
                    peer.pending.insert(req_id, request);
                    return;
                }
            }
            response = Err(Error::Protocol("RPC progress identity mismatch".into()));
        }
    }
    request.causal.mark("rpc_final_reply");
    diagnostics.record(&mut request, response.is_ok());
    request.reply.resolve(response);
}

fn flush_peer_send_queue(peer: &mut Peer, diagnostics: &mut RpcDiagnostics) {
    let now = Instant::now();
    while !peer.send_queue.is_empty() {
        let mut batch: Vec<(u64, Request)> = Vec::with_capacity(peer.send_queue.len().min(MAX_WIRE_BATCH));
        while batch.len() < MAX_WIRE_BATCH {
            let Some((req_id, mut request)) = peer.send_queue.pop_front() else {
                break;
            };
            if request.deadline.is_some_and(|deadline| now >= deadline) {
                diagnostics.record(&mut request, false);
                request.reply.resolve(Err(Error::RpcTimeout(
                    "reply deadline exceeded while queued for socket send".into(),
                )));
                continue;
            }
            batch.push((req_id, request));
        }
        if batch.is_empty() {
            break;
        }
        if batch.len() == 1 {
            let (req_id, mut request) = batch.pop().unwrap();
            let started = request.diagnostic.as_ref().map(|_| Instant::now());
            let id_bytes = req_id.to_be_bytes();
            match peer.socket.send_multipart(
                [id_bytes.as_slice(), b"".as_slice(), &request.payload],
                zmq::DONTWAIT,
            ) {
                Ok(()) => {
                    request.causal.mark("rpc_sent");
                    if let (Some(diagnostic), Some(started)) = (&mut request.diagnostic, started) {
                        diagnostic.send_api_us = started.elapsed().as_secs_f64() * 1e6;
                    }
                    drop(std::mem::take(&mut request.payload));
                    peer.pending.insert(req_id, request);
                }
                Err(zmq::Error::EAGAIN) => {
                    peer.send_queue.push_front((req_id, request));
                    break;
                }
                Err(error) => {
                    diagnostics.record(&mut request, false);
                    request.reply.resolve(Err(io_error(error)));
                }
            }
            continue;
        }
        let started = batch.iter().any(|(_, r)| r.diagnostic.is_some()).then(Instant::now);
        let mut id_frames: Vec<[u8; 8]> = Vec::with_capacity(batch.len());
        for (req_id, _) in &batch {
            id_frames.push(req_id.to_be_bytes());
        }
        let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + batch.len() * 2);
        parts.push(super::BATCH_FRAME_MAGIC);
        for (idx, (_, req)) in batch.iter().enumerate() {
            parts.push(id_frames[idx].as_slice());
            parts.push(req.payload.as_slice());
        }
        match peer.socket.send_multipart(parts, zmq::DONTWAIT) {
            Ok(()) => {
                let elapsed_us = started.map(|s| s.elapsed().as_secs_f64() * 1e6);
                for (req_id, mut request) in batch {
                    request.causal.mark("rpc_sent");
                    if let (Some(diagnostic), Some(us)) = (&mut request.diagnostic, elapsed_us) {
                        diagnostic.send_api_us = us;
                    }
                    drop(std::mem::take(&mut request.payload));
                    peer.pending.insert(req_id, request);
                }
            }
            Err(zmq::Error::EAGAIN) => {
                for item in batch.into_iter().rev() {
                    peer.send_queue.push_front(item);
                }
                break;
            }
            Err(error) => {
                let err = io_error(error);
                for (_, mut request) in batch {
                    diagnostics.record(&mut request, false);
                    request.reply.resolve(Err(err.clone()));
                }
            }
        }
    }
}
enum Command {
    Request(Request),
    ClearIdle,
    #[cfg(test)]
    DiagnosticCheckpoint(Resolver<()>),
}
struct Client {
    send: MailboxSender<Command>,
}
static CLIENT: OnceLock<std::result::Result<Client, String>> = OnceLock::new();
impl Client {
    fn start() -> Result<Self> {
        let (send, receive) = mailbox().map_err(io_error)?;
        std::thread::Builder::new()
            .name("control-flow-rpc-client".into())
            .spawn(move || serve(receive))
            .map_err(io_error)?;
        Ok(Self { send })
    }
    fn submit(&self, request: Request) -> Result<()> {
        self.send
            .send(Command::Request(request))
            .map_err(|_| Error::RpcConnection("RPC client owner stopped".into()))?;
        Ok(())
    }
}
fn client() -> Result<&'static Client> {
    CLIENT
        .get_or_init(|| Client::start().map_err(|error| error.to_string()))
        .as_ref()
        .map_err(|error| Error::RpcConnection(error.clone()))
}
pub async fn request_async(
    endpoint: &str,
    path: &str,
    data: Value,
    timeout: Duration,
    encoding: Encoding,
) -> Result<Value> {
    request_owned(endpoint, path, data, timeout, encoding, false, Default::default()).await
}

/// Physical operations may wait for resource capacity. A negotiated progress
/// reply renews peer liveness only; it never completes the physical receipt.
pub async fn request_physical_async(
    endpoint: &str, path: &str, data: Value, timeout: Duration, encoding: Encoding,
) -> Result<Value> {
    request_owned(endpoint, path, data, timeout, encoding, true, Default::default()).await
}

/// Directly encode a serializable RPC request body into the wire frame without
/// building an intermediate `serde_json::Value` tree.
pub(crate) async fn request_traced_serializable_async<T: serde::Serialize>(
    endpoint: &str,
    path: &str,
    data: &T,
    timeout: Duration,
    encoding: Encoding,
    physical: bool,
    causal: crate::observability::first_output::FirstOutput,
) -> Result<Value> {
    if timeout.is_zero() {
        return Err(io_error("timeout must be positive"));
    }
    let deadline = crate::support::deadline::after(timeout);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let progress = physical.then(|| {
        let token = NEXT
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .to_string();
        (token, timeout)
    });
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64();
    let milliseconds = timeout.as_secs_f64() * 1000.0;
    #[derive(serde::Serialize)]
    struct DirectRequestFrame<'a, T: serde::Serialize> {
        __path__: &'a str,
        data: &'a T,
        __ts__: f64,
        __timeout_ms__: f64,
        __observer_timeout_ms__: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        __rpc_progress_v1__: Option<&'a str>,
    }
    let frame = DirectRequestFrame {
        __path__: path,
        data,
        __ts__: ts,
        __timeout_ms__: milliseconds,
        __observer_timeout_ms__: milliseconds,
        __rpc_progress_v1__: progress.as_ref().map(|(token, _)| token.as_str()),
    };
    causal.mark("rpc_framed");
    let (reply, completed) = promise();
    let payload = encoding.encode_serializable(&frame)?;
    causal.mark("rpc_encoded");
    causal.mark("rpc_submitted");
    client()?.submit(Request {
        endpoint: endpoint.into(),
        payload,
        encoding,
        deadline,
        progress,
        reply,
        diagnostic: RequestDiagnostic::new(),
        causal,
    })?;
    completed
        .await
        .ok_or_else(|| Error::RpcConnection("RPC client owner stopped".into()))?
        .map_err(|error| super::timeout_context(error, endpoint, path, timeout, "async"))
}
async fn request_owned(
    endpoint: &str, path: &str, data: Value, timeout: Duration, encoding: Encoding,
    physical: bool, causal:crate::observability::first_output::FirstOutput,
) -> Result<Value> {
    if timeout.is_zero() {
        return Err(io_error("timeout must be positive"));
    }
    let deadline = crate::support::deadline::after(timeout);
    let mut frame = request_frame(path, data, timeout);
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let progress = physical.then(|| {
        let token = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed).to_string();
        frame["__rpc_progress_v1__"] = json!(token);
        (token, timeout)
    });
    causal.mark("rpc_framed");
    let (reply, completed) = promise();
    let payload = encoding.encode(&frame)?;
    causal.mark("rpc_encoded");
    drop(frame);
    causal.mark("rpc_submitted");
    client()?.submit(Request {
        endpoint: endpoint.into(),
        payload,
        encoding,
        deadline,
        progress,
        reply,
        diagnostic: RequestDiagnostic::new(),
        causal,
    })?;
    // Dropping the observer leaves the accepted socket exchange owned by the
    // I/O thread until its physical reply or deadline; it cannot poison reuse.
    completed
        .await
        .ok_or_else(|| Error::RpcConnection("RPC client owner stopped".into()))?
        .map_err(|error| super::timeout_context(error, endpoint, path, timeout, "async"))
}
fn decode(encoding: Encoding, bytes: &[u8]) -> Result<Value> {
    if matches!((encoding, bytes), (Encoding::MessagePack, [0x80]) | (Encoding::Json, b"{}")) {
        return Ok(Value::Object(serde_json::Map::new()));
    }
    let response = encoding.decode(bytes)?;
    match response.get("error_code").and_then(Value::as_str) {
        Some("rpc_overloaded") => Err(Error::RpcBusy(
            response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("remote RPC ingress is full")
                .into(),
        )),
        Some("rpc_timeout") => Err(Error::RpcTimeout(
            response
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("remote RPC observer expired")
                .into(),
        )),
        _ => Ok(response),
    }
}
pub(super) fn close_idle_clients() {
    if let Some(Ok(client)) = CLIENT.get() {
        let _ = client.send.send(Command::ClearIdle);
    }
}
fn serve(mut receive: MailboxReceiver<Command>) {
    let context = zmq::Context::new();
    let mut peers: Vec<Option<Peer>> = Vec::new();
    let mut free_slots: Vec<usize> = Vec::new();
    let mut endpoint_to_id: AHashMap<String, usize> = AHashMap::new();
    let mut dirty_peers: Vec<usize> = Vec::new();
    let mut poll_ids: Vec<usize> = Vec::new();
    let mut poll_events: Vec<(bool, bool)> = Vec::new();
    let mut diagnostics = RpcDiagnostics::default();
    let (mut next_req_id, mut cache_epoch) = (1u64, 0u64);
    const MAX_IDLE_PEERS: usize = crate::hyperparams::transport::RPC_CLIENT_MAX_IDLE_PEERS;
    let diagnostics_enabled = RequestDiagnostic::new().is_some();
    loop {
        let commands = match receive.drain_limit(256) {
            Ok(commands) => commands,
            Err(_) => return,
        };
        let total_pending: usize = if diagnostics_enabled {
            peers
                .iter()
                .flatten()
                .map(|peer| peer.pending.len() + peer.send_queue.len())
                .sum()
        } else {
            0
        };
        dirty_peers.clear();
        for command in commands {
            let mut request = match command {
                Command::Request(request) => request,
                Command::ClearIdle => {
                    diagnostics.report();
                    cache_epoch = cache_epoch.wrapping_add(1);
                    for (id, slot) in peers.iter_mut().enumerate() {
                        if slot.as_ref().is_some_and(Peer::is_idle) {
                            if let Some(peer) = slot.take() {
                                endpoint_to_id.remove(&peer.endpoint);
                                free_slots.push(id);
                            }
                        }
                    }
                    continue;
                }
                #[cfg(test)]
                Command::DiagnosticCheckpoint(ready) => {
                    diagnostics.report();
                    diagnostics = RpcDiagnostics::default();
                    ready.resolve(());
                    continue;
                }
            };
            request.causal.mark("rpc_owner_dequeued");
            if request
                .deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
            {
                diagnostics.record(&mut request, false);
                request
                    .reply
                    .resolve(Err(Error::RpcTimeout("reply deadline exceeded before socket dispatch".into())));
                continue;
            }
            if let Some(diagnostic) = &mut request.diagnostic {
                diagnostic.queue_us = diagnostic.submitted.elapsed().as_secs_f64() * 1e6;
                diagnostic.pending_at_send = total_pending;
            }
            let peer_id = if let Some(&id) = endpoint_to_id.get(&request.endpoint) {
                if let Some(diagnostic) = &mut request.diagnostic {
                    diagnostic.reused = true;
                }
                id
            } else {
                if endpoint_to_id.len() >= MAX_IDLE_PEERS {
                    if let Some(evict_id) = peers
                        .iter()
                        .enumerate()
                        .find_map(|(id, slot)| slot.as_ref().filter(|p| p.is_idle()).map(|_| id))
                    {
                        if let Some(peer) = peers[evict_id].take() {
                            endpoint_to_id.remove(&peer.endpoint);
                            free_slots.push(evict_id);
                        }
                    }
                }
                let created = (|| -> Result<zmq::Socket> {
                    let started = request.diagnostic.as_ref().map(|_| Instant::now());
                    let socket = context.socket(zmq::DEALER).map_err(io_error)?;
                    socket.set_linger(0).map_err(io_error)?;
                    socket.set_rcvhwm(0).map_err(io_error)?;
                    socket.set_sndhwm(0).map_err(io_error)?;
                    if let (Some(diagnostic), Some(started)) = (&mut request.diagnostic, started) {
                        diagnostic.create_us = started.elapsed().as_secs_f64() * 1e6;
                    }
                    let started = request.diagnostic.as_ref().map(|_| Instant::now());
                    socket.connect(&request.endpoint).map_err(io_error)?;
                    if let (Some(diagnostic), Some(started)) = (&mut request.diagnostic, started) {
                        diagnostic.connect_api_us = started.elapsed().as_secs_f64() * 1e6;
                    }
                    Ok(socket)
                })();
                match created {
                    Ok(socket) => {
                        let endpoint = request.endpoint.clone();
                        let peer = Peer {
                            endpoint: endpoint.clone(),
                            socket,
                            cache_epoch,
                            pending: AHashMap::new(),
                            send_queue: VecDeque::new(),
                            earliest_deadline: None,
                        };
                        let id = if let Some(slot_id) = free_slots.pop() {
                            peers[slot_id] = Some(peer);
                            slot_id
                        } else {
                            let slot_id = peers.len();
                            peers.push(Some(peer));
                            slot_id
                        };
                        endpoint_to_id.insert(endpoint, id);
                        id
                    }
                    Err(error) => {
                        diagnostics.record(&mut request, false);
                        request.reply.resolve(Err(error));
                        continue;
                    }
                }
            };
            let req_id = next_req_id;
            next_req_id = next_req_id.wrapping_add(1);
            if next_req_id == 0 {
                next_req_id = 1;
            }
            let peer = peers[peer_id].as_mut().unwrap();
            request.causal.mark("rpc_dealer_ready");
            let req_deadline = request.deadline;
            let was_empty = peer.send_queue.is_empty();
            peer.send_queue.push_back((req_id, request));
            peer.note_deadline(req_deadline);
            if was_empty {
                dirty_peers.push(peer_id);
            }
        }
        for &peer_id in &dirty_peers {
            if let Some(peer) = peers[peer_id].as_mut() {
                flush_peer_send_queue(peer, &mut diagnostics);
            }
        }
        let mut earliest_deadline: Option<Instant> = None;
        poll_ids.clear();
        let mut polls = Vec::with_capacity(endpoint_to_id.len() + 1);
        for (id, slot) in peers.iter().enumerate() {
            let Some(peer) = slot.as_ref() else {
                continue;
            };
            if peer.is_idle() {
                continue;
            }
            if let Some(deadline) = peer.earliest_deadline {
                earliest_deadline = Some(match earliest_deadline {
                    Some(current) => current.min(deadline),
                    None => deadline,
                });
            }
            poll_ids.push(id);
            let mut events = zmq::POLLIN;
            if !peer.send_queue.is_empty() {
                events |= zmq::POLLOUT;
            }
            polls.push(peer.socket.as_poll_item(events));
        }
        let timeout = earliest_deadline.map_or(-1, |deadline| {
            deadline
                .saturating_duration_since(Instant::now())
                .as_millis()
                .min(i64::MAX as u128) as i64
        });
        polls.push(zmq::PollItem::from_fd(receive.as_raw_fd(), zmq::POLLIN));
        match zmq::poll(&mut polls, timeout) {
            Err(zmq::Error::EINTR) => continue,
            Err(error) => {
                drop(polls);
                let message = io_error(error);
                endpoint_to_id.clear();
                free_slots.clear();
                for mut peer in peers.drain(..).flatten() {
                    for (_, mut req) in peer.pending.drain() {
                        diagnostics.record(&mut req, false);
                        req.reply.resolve(Err(message.clone()));
                    }
                    for (_, mut req) in peer.send_queue.drain(..) {
                        diagnostics.record(&mut req, false);
                        req.reply.resolve(Err(message.clone()));
                    }
                }
                continue;
            }
            Ok(_) => {}
        }
        poll_events.clear();
        poll_events.extend(
            polls[..poll_ids.len()]
                .iter()
                .map(|item| (item.is_readable(), item.is_writable())),
        );
        drop(polls);
        let now = Instant::now();
        for (index, &peer_id) in poll_ids.iter().enumerate() {
            let (readable, writable) = poll_events[index];
            let Some(peer) = peers[peer_id].as_mut() else {
                continue;
            };
            if writable {
                flush_peer_send_queue(peer, &mut diagnostics);
            }
            if readable {
                for _ in 0..256 {
                    let mut frames = match peer.socket.recv_multipart(zmq::DONTWAIT) {
                        Ok(frames) => frames,
                        Err(zmq::Error::EAGAIN) => break,
                        Err(_) => break,
                    };
                    if frames.len() < 2 {
                        continue;
                    }
                    if frames.len() >= 3
                        && frames[0].as_slice() == super::BATCH_FRAME_MAGIC
                        && (frames.len() - 1) % 2 == 0
                    {
                        let mut iter = frames.into_iter().skip(1);
                        while let (Some(req_id_frame), Some(payload)) = (iter.next(), iter.next()) {
                            if req_id_frame.len() == 8 {
                                let req_id = u64::from_be_bytes(
                                    req_id_frame.as_slice().try_into().unwrap(),
                                );
                                handle_reply_frame(peer, req_id, &payload, &mut diagnostics);
                            }
                        }
                        continue;
                    }
                    let payload = frames.pop().unwrap();
                    let Some(req_id) = frames
                        .first()
                        .filter(|frame| frame.len() == 8)
                        .map(|frame| u64::from_be_bytes(frame.as_slice().try_into().unwrap()))
                    else {
                        continue;
                    };
                    handle_reply_frame(peer, req_id, &payload, &mut diagnostics);
                }
                if peer.is_idle() {
                    peer.earliest_deadline = None;
                }
            }
            if peer.earliest_deadline.is_some_and(|deadline| now >= deadline) {
                let expired_pending: Vec<u64> = peer
                    .pending
                    .iter()
                    .filter(|(_, req)| req.deadline.is_some_and(|deadline| now >= deadline))
                    .map(|(id, _)| *id)
                    .collect();
                for req_id in expired_pending {
                    if let Some(mut request) = peer.pending.remove(&req_id) {
                        diagnostics.record(&mut request, false);
                        request.reply.resolve(Err(Error::RpcTimeout(
                            "reply deadline exceeded while awaiting peer reply".into(),
                        )));
                    }
                }
                let mut keep_queue = VecDeque::with_capacity(peer.send_queue.len());
                while let Some((req_id, mut request)) = peer.send_queue.pop_front() {
                    if request.deadline.is_some_and(|deadline| now >= deadline) {
                        diagnostics.record(&mut request, false);
                        request.reply.resolve(Err(Error::RpcTimeout(
                            "reply deadline exceeded while queued for socket send".into(),
                        )));
                    } else {
                        keep_queue.push_back((req_id, request));
                    }
                }
                peer.send_queue = keep_queue;
                peer.recompute_deadline();
            }
            let remove_stale = peer.is_idle() && peer.cache_epoch != cache_epoch;
            if remove_stale {
                if let Some(evicted) = peers[peer_id].take() {
                    endpoint_to_id.remove(&evicted.endpoint);
                    free_slots.push(peer_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ReplyHandle, RpcServer};
    use super::*;
    use crate::support::task::{block_on, Task};
    use std::sync::{mpsc, Arc, Mutex};

    #[test]
    #[ignore = "exclusive-host real RPC socket/arrival diagnostic; not an acceptance gate"]
    fn rpc_socket_arrival_diagnostic() {
        for round in 0..3 {
            for (scheme, encoding) in [("tcp",Encoding::Json),("ipc",Encoding::MessagePack)] {
                for concurrency in [1,128] {
                    let address = if scheme == "tcp" { "tcp://127.0.0.1:*".into() }
                        else {format!("ipc:///tmp/omni-rpc-socket-diag-{}-{round}-{concurrency}.sock",std::process::id())};
                    let waiting = Arc::new(Mutex::new(Vec::<(Value,ReplyHandle)>::new()));
                    let queue = waiting.clone();
                    let mut server = RpcServer::start_deferred(&address,encoding,2,256,Arc::new(move |_,value,reply| {
                        let replies = {
                            let mut queue = queue.lock().unwrap();
                            queue.push((value,reply));
                            if queue.len() == concurrency {std::mem::take(&mut *queue)} else {vec![]}
                        };
                        for (value,reply) in replies.into_iter().rev() {reply.complete(value)?;}
                        Ok(())
                    })).unwrap();
                    let mut phases=vec![];
                    for (phase,requests) in [("warmup",128),("formal",512)] {
                        let start=Instant::now();
                        let mut latencies=vec![];
                        for burst in 0..requests/concurrency {
                            let (sent,received)=mpsc::channel();
                            for index in 0..concurrency {
                                let endpoint=server.endpoint().to_owned();
                                let sent=sent.clone();
                                Task::spawn_background(async move {
                                    let expected=json!({"burst":burst,"index":index,"payload":"x".repeat(512)});
                                    let start=Instant::now();
                                    let actual=request_async(&endpoint,"/echo",expected.clone(),Duration::from_secs(5),encoding).await.unwrap();
                                    assert_eq!(actual,expected);
                                    sent.send(start.elapsed().as_secs_f64()*1e6).unwrap();
                                });
                            }
                            for _ in 0..concurrency {latencies.push(received.recv_timeout(Duration::from_secs(6)).unwrap());}
                        }
                        latencies.sort_by(f64::total_cmp);
                        phases.push(json!({"phase":phase,"requests":requests,"wall_ms":start.elapsed().as_secs_f64()*1e3,
                            "avg_us":latencies.iter().sum::<f64>()/latencies.len() as f64,
                            "p95_us":latencies[(latencies.len()*95/100).min(latencies.len()-1)],"max_us":latencies.last()}));
                        // Emit outside the measured phase and join the report,
                        // so stdout cannot delay a following phase's dispatch.
                        let (ready, completed)=promise();
                        assert!(client().unwrap().send.send(Command::DiagnosticCheckpoint(ready)).is_ok());
                        block_on(completed).unwrap();
                    }
                    eprintln!("RPC_SOCKET_ARRIVAL {}",json!({"round":round,"scheme":scheme,"concurrency":concurrency,
                        "os_threads":std::fs::read_dir("/proc/self/task").unwrap().count(),"phases":phases}));
                    server.stop();
                    close_idle_clients();
                }
            }
        }
    }

    #[test]
    fn physical_progress_preserves_receipt_and_legacy_deadline() {
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*", Encoding::Json, 2, 8,
            Arc::new(|_, value, reply| {
                reply.complete_future(async move {
                    omni_native_runtime::io::sleep(Duration::from_millis(240)).await.unwrap();
                    Ok(value)
                });
                Ok(())
            }),
        ).unwrap();
        let start = Instant::now();
        assert_eq!(block_on(request_physical_async(server.endpoint(), "/capacity",
            json!({"done": true}), Duration::from_millis(80), Encoding::Json)).unwrap(),
            json!({"done": true}));
        assert!(start.elapsed() >= Duration::from_millis(240), "progress is not a physical ACK");
        assert!(matches!(block_on(request_async(server.endpoint(), "/legacy",
            json!({}), Duration::from_millis(80), Encoding::Json)), Err(Error::RpcTimeout(_))));
        server.stop();
    }

    #[test]
    fn physical_request_to_silent_peer_keeps_timeout() {
        let replies = Arc::new(Mutex::new(Vec::new()));
        let retained = replies.clone();
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*", Encoding::MessagePack, 1, 4,
            Arc::new(move |_, _, reply| { retained.lock().unwrap().push(reply); Ok(()) }),
        ).unwrap();
        assert!(matches!(block_on(request_physical_async(server.endpoint(), "/silent",
            json!({}), Duration::from_millis(80), Encoding::MessagePack)), Err(Error::RpcTimeout(_))));
        for reply in replies.lock().unwrap().drain(..) { reply.complete(json!({})).unwrap(); }
        server.stop();
    }

    #[test]
    fn huge_finite_timeouts_allow_confirmed_sync_and_async_replies() {
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*",
            Encoding::Json,
            2,
            8,
            Arc::new(|_, value, reply| reply.complete(value)),
        )
        .unwrap();
        for timeout in [Duration::MAX, Duration::from_secs(u64::MAX / 2 + 1)] {
            assert_eq!(
                block_on(request_async(
                    server.endpoint(),
                    "/far-future",
                    json!({"async":true}),
                    timeout,
                    Encoding::Json
                ))
                .unwrap(),
                json!({"async":true})
            );
            assert_eq!(
                super::super::request(
                    server.endpoint(),
                    "/far-future",
                    json!({"sync":true}),
                    timeout,
                    Encoding::Json
                )
                .unwrap(),
                json!({"sync":true})
            );
        }
        server.stop();
    }

    #[test]
    fn more_rpc_peers_than_workers_all_send_before_any_reply_and_keep_identity() {
        for encoding in [Encoding::Json, Encoding::MessagePack] {
            let waiting = Arc::new(Mutex::new(Vec::<(Value, ReplyHandle)>::new()));
            let queue = waiting.clone();
            let mut server = RpcServer::start_deferred(
                "tcp://127.0.0.1:*",
                encoding,
                2,
                32,
                Arc::new(move |path, value, reply| {
                    assert_eq!(path, "/fence");
                    let replies = {
                        let mut waiting = queue.lock().unwrap();
                        waiting.push((value, reply));
                        if waiting.len() == 16 {
                            std::mem::take(&mut *waiting)
                        } else {
                            vec![]
                        }
                    };
                    for (value, reply) in replies.into_iter().rev() {
                        reply.complete(value)?;
                    }
                    Ok(())
                }),
            )
            .unwrap();
            let (send, receive) = mpsc::channel();
            for index in 0..16 {
                let send = send.clone();
                let endpoint = server.endpoint().to_owned();
                Task::spawn_background(async move {
                    let result = request_async(
                        &endpoint,
                        "/fence",
                        json!({"id":index}),
                        Duration::from_secs(2),
                        encoding,
                    )
                    .await;
                    send.send((index, result)).unwrap();
                });
            }
            for _ in 0..16 {
                let (index, result) = receive.recv_timeout(Duration::from_secs(3)).unwrap();
                assert_eq!(result.unwrap(), json!({"id":index}));
            }
            assert!(waiting.lock().unwrap().is_empty());
            server.stop();
        }
    }

    #[test]
    fn timed_out_socket_late_reply_cannot_satisfy_a_subsequent_request() {
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*",
            Encoding::Json,
            2,
            8,
            Arc::new(|path, value, reply| {
                if path == "/late" {
                    std::thread::spawn(move || {
                        std::thread::sleep(Duration::from_millis(40));
                        reply.complete(value).unwrap();
                    });
                } else {
                    reply.complete(value)?;
                }
                Ok(())
            }),
        )
        .unwrap();
        let late = block_on(request_async(
            server.endpoint(),
            "/late",
            json!({"late":true}),
            Duration::from_millis(10),
            Encoding::Json,
        ));
        let Err(Error::RpcTimeout(message)) = late else { panic!("expected RPC timeout") };
        assert!(message.contains("mode=async"));
        assert!(message.contains(server.endpoint()));
        assert!(message.contains("path=/late"));
        assert!(message.contains("timeout_ms=10"));
        assert!(!message.contains("{\"late\":true}"));
        assert_eq!(
            block_on(request_async(
                server.endpoint(),
                "/next",
                json!({"next":true}),
                Duration::from_secs(1),
                Encoding::Json
            ))
            .unwrap(),
            json!({"next":true})
        );
        std::thread::sleep(Duration::from_millis(60));
        assert_eq!(
            block_on(request_async(
                server.endpoint(),
                "/next",
                json!({"last":true}),
                Duration::from_secs(1),
                Encoding::Json
            ))
            .unwrap(),
            json!({"last":true})
        );
        server.stop();
    }

    #[test]
    fn multiplexed_endpoint_correlates_out_of_order_replies() {
        let waiting = Arc::new(Mutex::new(Vec::<(i64, ReplyHandle)>::new()));
        let queue = waiting.clone();
        let mut server = RpcServer::start_deferred(
            "tcp://127.0.0.1:*",
            Encoding::MessagePack,
            2,
            32,
            Arc::new(move |_, value, reply| {
                let id = value["id"].as_i64().unwrap();
                let mut guard = queue.lock().unwrap();
                guard.push((id, reply));
                if guard.len() == 4 {
                    let pending = std::mem::take(&mut *guard);
                    drop(guard);
                    for (id, reply) in pending.into_iter().rev() {
                        reply.complete(json!({"id": id}))?;
                    }
                }
                Ok(())
            }),
        )
        .unwrap();
        let endpoint = server.endpoint().to_owned();
        let mut futures = Vec::new();
        for id in 0..4 {
            let (resolver, future) = promise();
            let endpoint = endpoint.clone();
            Task::spawn(async move {
                let outcome = request_async(
                    &endpoint,
                    "/echo",
                    json!({"id": id}),
                    Duration::from_secs(2),
                    Encoding::MessagePack,
                )
                .await;
                resolver.resolve(outcome);
            });
            futures.push(future);
        }
        for (expected, future) in futures.into_iter().enumerate() {
            assert_eq!(
                block_on(future).unwrap().unwrap(),
                json!({"id": expected as i64})
            );
        }
        server.stop();
    }
}
