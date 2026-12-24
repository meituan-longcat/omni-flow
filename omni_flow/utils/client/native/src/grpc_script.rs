//! Generic Triton bidirectional scripts: correlated packet ACKs, output-triggered
//! control RPCs and recovery rounds. No model identity selects runtime behavior.
use crate::{
    now, Connection, Decoder, Error, Event, Framing, Record, Report, Request, Sender,
    TIMING_IDENTITY,
};
use bytes::Bytes;
use http_body_util::{BodyExt, StreamBody};
use hyper::body::{Frame, Incoming};
use prost::Message;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, VecDeque},
    convert::Infallible,
    future::Future,
    path::Path,
    pin::Pin,
    sync::{atomic::Ordering, Arc},
    time::Duration,
};
use tokio::sync::{mpsc, watch};

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Packet {
    pub id: String,
    pub body_file: String,
    #[serde(default)]
    pub send_time_unix_ms_offsets: Vec<usize>,
    pub chunk: usize,
    pub tail: bool,
    #[serde(skip)]
    body: Bytes,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interrupt {
    pub stage: String,
    pub delay_ms: f64,
    pub after_tokens: usize,
    pub retry_deadline_s: f64,
    pub retry_ms: f64,
    pub stop: Packet,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Round {
    pub packets: Vec<Packet>,
    pub interrupt: Option<Interrupt>,
    pub recovery_target: Option<usize>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Script {
    pub id: String,
    pub rounds: Vec<Round>,
    pub end: Packet,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    pub version: u32,
    pub url: String,
    pub concurrency: usize,
    pub warmup_concurrency: usize,
    pub timeout_s: f64,
    pub ack_timeout_s: f64,
    pub decode_start_timeout_s: f64,
    pub output_tensor: String,
    pub terminal: Vec<String>,
    pub interrupt_ack_prefix: String,
    pub matched_ids_prefix: String,
    pub no_active_message: String,
    pub end_ack_prefix: String,
    pub warmup: Vec<Script>,
    pub requests: Vec<Script>,
}
impl Plan {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let mut p: Self = crate::plan_input::read(path)?;
        if p.version != 1
            || p.concurrency == 0
            || p.warmup_concurrency == 0
            || p.warmup_concurrency > p.concurrency
            || p.requests.is_empty()
            || !p.timeout_s.is_finite()
            || p.timeout_s <= 0.0
            || !p.ack_timeout_s.is_finite()
            || p.ack_timeout_s <= 0.0
            || !p.decode_start_timeout_s.is_finite()
            || p.decode_start_timeout_s <= 0.0
            || p.terminal.is_empty()
            || p.output_tensor.is_empty()
            || p.interrupt_ack_prefix.is_empty()
            || p.matched_ids_prefix.is_empty()
            || p.end_ack_prefix.is_empty()
        {
            return Err("invalid gRPC script plan".into());
        }
        let root = path.parent().unwrap_or(Path::new("."));
        let mut ids = std::collections::HashSet::new();
        for s in p.warmup.iter_mut().chain(&mut p.requests) {
            if !ids.insert(s.id.clone()) || s.rounds.is_empty() {
                return Err("duplicate/empty conversation script".into());
            }
            for r in &mut s.rounds {
                if r.packets.is_empty() {
                    return Err("empty round".into());
                }
                for pkt in &mut r.packets {
                    pkt.body = Bytes::from(std::fs::read(root.join(&pkt.body_file))?);
                    crate::send_time::validate(&pkt.body, &pkt.send_time_unix_ms_offsets)?;
                }
                if let Some(i) = &mut r.interrupt {
                    if !["prefill", "decode", "delay"].contains(&i.stage.as_str())
                        || [i.delay_ms, i.retry_deadline_s, i.retry_ms]
                            .iter()
                            .any(|n| !n.is_finite() || *n < 0.0)
                    {
                        return Err("invalid interrupt trigger".into());
                    }
                    i.stop.body = Bytes::from(std::fs::read(root.join(&i.stop.body_file))?);
                    crate::send_time::validate(&i.stop.body, &i.stop.send_time_unix_ms_offsets)?;
                }
            }
            s.end.body = Bytes::from(std::fs::read(root.join(&s.end.body_file))?);
            crate::send_time::validate(&s.end.body, &s.end.send_time_unix_ms_offsets)?;
        }
        Ok(p)
    }
    fn request(&self) -> Request {
        Request {
            id: String::new(),
            url: self.url.clone(),
            method: "POST".into(),
            headers: BTreeMap::from([
                ("content-type".into(), "application/grpc".into()),
                ("te".into(), "trailers".into()),
            ]),
            body_file: String::new(),
            send_time_unix_ms_offsets: vec![],
            send_time_unix_ns_json_pointers: vec![],
            framing: Framing::Grpc,
            terminal_json_pointer: None,
            terminal_json_equals: Default::default(),
            expected_frames: Default::default(),
            terminal: None,
            terminal_alternatives: vec![],
            output_json_pointers: vec![],
            empty_output_json_pointers: vec![],
            disconnect_after_output: false,
            output_contract: None,
            response_bindings: vec![],
            retry_body_files: vec![],
            empty_output_retry_body_files: vec![],
            repeat_suffix_json_pointers: vec![],
            body: Bytes::new(),
            retry_bodies: vec![],
            empty_output_retry_bodies: vec![],
        }
    }
}
#[derive(Clone, PartialEq, Message)]
struct StreamResponse {
    #[prost(string, tag = "1")]
    error_message: String,
    #[prost(message, optional, tag = "2")]
    infer_response: Option<InferResponse>,
}
#[derive(Clone, PartialEq, Message)]
struct InferResponse {
    #[prost(string, tag = "3")]
    id: String,
    #[prost(message, repeated, tag = "5")]
    outputs: Vec<Output>,
    #[prost(bytes = "vec", repeated, tag = "6")]
    raw_output_contents: Vec<Vec<u8>>,
}
#[derive(Clone, PartialEq, Message)]
struct Output {
    #[prost(string, tag = "1")]
    name: String,
    #[prost(string, tag = "2")]
    datatype: String,
    #[prost(int64, repeated, tag = "3")]
    shape: Vec<i64>,
}
fn inspect(event: &Event, id: &str, tensor: &str) -> Result<(String, usize), Error> {
    let v = StreamResponse::decode(event.data.as_slice())?;
    if let Some(r) = &v.infer_response {
        if !r.id.is_empty() && r.id != id {
            return Err(format!("gRPC response ID {:?}, expected {id}", r.id).into());
        }
    }
    if !v.error_message.is_empty() {
        return Ok((v.error_message, 0));
    }
    let r = v.infer_response.ok_or("empty gRPC response")?;
    if r.id != id {
        return Err("missing correlated gRPC response ID".into());
    }
    let mut count = 0;
    for (index, output) in r.outputs.iter().enumerate() {
        if output.name == tensor {
            let size = match output.datatype.as_str() {
                "UINT32" | "INT32" => 4,
                "UINT64" | "INT64" => 8,
                _ => return Err("output token tensor must use integer IDs".into()),
            };
            let raw = r
                .raw_output_contents
                .get(index)
                .ok_or("missing output tensor contents")?;
            let shape = output
                .shape
                .iter()
                .try_fold(1usize, |n, &d| {
                    usize::try_from(d).ok().and_then(|d| n.checked_mul(d))
                })
                .ok_or("invalid output tensor shape")?;
            if shape.checked_mul(size) != Some(raw.len()) {
                return Err("output tensor byte count/shape mismatch".into());
            }
            count += shape;
        }
    }
    Ok((String::new(), count))
}
struct Stream {
    opened_ns: u64,
    tx: Option<mpsc::Sender<Bytes>>,
    response: Option<
        Pin<Box<dyn Future<Output = Result<hyper::Response<Incoming>, hyper::Error>> + Send>>,
    >,
    incoming: Option<Incoming>,
    decoder: Decoder,
    queued: VecDeque<Event>,
    received: usize,
    status: Option<String>,
}
impl Stream {
    fn open(connection: &mut Connection, spec: &Request) -> Result<Self, Error> {
        let (tx, rx) = mpsc::channel::<Bytes>(2);
        let stream = futures_util::stream::unfold(rx, |mut rx| async {
            rx.recv()
                .await
                .map(|b| (Ok::<_, Infallible>(Frame::data(b)), rx))
        });
        let body = StreamBody::new(stream).boxed_unsync();
        let mut builder = hyper::Request::builder().method("POST").uri(&spec.url);
        for (k, v) in &spec.headers {
            builder = builder.header(k, v);
        }
        let request = builder.body(body)?;
        let Sender::Http2(sender) = connection.sender.as_mut().ok_or("connection closed")? else {
            return Err("gRPC script requires HTTP2".into());
        };
        let opened_ns = now();
        let response = sender.send_request(request);
        Ok(Self {
            opened_ns,
            tx: Some(tx),
            response: Some(Box::pin(response)),
            incoming: None,
            decoder: Decoder::new(Framing::Grpc, None, crate::frame_limit()),
            queued: VecDeque::new(),
            received: 0,
            status: None,
        })
    }
    async fn send(&mut self, p: &Packet, timeout: Duration) -> Result<Option<u64>, Error> {
        let (body, bound) = crate::send_time::bind(&p.body, &p.send_time_unix_ms_offsets)?;
        tokio::time::timeout(
            timeout,
            self.tx.as_ref().ok_or("RPC upload closed")?.send(body),
        )
        .await
        .map_err(|_| "RPC send deadline")?
        .map_err(|_| "RPC upload failed")?;
        Ok(bound)
    }
    async fn next(&mut self) -> Result<Event, Error> {
        loop {
            if let Some(e) = self.queued.pop_front() {
                return Ok(e);
            }
            if let Some(response) = self.response.as_mut() {
                let response = response.await?;
                self.response = None;
                if !response.status().is_success() {
                    return Err(format!("gRPC HTTP {}", response.status()).into());
                }
                self.incoming = Some(response.into_body());
            }
            let frame = self
                .incoming
                .as_mut()
                .ok_or("RPC not initialized")?
                .frame()
                .await;
            let Some(frame) = frame else {
                return Err(format!(
                    "RPC EOF before application completion; grpc-status={:?}",
                    self.status
                )
                .into());
            };
            let frame = frame?;
            let at = now();
            if let Some(trailers) = frame.trailers_ref() {
                self.status = trailers
                    .get("grpc-status")
                    .and_then(|s| s.to_str().ok())
                    .map(str::to_owned);
            }
            if let Ok(data) = frame.into_data() {
                self.received += data.len();
                if self.received > crate::response_limit() {
                    return Err("RPC response byte bound exceeded".into());
                }
                for data in self.decoder.feed(&data, false)? {
                    self.queued.push_back(Event {
                        observed_ns: at,
                        data,
                    });
                }
            }
        }
    }
}
#[derive(Serialize)]
pub struct SendStamp {
    pub chunk: usize,
    pub id: String,
    pub sent_ns: u64,
    pub ack_ns: Option<u64>,
    pub bound_send_time_unix_ms: Option<u64>,
}
#[derive(Serialize)]
pub struct InterruptTrace {
    pub stage: String,
    pub started_ns: u64,
    pub confirmed_ns: u64,
    pub attempts: usize,
    pub observed_tokens: usize,
    pub acknowledgement: String,
}
#[derive(Serialize)]
pub struct RoundTrace {
    pub interrupt_stage: Option<String>,
    pub control_attempts: usize,
    pub started_ns: u64,
    pub terminal_ns: u64,
    pub sends: Vec<SendStamp>,
    pub events: Vec<Event>,
    pub interrupt: Option<InterruptTrace>,
    pub recovery_target: Option<usize>,
    pub highest_acked_chunk: Option<usize>,
    pub output_tokens: usize,
    pub error: Option<String>,
}
#[derive(Serialize)]
pub struct Conversation {
    pub id: String,
    pub rounds: Vec<RoundTrace>,
    pub end_events: Vec<Event>,
    pub end_started_ns: u64,
    pub end_confirmed_ns: Option<u64>,
}
#[derive(Serialize)]
pub struct ScriptReport {
    #[serde(flatten)]
    pub batch: Report,
    pub protocol: &'static str,
    pub conversations: Vec<Conversation>,
}
fn matched(message: &str, prefix: &str) -> bool {
    message
        .split_once(prefix)
        .and_then(|(_, rest)| rest.split_once(']'))
        .is_some_and(|(ids, _)| !ids.trim().is_empty())
}
async fn control_inner(
    connection: &mut Connection,
    plan: &Plan,
    packet: &Packet,
    prefix: &str,
    trace: &mut Vec<Event>,
) -> Result<(u64, String), Error> {
    let mut stream = Stream::open(connection, &plan.request())?;
    stream
        .send(packet, Duration::from_secs_f64(plan.timeout_s))
        .await?;
    loop {
        let event = stream.next().await?;
        let at = event.observed_ns;
        let (message, _) = inspect(&event, &packet.id, &plan.output_tensor)?;
        trace.push(event);
        if message.starts_with(prefix) {
            return Ok((at, message));
        }
        if !message.is_empty() {
            return Err(format!("control RPC failed: {message}").into());
        }
    }
}
async fn control(
    connection: &mut Connection,
    plan: &Plan,
    packet: &Packet,
    prefix: &str,
    trace: &mut Vec<Event>,
) -> Result<(u64, String), Error> {
    tokio::time::timeout(
        Duration::from_secs_f64(plan.ack_timeout_s),
        control_inner(connection, plan, packet, prefix, trace),
    )
    .await
    .map_err(|_| "control ACK deadline")?
}

async fn round(
    connection: &mut Connection,
    plan: &Plan,
    spec: &Round,
    trace: &mut RoundTrace,
    control_events: &mut Vec<Event>,
) -> Result<(), Error> {
    let timeout = Duration::from_secs_f64(plan.ack_timeout_s);
    let mut stream = Stream::open(connection, &plan.request())?;
    trace.started_ns = stream.opened_ns;
    for packet in &spec.packets {
        let sent = now();
        trace.sends.push(SendStamp {
            chunk: packet.chunk,
            id: packet.id.clone(),
            sent_ns: sent,
            ack_ns: None,
            bound_send_time_unix_ms: None,
        });
        let bound = stream.send(packet, timeout).await?;
        trace.sends.last_mut().unwrap().bound_send_time_unix_ms = bound;
        if spec
            .interrupt
            .as_ref()
            .is_some_and(|i| i.stage == "prefill")
            && packet.id == spec.packets.last().unwrap().id
        {
            break;
        }
        if packet.tail {
            break;
        }
        loop {
            let event = tokio::time::timeout(timeout, stream.next())
                .await
                .map_err(|_| "prefill ACK deadline")??;
            let at = event.observed_ns;
            let (message, tokens) = inspect(&event, &packet.id, &plan.output_tensor)?;
            trace.events.push(event);
            // Non-tail packets declare ACK semantics. Their response tensors
            // may contain placeholders/history IDs; only tail responses carry
            // generated output. Preserve the wire data without counting ACKs.
            let _ = tokens;
            if !message.is_empty() {
                return Err(format!("prefill failed: {message}").into());
            }
            trace.sends.last_mut().unwrap().ack_ns = Some(at);
            trace.highest_acked_chunk = Some(packet.chunk);
            break;
        }
    }
    let tail = spec.packets.last().ok_or("no final packet")?;
    if let Some(interrupt) = &spec.interrupt {
        if interrupt.stage == "prefill" {
            tokio::time::sleep(Duration::from_secs_f64(interrupt.delay_ms / 1000.)).await;
        } else {
            let due = trace.sends.last().unwrap().sent_ns + (interrupt.delay_ms * 1e6) as u64;
            loop {
                if interrupt.stage == "decode" && trace.output_tokens >= interrupt.after_tokens {
                    break;
                }
                if interrupt.stage == "delay" && now() >= due {
                    break;
                }
                let next = tokio::time::timeout(
                    Duration::from_secs_f64(plan.decode_start_timeout_s),
                    stream.next(),
                );
                let event = if interrupt.stage == "delay" {
                    tokio::select! {e=next=>e.map_err(|_|"decode output deadline")??,_=tokio::time::sleep(Duration::from_nanos(due.saturating_sub(now())))=>break}
                } else {
                    next.await.map_err(|_| "decode output deadline")??
                };
                let (message, tokens) = inspect(&event, &tail.id, &plan.output_tensor)?;
                trace.events.push(event);
                trace.output_tokens += tokens;
                if !message.is_empty() {
                    return Err(format!("decode completed before interrupt: {message}").into());
                }
            }
        }
        let start = now();
        trace.interrupt_stage = Some(interrupt.stage.clone());
        let mut attempts = 0;
        let (confirmed_ns, message) = loop {
            trace.control_attempts += 1;
            let (at, message) = control(
                connection,
                plan,
                &interrupt.stop,
                &plan.interrupt_ack_prefix,
                control_events,
            )
            .await?;
            attempts += 1;
            if matched(&message, &plan.matched_ids_prefix) {
                break (at, message);
            }
            if interrupt.stage != "prefill"
                || !message.contains(&plan.no_active_message)
                || now().saturating_sub(start) >= (interrupt.retry_deadline_s * 1e9) as u64
            {
                return Err(format!("interrupt did not match active work: {message}").into());
            }
            tokio::time::sleep(Duration::from_secs_f64(interrupt.retry_ms / 1000.)).await;
        };
        trace.terminal_ns = confirmed_ns;
        trace.interrupt = Some(InterruptTrace {
            stage: interrupt.stage.clone(),
            started_ns: start,
            confirmed_ns,
            attempts,
            observed_tokens: trace.output_tokens,
            acknowledgement: message,
        });
    } else {
        loop {
            let event = stream.next().await?;
            let at = event.observed_ns;
            let (message, tokens) = inspect(&event, &tail.id, &plan.output_tensor)?;
            trace.events.push(event);
            trace.output_tokens += tokens;
            if plan.terminal.contains(&message) {
                trace.terminal_ns = at;
                break;
            }
            if !message.is_empty() {
                return Err(format!("generation failed: {message}").into());
            }
        }
        if trace.output_tokens < 2 {
            return Err("final recovery produced fewer than two tokens".into());
        }
    }
    if let Some(target) = spec.recovery_target {
        if trace.output_tokens == 0 && !trace.highest_acked_chunk.is_some_and(|n| n >= target) {
            return Err("recovery did not cross the rollback target".into());
        }
    }
    // Drop this RPC only after its application terminal or explicit control ACK.
    // The session's shared HTTP2 driver remains owned until END and final join.
    Ok(())
}
async fn execute(
    plan: Arc<Plan>,
    script: Script,
    lane: usize,
    mut connection: Connection,
    mut stop: watch::Receiver<bool>,
) -> (Record, Conversation) {
    let mut record = Record {
        id: script.id.clone(),
        template_id: None,
        pass_index: None,
        sequence_index: None,
        lane,
        start_ns: 0,
        headers_ns: None,
        terminal_ns: None,
        drained_ns: 0,
        status: 200,
        response_headers: BTreeMap::new(),
        protocol_metadata: BTreeMap::new(),
        events: Vec::new(),
        error: None,
        attempts: Vec::new(),
    };
    let mut conversation = Conversation {
        id: script.id,
        rounds: Vec::new(),
        end_events: Vec::new(),
        end_started_ns: 0,
        end_confirmed_ns: None,
    };
    let timeout = Duration::from_secs_f64(plan.timeout_s);
    for spec in script.rounds {
        if *stop.borrow() {
            record.error = Some("client interrupted before next round".into());
            break;
        }
        let mut trace = RoundTrace {
            interrupt_stage: None,
            control_attempts: 0,
            started_ns: now(),
            terminal_ns: 0,
            sends: Vec::new(),
            events: Vec::new(),
            interrupt: None,
            recovery_target: spec.recovery_target,
            highest_acked_chunk: None,
            output_tokens: 0,
            error: None,
        };
        let mut control_events = Vec::new();
        let work = tokio::time::timeout(
            timeout,
            round(
                &mut connection,
                &plan,
                &spec,
                &mut trace,
                &mut control_events,
            ),
        );
        let result = tokio::select! {r=work=>r.map_err(|_|"conversation round deadline".into()).and_then(|v|v),_=async{let _=stop.wait_for(|v|*v).await;}=>Err::<(),Error>("client interrupted".into())};
        if record.start_ns == 0 {
            record.start_ns = trace.started_ns;
        }
        record.events.extend(control_events);
        if let Err(e) = result {
            trace.error = Some(e.to_string());
            record.error = trace.error.clone();
        }
        conversation.rounds.push(trace);
        if record.error.is_some() {
            break;
        }
    }
    conversation.end_started_ns = now();
    // END is an independent physical-completion fence, including cancellation
    // paths. A failed END cannot be hidden by a successful generation result.
    let end = tokio::time::timeout(
        timeout,
        control(
            &mut connection,
            &plan,
            &script.end,
            &plan.end_ack_prefix,
            &mut conversation.end_events,
        ),
    )
    .await;
    match end {
        Ok(Ok((at, _))) => {
            conversation.end_confirmed_ns = Some(at);
            record.terminal_ns = Some(at);
        }
        Ok(Err(e)) => record.error = Some(format!("session finalization: {e}")),
        Err(_) => record.error = Some("session finalization deadline".into()),
    }
    connection.drain().await;
    record.drained_ns = now();
    if record.start_ns == 0 {
        record.start_ns = conversation.end_started_ns;
    }
    (record, conversation)
}
async fn phase(
    plan: Arc<Plan>,
    scripts: Vec<Script>,
    connections: Vec<Connection>,
    limit: usize,
    stop: watch::Receiver<bool>,
) -> (Vec<Record>, Vec<Conversation>) {
    let semaphore = Arc::new(tokio::sync::Semaphore::new(limit));
    let mut tasks = Vec::new();
    for (lane, (script, connection)) in scripts.into_iter().zip(connections).enumerate() {
        let (plan, stop, semaphore) = (plan.clone(), stop.clone(), semaphore.clone());
        tasks.push(tokio::spawn(async move {
            let _permit = semaphore.acquire().await.unwrap();
            if *stop.borrow() {
                let mut connection = connection;
                connection.drain().await;
                None
            } else {
                Some(execute(plan, script, lane, connection, stop).await)
            }
        }));
    }
    let mut rows = Vec::new();
    let mut traces = Vec::new();
    for t in tasks {
        if let Some((r, c)) = t.await.expect("gRPC script owner panicked") {
            rows.push(r);
            traces.push(c);
        }
    }
    (rows, traces)
}
pub async fn run(plan: Plan) -> Result<ScriptReport, Error> {
    let start = now();
    let plan = Arc::new(plan);
    let (stop, interrupted, signal) = crate::signal_owner();
    let mut errors = Vec::new();
    let mut connections = Vec::new();
    for _ in 0..plan.warmup.len() + plan.requests.len() {
        let mut cancel = stop.clone();
        let connection_spec = plan.request();
        let result = tokio::select! {r=Connection::open(&connection_spec,Duration::from_secs_f64(plan.timeout_s))=>r,_=async{let _=cancel.wait_for(|v|*v).await;}=>Err::<Connection,Error>("initialization interrupted".into())};
        match result {
            Ok(c) => connections.push(c),
            Err(e) => {
                errors.push(e.to_string());
                break;
            }
        }
    }
    let initialization_ns = now() - start;
    let warmup_started_ns = now();
    let mut conversations = Vec::new();
    let mut warmup = Vec::new();
    let mut requests = Vec::new();
    if errors.is_empty() {
        let measured_connections = connections.split_off(plan.warmup.len());
        let (r, mut c) = phase(
            plan.clone(),
            plan.warmup.clone(),
            connections,
            plan.warmup_concurrency,
            stop.clone(),
        )
        .await;
        warmup = r;
        conversations.append(&mut c);
        connections = measured_connections;
        if warmup.iter().any(|r| r.error.is_some()) {
            errors.push("script warmup failed".into());
        }
    }
    let warmup_drained_ns = now();
    let measured_started_ns = now();
    if errors.is_empty() && !*stop.borrow() {
        let (r, mut c) = phase(
            plan.clone(),
            plan.requests.clone(),
            connections,
            plan.concurrency,
            stop.clone(),
        )
        .await;
        requests = r;
        conversations.append(&mut c);
        connections = Vec::new();
    }
    let measured_drained_ns = now();
    let cleanup = now();
    for c in &mut connections {
        c.drain().await;
    }
    signal.abort();
    let _ = signal.await;
    let interrupted = interrupted.load(Ordering::Acquire);
    let passed = !interrupted
        && errors.is_empty()
        && requests.len() == plan.requests.len()
        && requests.iter().all(|r| r.error.is_none());
    Ok(ScriptReport {
        protocol: "triton-bidirectional-script-v1",
        conversations,
        batch: Report {
            timing_identity: TIMING_IDENTITY,
            clock: "CLOCK_MONOTONIC/client-host/ns",
            arrival_schedule: "bounded-conversation-scripts-v1",
            warmup_schedule: "bounded-conversation-scripts-v1",
            initialization_ns,
            warmup_started_ns,
            warmup_drained_ns,
            measured_started_ns,
            measured_drained_ns,
            cleanup_ns: now() - cleanup,
            warmup,
            requests,
            passed,
            interrupted,
            errors,
        },
    })
}
