//! Protocol-neutral native benchmark owner. Python prepares immutable bodies and
//! evaluates timestamped frames after IO has drained. Runtime, admission,
//! connections, warmup, deadlines, signals and event clocks all live here.
use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

pub(crate) type RequestBody =
    http_body_util::combinators::UnsyncBoxBody<Bytes, std::convert::Infallible>;

pub type Error = Box<dyn std::error::Error + Send + Sync>;
pub const TIMING_IDENTITY: &str = "rust-client-send-to-drain-v1";
mod response_wav;
pub mod openai;

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Framing {
    Sse,
    Ndjson,
    Json,
    Binary,
    Chunks,
    Grpc,
    /// Exactly one protobuf message followed by EOF and grpc-status=0.
    GrpcUnary,
}

/// Immutable application-frame contract. This is protocol validation, not a
/// callback: all callers declaring the same JSON shape/value rules share it.
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameConstraint {
    #[serde(default)]
    pub equals: BTreeMap<String, serde_json::Value>,
    #[serde(default)]
    pub present: Vec<String>,
    #[serde(default)]
    pub nonempty_strings: Vec<String>,
    /// Require complete, nonempty RIFF/WAVE PCM in these base64 JSON fields.
    #[serde(default)]
    pub nonempty_wav_base64: Vec<String>,
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub id: String,
    pub url: String,
    #[serde(default = "post")]
    pub method: String,
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    pub body_file: String,
    #[serde(default)]
    pub send_time_unix_ms_offsets: Vec<usize>,
    #[serde(default)]
    pub send_time_unix_ns_json_pointers: Vec<String>,
    pub framing: Framing,
    /// Required final SSE data, NDJSON line, or gRPC error_message. None means
    /// HTTP EOF is the protocol's terminal boundary (JSON/binary only).
    pub terminal: Option<String>,
    /// Match a string terminal value at this JSON pointer instead of the whole frame.
    #[serde(default)]
    pub terminal_json_pointer: Option<String>,
    /// Additional exact JSON-value conditions on a candidate JSON terminal.
    /// Absent fields do not match, including when the expected value is null.
    /// Empty preserves the existing string-pointer terminal contract.
    #[serde(default)]
    pub terminal_json_equals: BTreeMap<String, serde_json::Value>,
    #[serde(default, deserialize_with = "deserialize_frame_contract")]
    pub expected_frames: Arc<Vec<FrameConstraint>>,
    #[serde(default)]
    pub terminal_alternatives: Vec<String>,
    /// Protocol capability, never a model identity: at least one of these JSON
    /// pointers must contain nonempty effective output during the response.
    #[serde(default)]
    pub output_json_pointers: Vec<String>,
    /// Optional narrower JSON pointers that must be nonempty to avoid triggering
    /// `empty_output_retry_bodies` when retries remain (e.g., final answer
    /// content when reasoning-only output still counts for TTFT and final ok).
    #[serde(default)]
    pub empty_output_json_pointers: Vec<String>,
    /// Deliberate disconnect after first effective output; the driver is joined.
    #[serde(default)]
    pub disconnect_after_output: bool,
    /// Optional offline-declared content contract over concatenated string deltas.
    #[serde(default)]
    pub output_contract: Option<OutputContract>,
    #[serde(default)]
    pub response_bindings: Vec<ResponseBinding>,
    #[serde(default)]
    pub retry_body_files: Vec<String>,
    #[serde(default)]
    pub empty_output_retry_body_files: Vec<String>,
    /// Optional absolute JSON pointers whose string values receive a `-p{pass}`
    /// suffix on repeated passes (pass >= 1) during sustained `min_duration_s`
    /// execution so concurrent passes never collide on session/request IDs.
    #[serde(default)]
    pub repeat_suffix_json_pointers: Vec<String>,
    #[serde(skip)]
    body: Bytes,
    #[serde(skip)]
    retry_bodies: Vec<Bytes>,
    #[serde(skip)]
    empty_output_retry_bodies: Vec<Bytes>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ResponseBinding {
    pub source_request: usize,
    pub source_json_pointer: String,
    pub destination_json_pointer: String,
}
fn bind_response(
    spec: &Request,
    rows: &[Record],
    previous: &std::collections::HashMap<usize, usize>,
) -> Result<Request, Error> {
    let mut bound = spec.clone();
    if spec.response_bindings.is_empty() {
        return Ok(bound);
    }
    let mut body: serde_json::Value = serde_json::from_slice(&spec.body)?;
    for binding in &spec.response_bindings {
        let row = &rows[*previous
            .get(&binding.source_request)
            .ok_or("response binding source has not drained")?];
        if row.events.len() != 1 || row.error.is_some() {
            return Err("response binding source is not a successful single JSON response".into());
        }
        let source: serde_json::Value = serde_json::from_slice(&row.events[0].data)?;
        let value = source
            .pointer(&binding.source_json_pointer)
            .ok_or("response binding source pointer missing")?;
        *body
            .pointer_mut(&binding.destination_json_pointer)
            .ok_or("response binding destination pointer missing")? = value.clone();
    }
    bound.body = Bytes::from(serde_json::to_vec(&body)?);
    Ok(bound)
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutputContract {
    pub json_pointer: String,
    #[serde(default)]
    pub remove_whitespace: bool,
    #[serde(default)]
    pub contains: Option<String>,
    #[serde(default)]
    pub equals: Option<String>,
    /// First embedded JSON object containing all declared keys must match their values.
    #[serde(default)]
    pub embedded_object: BTreeMap<String, serde_json::Value>,
}
impl OutputContract {
    fn check(&self, events: &[Event]) -> Result<(), Error> {
        let mut text = String::new();
        for event in events {
            if let Ok(value) = serde_json::from_slice::<serde_json::Value>(&event.data) {
                if let Some(value) = value.pointer(&self.json_pointer).and_then(|v| v.as_str()) {
                    text.push_str(value);
                }
            }
        }
        if self.remove_whitespace {
            text.retain(|c| !c.is_whitespace());
        }
        if self
            .equals
            .as_ref()
            .is_some_and(|expected| &text != expected)
        {
            return Err("output content contract differs from required string".into());
        }
        if self
            .contains
            .as_ref()
            .is_some_and(|needle| !text.contains(needle))
        {
            return Err("output content contract missing required string".into());
        }
        if !self.embedded_object.is_empty() {
            for (index, _) in text.match_indices('{') {
                let mut values = serde_json::Deserializer::from_str(&text[index..])
                    .into_iter::<serde_json::Value>();
                if let Some(Ok(value)) = values.next() {
                    if self.embedded_object.iter().all(|(key, expected)| {
                        value.get(key).is_some_and(|v| match expected {
                            serde_json::Value::Number(n) if n.is_i64() || n.is_u64() => {
                                v.is_i64() || v.is_u64()
                            }
                            serde_json::Value::Number(_) => v.is_number(),
                            serde_json::Value::String(_) => v.is_string(),
                            serde_json::Value::Bool(_) => v.is_boolean(),
                            serde_json::Value::Null => v.is_null(),
                            serde_json::Value::Array(_) => v.is_array(),
                            serde_json::Value::Object(_) => v.is_object(),
                        })
                    }) {
                        if self
                            .embedded_object
                            .iter()
                            .all(|(key, expected)| value.get(key) == Some(expected))
                        {
                            return Ok(());
                        }
                        return Err("output embedded object contract differs".into());
                    }
                }
            }
            return Err("output content contract missing embedded object".into());
        }
        Ok(())
    }
}

fn deserialize_frame_contract<'de, D: serde::Deserializer<'de>>(
    decoder: D,
) -> Result<Arc<Vec<FrameConstraint>>, D::Error> {
    Vec::<FrameConstraint>::deserialize(decoder).map(Arc::new)
}

fn post() -> String {
    "POST".into()
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plan {
    #[serde(skip)]
    pub(crate) event_output: Option<crate::event_output::Observer>,
    pub version: u32,
    pub concurrency: usize,
    pub warmup_concurrency: usize,
    pub timeout_s: f64,
    /// Optional total admitted-chain deadline, including all turns and retries.
    /// None preserves independent per-request deadlines for existing callers.
    #[serde(default)]
    pub sequence_timeout_s: Option<f64>,
    #[serde(default = "frame_limit")]
    pub max_frame_bytes: usize,
    #[serde(default = "response_limit")]
    pub max_response_bytes: usize,
    #[serde(default)]
    pub warmup: Vec<Request>,
    #[serde(default)]
    pub start_barrier: Option<start_barrier::Barrier>,
    pub requests: Vec<Request>,
    /// Complete ordered partition of request indices; each chain is causal.
    #[serde(default)]
    pub sequences: Option<Vec<Vec<usize>>>,
    #[serde(default)]
    pub fail_fast: bool,
    #[serde(default)]
    pub failure_log: Option<failure_gate::FailureLog>,
    #[serde(default = "failure_grace")]
    pub failure_drain_grace_s: f64,
    #[serde(default)]
    pub warmup_sequences: Option<Vec<Vec<usize>>>,
    /// Explicit stage partition of sequence indices; drain every stage before admission of the next.
    #[serde(default)]
    pub sequence_stages: Option<Vec<Vec<usize>>>,
    /// Optional minimum sustained measured duration in seconds. When set, Rust
    /// executes at least one complete pass over all declared requests/sequences
    /// and then continues cycling in closed loop until elapsed time >= min_duration_s.
    #[serde(default)]
    pub min_duration_s: Option<f64>,
}
fn failure_grace() -> f64 {
    10.0
}
fn frame_limit() -> usize {
    32 * 1024 * 1024
}
fn response_limit() -> usize {
    256 * 1024 * 1024
}

impl Plan {
    pub fn read(path: &Path) -> Result<Self, Error> {
        let mut plan: Self = crate::plan_input::read(path)?;
        if plan.version != 1
            || plan.concurrency == 0
            || plan.warmup_concurrency == 0
            || plan.warmup_concurrency > plan.concurrency
            || plan.requests.is_empty()
            || !plan.timeout_s.is_finite()
            || plan.timeout_s <= 0.0
            || plan.max_frame_bytes == 0
            || plan.max_response_bytes < plan.max_frame_bytes
        {
            return Err("invalid native client plan".into());
        }
        if !plan.failure_drain_grace_s.is_finite() || plan.failure_drain_grace_s < 0.0 {
            return Err("invalid failure drain grace".into());
        }
        Duration::try_from_secs_f64(plan.failure_drain_grace_s)?;
        if let Some(log) = &plan.failure_log {
            log.validate()?;
        }
        validate_sequences(plan.sequences.as_deref(), plan.requests.len())?;
        validate_sequences(plan.warmup_sequences.as_deref(), plan.warmup.len())?;
        validate_sequences(
            plan.sequence_stages.as_deref(),
            plan.sequences
                .as_ref()
                .map_or(plan.requests.len(), Vec::len),
        )?;
        let groups = plan
            .sequences
            .clone()
            .unwrap_or_else(|| (0..plan.requests.len()).map(|i| vec![i]).collect());
        for group in groups {
            let mut previous = std::collections::HashSet::new();
            for &index in &group {
                for binding in &plan.requests[index].response_bindings {
                    if !previous.contains(&binding.source_request)
                        || !matches!(plan.requests[binding.source_request].framing, Framing::Json)
                        || !binding.source_json_pointer.starts_with('/')
                        || !binding.destination_json_pointer.starts_with('/')
                    {
                        return Err("response bindings require earlier JSON requests in the same explicit sequence".into());
                    }
                }
                previous.insert(index);
            }
        }
        if plan.warmup.iter().any(|r| !r.response_bindings.is_empty()) {
            return Err("warmup response bindings are not supported".into());
        }
        Duration::try_from_secs_f64(plan.timeout_s)?;
        if let Some(seconds) = plan.sequence_timeout_s {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("invalid native sequence deadline".into());
            }
            let duration = Duration::try_from_secs_f64(seconds)?;
            std::time::Instant::now().checked_add(duration)
                .ok_or("native sequence deadline is out of range")?;
        }
        if let Some(seconds) = plan.min_duration_s {
            if !seconds.is_finite() || seconds <= 0.0 {
                return Err("invalid native min_duration_s".into());
            }
            Duration::try_from_secs_f64(seconds)?;
            if plan.sequence_stages.is_some() {
                return Err("min_duration_s is incompatible with explicit sequence_stages".into());
            }
        }
        if let Some(barrier) = &plan.start_barrier {
            barrier.validate()?;
        }
        let mut ids = std::collections::HashSet::new();
        for request in plan.warmup.iter_mut().chain(&mut plan.requests) {
            if !ids.insert(&request.id) {
                return Err("duplicate request id".into());
            }
            let uri: hyper::Uri = request.url.parse()?;
            if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.authority().is_none() {
                return Err("native client requires an explicit HTTP(S) URL".into());
            }
            if matches!(
                request.framing,
                Framing::Sse | Framing::Ndjson | Framing::Grpc
            ) && request.terminal.is_none()
            {
                return Err("streaming request must declare its terminal frame".into());
            }
            if let Some(pointer) = &request.terminal_json_pointer {
                if !pointer.starts_with('/')
                    || request.terminal.is_none()
                    || !matches!(request.framing, Framing::Sse | Framing::Ndjson)
                {
                    return Err(
                        "JSON terminal pointer requires framed JSON and a terminal string".into(),
                    );
                }
            }
            if !request.terminal_json_equals.is_empty()
                && (request.terminal_json_pointer.is_none()
                    || request
                        .terminal_json_equals
                        .keys()
                        .any(|p| !p.starts_with('/')))
            {
                return Err(
                    "JSON terminal value constraints require an absolute JSON terminal pointer"
                        .into(),
                );
            }
            if !request.expected_frames.is_empty() {
                if !matches!(
                    request.framing,
                    Framing::Ndjson | Framing::Sse | Framing::Json
                ) {
                    return Err("JSON frame contracts require framed JSON".into());
                }
                for frame in request.expected_frames.iter() {
                    if frame
                        .equals
                        .keys()
                        .chain(&frame.present)
                        .chain(&frame.nonempty_strings)
                        .chain(&frame.nonempty_wav_base64)
                        .any(|p| !p.starts_with('/'))
                    {
                        return Err("frame contract requires absolute JSON pointers".into());
                    }
                }
            }
            if let Some(contract) = &request.output_contract {
                if !contract.json_pointer.starts_with('/')
                    || (contract.contains.is_none()
                        && contract.equals.is_none()
                        && contract.embedded_object.is_empty())
                {
                    return Err("invalid output content contract".into());
                }
            }
            if request.disconnect_after_output && request.output_json_pointers.is_empty() {
                return Err("output disconnect requires explicit output JSON pointers".into());
            }
            if request
                .empty_output_json_pointers
                .iter()
                .any(|p| !p.starts_with('/'))
            {
                return Err("empty-output check requires absolute JSON pointers".into());
            }
            if !request.send_time_unix_ms_offsets.is_empty()
                && (!request.retry_body_files.is_empty()
                    || !request.empty_output_retry_body_files.is_empty())
            {
                return Err("send-time bindings with per-attempt body layouts require explicit per-attempt bindings".into());
            }
            let body_path = path
                .parent()
                .unwrap_or(Path::new("."))
                .join(&request.body_file);
            request.body = Bytes::from(std::fs::read(body_path)?);
            send_time::validate(&request.body, &request.send_time_unix_ms_offsets)?;
            send_time::validate_json_ns(&request.body, &request.send_time_unix_ns_json_pointers)?;
            validate_repeat_suffix_pointers(&request.body, &request.repeat_suffix_json_pointers)?;
            for (files, bodies) in [
                (&request.retry_body_files, &mut request.retry_bodies),
                (
                    &request.empty_output_retry_body_files,
                    &mut request.empty_output_retry_bodies,
                ),
            ] {
                if files.len() > 16 {
                    return Err("at most 16 explicit retry bodies are allowed".into());
                }
                for file in files {
                    bodies.push(Bytes::from(std::fs::read(
                        path.parent().unwrap_or(Path::new(".")).join(file),
                    )?));
                }
                for retry_body in bodies.iter() {
                    validate_repeat_suffix_pointers(
                        retry_body,
                        &request.repeat_suffix_json_pointers,
                    )?;
                }
            }
            if !request.empty_output_retry_bodies.is_empty()
                && request.empty_output_retry_bodies.len() != request.retry_bodies.len()
            {
                return Err("empty-output retry bodies must match the explicit retry count".into());
            }
        }
        Ok(plan)
    }
}

fn validate_repeat_suffix_pointers(body: &[u8], pointers: &[String]) -> Result<(), Error> {
    if pointers.is_empty() {
        return Ok(());
    }
    if pointers.iter().any(|pointer| !pointer.starts_with('/')) {
        return Err("repeat suffix pointers must be absolute JSON pointers".into());
    }
    let parsed: serde_json::Value = serde_json::from_slice(body)?;
    for pointer in pointers {
        if !parsed.pointer(pointer).is_some_and(|v| v.is_string()) {
            return Err(format!("repeat suffix pointer {pointer} must reference a JSON string").into());
        }
    }
    Ok(())
}

fn suffix_json_body(body: &Bytes, pointers: &[String], pass: usize) -> Result<Bytes, Error> {
    if pass == 0 || pointers.is_empty() {
        return Ok(body.clone());
    }
    let mut parsed: serde_json::Value = serde_json::from_slice(body)?;
    let suffix = format!("-p{pass}");
    for pointer in pointers {
        let target = parsed
            .pointer_mut(pointer)
            .ok_or("repeat suffix pointer missing")?;
        let current = target
            .as_str()
            .ok_or("repeat suffix target must be a JSON string")?;
        *target = serde_json::Value::String(format!("{current}{suffix}"));
    }
    Ok(Bytes::from(serde_json::to_vec(&parsed)?))
}

fn instantiate_pass_spec(spec: &Request, pass: usize, logical_id: String) -> Result<Request, Error> {
    let mut out = spec.clone();
    out.id = logical_id;
    if pass > 0 && !spec.repeat_suffix_json_pointers.is_empty() {
        out.body = suffix_json_body(&spec.body, &spec.repeat_suffix_json_pointers, pass)?;
        out.retry_bodies = spec
            .retry_bodies
            .iter()
            .map(|body| suffix_json_body(body, &spec.repeat_suffix_json_pointers, pass))
            .collect::<Result<Vec<_>, _>>()?;
        out.empty_output_retry_bodies = spec
            .empty_output_retry_bodies
            .iter()
            .map(|body| suffix_json_body(body, &spec.repeat_suffix_json_pointers, pass))
            .collect::<Result<Vec<_>, _>>()?;
    }
    Ok(out)
}

pub fn now() -> u64 {
    let mut t = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    assert_eq!(
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t) },
        0
    );
    t.tv_sec as u64 * 1_000_000_000 + t.tv_nsec as u64
}

#[derive(Serialize)]
pub struct Event {
    /// Complete application-frame arrival on the client host. Parsing, quality
    /// evaluation and artifact serialization are excluded from this timestamp.
    pub observed_ns: u64,
    #[serde(rename = "data_base64", serialize_with = "serialize_bytes")]
    pub data: Vec<u8>,
}
fn serialize_bytes<S: serde::Serializer>(value: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&base64::encode(value))
}
#[derive(Serialize)]
pub struct Record {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub template_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pass_index: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sequence_index: Option<usize>,
    pub lane: usize,
    pub start_ns: u64,
    pub headers_ns: Option<u64>,
    pub terminal_ns: Option<u64>,
    pub drained_ns: u64,
    pub status: u16,
    pub response_headers: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub protocol_metadata: BTreeMap<String, String>,
    pub events: Vec<Event>,
    pub error: Option<String>,
    pub attempts: Vec<Record>,
}
#[derive(Serialize)]
pub struct Report {
    pub timing_identity: &'static str,
    pub clock: &'static str,
    pub arrival_schedule: &'static str,
    pub warmup_schedule: &'static str,
    pub initialization_ns: u64,
    pub warmup_started_ns: u64,
    pub warmup_drained_ns: u64,
    pub measured_started_ns: u64,
    pub measured_drained_ns: u64,
    pub cleanup_ns: u64,
    pub warmup: Vec<Record>,
    pub requests: Vec<Record>,
    pub passed: bool,
    pub interrupted: bool,
    pub errors: Vec<String>,
}

enum Sender {
    Http1(hyper::client::conn::http1::SendRequest<RequestBody>),
    Http2(hyper::client::conn::http2::SendRequest<RequestBody>),
}
struct Connection {
    authority: String,
    scheme: String,
    h2: bool,
    reusable: bool,
    sender: Option<Sender>,
    driver: Option<tokio::task::JoinHandle<Result<(), hyper::Error>>>,
}
impl Connection {
    async fn open(request: &Request, timeout: Duration) -> Result<Self, Error> {
        let uri: hyper::Uri = request.url.parse()?;
        let authority = uri
            .authority()
            .ok_or("missing URL authority")?
            .as_str()
            .to_owned();
        let socket =
            tokio::time::timeout(timeout, crate::transport::connect(&request.url, true)).await??;
        let h2 = matches!(request.framing, Framing::Grpc | Framing::GrpcUnary);
        let (sender, driver) = if h2 {
            let (sender, connection) = tokio::time::timeout(
                timeout,
                hyper::client::conn::http2::handshake(TokioExecutor::new(), TokioIo::new(socket)),
            )
            .await??;
            (Sender::Http2(sender), tokio::spawn(connection))
        } else {
            let (sender, connection) = tokio::time::timeout(
                timeout,
                hyper::client::conn::http1::handshake(TokioIo::new(socket)),
            )
            .await??;
            (Sender::Http1(sender), tokio::spawn(connection))
        };
        Ok(Self {
            authority,
            scheme: uri.scheme_str().ok_or("missing URL scheme")?.to_owned(),
            h2,
            reusable: true,
            sender: Some(sender),
            driver: Some(driver),
        })
    }
    fn matches(&self, request: &Request) -> bool {
        let Ok(uri) = request.url.parse::<hyper::Uri>() else {
            return false;
        };
        self.reusable
            && self
                .driver
                .as_ref()
                .is_some_and(|driver| !driver.is_finished())
            && match self.sender.as_ref() {
                Some(Sender::Http1(sender)) => !sender.is_closed(),
                Some(Sender::Http2(sender)) => !sender.is_closed(),
                None => false,
            }
            && uri.scheme_str() == Some(self.scheme.as_str())
            && uri.authority().map(|a| a.as_str()) == Some(self.authority.as_str())
            && matches!(request.framing, Framing::Grpc | Framing::GrpcUnary) == self.h2
    }
    async fn drain(&mut self) {
        // The driver owns all transport IO. On cancellation/error close that
        // owner and JOIN its task; dropping a JoinHandle is not a drain fence.
        self.sender.take();
        if let Some(driver) = self.driver.take() {
            driver.abort();
            let _ = driver.await;
        }
    }
    async fn execute(
        &mut self,
        spec: &Request,
        row: &mut Record,
        limits: (usize, usize),
        observer: Option<&crate::event_output::Observer>,
    ) -> Result<(), Error> {
        let uri: hyper::Uri = spec.url.parse()?;
        let target = if self.h2 {
            uri.to_string()
        } else {
            uri.path_and_query().map_or("/", |v| v.as_str()).to_owned()
        };
        let mut request = hyper::Request::builder()
            .method(spec.method.as_str())
            .uri(target)
            .header("host", &self.authority);
        for (name, value) in &spec.headers {
            request = request.header(name, value);
        }
        let (body, bound) = send_time::bind(&spec.body, &spec.send_time_unix_ms_offsets)?;
        send_time::record(row, bound);
        let (body, bound_ns) =
            send_time::bind_json_ns(&body, &spec.send_time_unix_ns_json_pointers)?;
        if let Some(value) = bound_ns {
            row.protocol_metadata
                .insert("bound_send_time_unix_ns".into(), value.to_string());
        }
        let request = request.body(Full::new(body).boxed_unsync())?;
        // Payloads, headers, URI and the connection exist before this clock.
        row.start_ns = now();
        let response = match self.sender.as_mut().ok_or("connection closed")? {
            Sender::Http1(sender) => sender.send_request(request).await?,
            Sender::Http2(sender) => sender.send_request(request).await?,
        };
        row.headers_ns = Some(now());
        // A clean response can retire its connection. Do not discover that by
        // submitting the next POST to a dead sender or silently replaying it.
        // The old driver is joined and replacement connection initialized
        // before the next request's send clock.
        self.reusable = self.h2
            || (response.version() != hyper::Version::HTTP_10
                && !response
                    .headers()
                    .get_all(hyper::header::CONNECTION)
                    .iter()
                    .filter_map(|value| value.to_str().ok())
                    .flat_map(|value| value.split(','))
                    .any(|token| token.trim().eq_ignore_ascii_case("close")));
        row.status = response.status().as_u16();
        row.response_headers = response
            .headers()
            .iter()
            .map(|(key, value)| {
                (
                    key.to_string(),
                    crate::plan_input::audit_response_header(
                        key.as_str(),
                        value.to_str().unwrap_or(""),
                    ),
                )
            })
            .collect();
        if let Some(observer) = observer {
            observer.emit("headers", row)?;
        }
        let mut body = response.into_body();
        let mut frames = Decoder::new(spec.framing, spec.terminal.clone(), limits.0);
        frames.terminal_json_pointer = spec.terminal_json_pointer.clone();
        frames.terminal_json_equals = spec.terminal_json_equals.clone();
        frames.expected_frames = spec.expected_frames.clone();
        frames.alternatives = spec.terminal_alternatives.clone();
        let diagnostic = std::env::var_os("OMNI_FLOW_FIRST_OUTPUT_DIAGNOSTICS").as_deref()
            == Some(std::ffi::OsStr::new("1"));
        let mut received = 0usize;
        // Error responses may be plain text even when successful responses use
        // SSE or binary framing. Preserve bounded diagnostics without asking
        // the success decoder to parse a gateway error as protocol output.
        let http_error = !(200..300).contains(&row.status);
        let mut error_body = Vec::new();
        let mut grpc_status = None;
        while let Some(frame) = body.frame().await {
            let frame = frame?;
            if let Some(trailers) = frame.trailers_ref() {
                grpc_status = trailers
                    .get("grpc-status")
                    .map(|v| v.to_str().unwrap_or("invalid").to_owned());
            }
            if let Ok(data) = frame.into_data() {
                let observed = now();
                if diagnostic && !data.is_empty() {
                    row.protocol_metadata
                        .entry("first_body_ready_ns".into())
                        .or_insert_with(|| observed.to_string());
                }
                received = received
                    .checked_add(data.len())
                    .ok_or("response size overflow")?;
                if http_error {
                    let remaining = 8192usize.saturating_sub(error_body.len());
                    error_body.extend_from_slice(&data[..data.len().min(remaining)]);
                    row.protocol_metadata
                        .insert("http_error_body_base64".into(), base64::encode(&error_body));
                    row.protocol_metadata.insert(
                        "http_error_body_truncated".into(),
                        (received > error_body.len()).to_string(),
                    );
                    row.protocol_metadata
                        .insert("response_body_bytes".into(), received.to_string());
                }
                if received > limits.1 {
                    return Err("response exceeds configured byte bound".into());
                }
                if http_error {
                    continue;
                }
                for data in frames.feed(&data, false)? {
                    let terminal = frames.is_terminal(&data);
                    // JSON pointers are an explicit JSON syntax capability.
                    // Validate each nonterminal application frame before the
                    // next transport read, while retaining its raw evidence.
                    // JSON scalars/arrays/root values remain valid JSON.
                    let syntax_error = if matches!(&terminal, Ok(false))
                        && !spec.output_json_pointers.is_empty()
                    {
                        serde_json::from_slice::<serde_json::Value>(&data).err()
                    } else {
                        None
                    };
                    if diagnostic && row.events.is_empty() {
                        row.protocol_metadata
                            .insert("first_line_ready_ns".into(), observed.to_string());
                        row.protocol_metadata
                            .insert("first_parse_finished_ns".into(), now().to_string());
                    }
                    row.events.push(Event {
                        observed_ns: observed,
                        data,
                    });
                    if let Some(observer) = observer {
                        observer.emit("frame", row)?;
                    }
                    if terminal? {
                        row.terminal_ns = Some(observed);
                    }
                    if let Some(error) = syntax_error {
                        return Err(error.into());
                    }
                    if spec.disconnect_after_output && (200..300).contains(&row.status) {
                        let event = &row.events.last().unwrap().data;
                        let value: serde_json::Value = serde_json::from_slice(event)?;
                        if spec.output_json_pointers.iter().any(|p| {
                            value.pointer(p).is_some_and(|v| match v {
                                serde_json::Value::String(s) => !s.trim().is_empty(),
                                serde_json::Value::Array(a) => !a.is_empty(),
                                _ => false,
                            })
                        }) {
                            drop(body);
                            self.drain().await;
                            row.terminal_ns = Some(observed);
                            row.drained_ns = now();
                            row.protocol_metadata
                                .insert("disconnect_after_output".into(), "true".into());
                            row.protocol_metadata
                                .insert("response_body_bytes".into(), received.to_string());
                            return Ok(());
                        }
                    }
                }
            }
        }
        let observed = now();
        if http_error {
            row.drained_ns = observed;
            row.protocol_metadata
                .insert("response_body_bytes".into(), received.to_string());
            row.protocol_metadata
                .entry("http_error_body_base64".into())
                .or_insert_with(|| base64::encode(&error_body));
            row.protocol_metadata
                .entry("http_error_body_truncated".into())
                .or_insert_with(|| "false".into());
            return Err(format!("HTTP {}", row.status).into());
        }
        for data in frames.feed(&[], true)? {
            let terminal = frames.is_terminal(&data);
            row.events.push(Event {
                observed_ns: observed,
                data,
            });
            if let Some(observer) = observer {
                observer.emit("frame", row)?;
            }
            if terminal? {
                row.terminal_ns = Some(observed);
            }
        }
        row.drained_ns = observed;
        row.protocol_metadata
            .insert("response_body_bytes".into(), received.to_string());
        if matches!(spec.framing, Framing::Grpc | Framing::GrpcUnary)
            && grpc_status.as_deref() != Some("0")
        {
            return Err(format!("missing/failed gRPC trailer: {grpc_status:?}").into());
        }
        if matches!(spec.framing, Framing::GrpcUnary) && row.events.len() != 1 {
            return Err("unary gRPC response must contain exactly one message".into());
        }
        if !(200..300).contains(&row.status) {
            return Err(format!("HTTP {}", row.status).into());
        }
        if spec.terminal.is_some() && row.terminal_ns.is_none() {
            return Err(format!("EOF before declared terminal frame {:?}", spec.terminal).into());
        }
        if !frames.expected_frames.is_empty() && frames.next_frame != frames.expected_frames.len() {
            return Err("incomplete declared JSON frame sequence".into());
        }
        if row.terminal_ns.is_none() {
            row.terminal_ns = Some(observed);
        }
        if let Some(contract) = &spec.output_contract {
            contract.check(&row.events)?;
        }
        if !spec.output_json_pointers.is_empty() {
            if !has_nonempty_json_output(spec, &row.events, &spec.output_json_pointers, true)? {
                return Err("no generated text received".into());
            }
        }
        Ok(())
    }
}

fn has_nonempty_json_output(
    spec: &Request,
    events: &[Event],
    pointers: &[String],
    check_errors: bool,
) -> Result<bool, Error> {
    let mut output = false;
    for event in events {
        if spec
            .terminal
            .as_ref()
            .is_some_and(|terminal| event.data == terminal.as_bytes())
        {
            continue;
        }
        let value: serde_json::Value = serde_json::from_slice(&event.data)?;
        if check_errors {
            if value.get("error").is_some_and(|v| !v.is_null()) {
                return Err(format!("server error: {}", value["error"]).into());
            }
            if value
                .pointer("/choices/0/finish_reason")
                .and_then(|v| v.as_str())
                == Some("error")
            {
                return Err("server finish_reason=error".into());
            }
        }
        output |= pointers.iter().any(|path| {
            value.pointer(path).is_some_and(|v| match v {
                serde_json::Value::String(s) => !s.trim().is_empty(),
                serde_json::Value::Array(v) => !v.is_empty(),
                _ => false,
            })
        });
    }
    Ok(output)
}

struct Decoder {
    expected_frames: Arc<Vec<FrameConstraint>>,
    next_frame: usize,
    terminal_json_pointer: Option<String>,
    terminal_json_equals: BTreeMap<String, serde_json::Value>,
    framing: Framing,
    terminal: Option<String>,
    alternatives: Vec<String>,
    pending: Vec<u8>,
    sse: Vec<Vec<u8>>,
    max: usize,
    finished: bool,
}
impl Decoder {
    fn new(framing: Framing, terminal: Option<String>, max: usize) -> Self {
        Self {
            terminal_json_pointer: None,
            terminal_json_equals: BTreeMap::new(),
            expected_frames: Arc::default(),
            next_frame: 0,
            framing,
            terminal,
            alternatives: Vec::new(),
            pending: Vec::new(),
            sse: Vec::new(),
            max,
            finished: false,
        }
    }
    fn feed(&mut self, data: &[u8], eof: bool) -> Result<Vec<Vec<u8>>, Error> {
        self.pending.extend_from_slice(data);
        let mut out = Vec::new();
        match self.framing {
            Framing::Chunks => {
                if !self.pending.is_empty() {
                    out.push(std::mem::take(&mut self.pending));
                }
            }
            Framing::Json | Framing::Binary => {
                if eof && !self.pending.is_empty() {
                    out.push(std::mem::take(&mut self.pending));
                }
            }
            Framing::Grpc | Framing::GrpcUnary => {
                while self.pending.len() >= 5 {
                    if self.pending[0] != 0 {
                        return Err("compressed gRPC messages are unsupported".into());
                    }
                    let count = u32::from_be_bytes(self.pending[1..5].try_into().unwrap()) as usize;
                    if count > self.max {
                        return Err("gRPC frame exceeds configured bound".into());
                    }
                    if self.pending.len() < count + 5 {
                        break;
                    }
                    out.push(self.pending[5..count + 5].to_vec());
                    self.pending.drain(..count + 5);
                }
                if eof && !self.pending.is_empty() {
                    return Err("truncated gRPC frame".into());
                }
            }
            Framing::Sse | Framing::Ndjson => {
                while let Some(end) = self.pending.iter().position(|b| *b == b'\n') {
                    let mut line: Vec<u8> = self.pending.drain(..=end).collect();
                    line.pop();
                    if line.last() == Some(&b'\r') {
                        line.pop();
                    }
                    if line.len() > self.max {
                        return Err("line exceeds configured bound".into());
                    }
                    if matches!(self.framing, Framing::Sse) {
                        if line.is_empty() {
                            if !self.sse.is_empty() {
                                let data = self.sse.join(&b'\n');
                                self.sse.clear();
                                out.push(data);
                            }
                        } else if let Some(value) = line.strip_prefix(b"data:") {
                            self.sse
                                .push(value.strip_prefix(b" ").unwrap_or(value).to_vec());
                        }
                        if self.sse.iter().map(|v| v.len() + 1).sum::<usize>() > self.max {
                            return Err("SSE frame exceeds configured bound".into());
                        }
                    } else if !line.iter().all(u8::is_ascii_whitespace) {
                        out.push(line);
                    }
                }
                if eof && (!self.pending.is_empty() || !self.sse.is_empty()) {
                    return Err("truncated application frame at EOF".into());
                }
            }
        }
        if self.pending.len() > self.max {
            return Err("incomplete frame exceeds configured bound".into());
        }
        Ok(out)
    }
    fn is_terminal(&mut self, data: &[u8]) -> Result<bool, Error> {
        if self.finished {
            return Err("application frame after terminal".into());
        }
        let parsed = if self.terminal_json_pointer.is_some() || !self.expected_frames.is_empty() {
            Some(serde_json::from_slice::<serde_json::Value>(data)?)
        } else {
            None
        };
        if !self.expected_frames.is_empty() {
            let rule = self
                .expected_frames
                .get(self.next_frame)
                .ok_or("unexpected extra JSON frame")?;
            let value = parsed.as_ref().unwrap();
            for (pointer, expected) in &rule.equals {
                if value.pointer(pointer) != Some(expected) {
                    return Err(
                        format!("JSON frame {} differs at {pointer}", self.next_frame).into(),
                    );
                }
            }
            if rule
                .present
                .iter()
                .any(|pointer| value.pointer(pointer).is_none())
            {
                return Err(format!("JSON frame {} lacks required field", self.next_frame).into());
            }
            if rule.nonempty_strings.iter().any(|pointer| {
                !value
                    .pointer(pointer)
                    .and_then(|v| v.as_str())
                    .is_some_and(|s| !s.trim().is_empty())
            }) {
                return Err(format!(
                    "JSON frame {} lacks required nonempty string",
                    self.next_frame
                )
                .into());
            }
            for pointer in &rule.nonempty_wav_base64 {
                let encoded = value.pointer(pointer).and_then(|value| value.as_str())
                    .filter(|value| !value.is_empty()).ok_or("JSON frame lacks required WAV base64 string")?;
                let bytes = base64::decode(encoded)?;
                response_wav::nonempty_pcm(&bytes)?;
            }
            self.next_frame += 1;
        }
        let is_terminal = if let Some(pointer) = &self.terminal_json_pointer {
            let value = parsed.as_ref().unwrap();
            let selected = value.pointer(pointer).and_then(|v| v.as_str());
            self.terminal
                .iter()
                .chain(&self.alternatives)
                .any(|v| selected == Some(v.as_str()))
                && self
                    .terminal_json_equals
                    .iter()
                    .all(|(pointer, expected)| value.pointer(pointer) == Some(expected))
        } else {
            match self.framing {
                // Triton ModelStreamInferResponse.error_message is protobuf field 1.
                // The protocol adapter supplies the exact terminal sentinel.
                Framing::Grpc => {
                    let field = protobuf_bytes_field(data, 1)?;
                    self.terminal
                        .iter()
                        .chain(&self.alternatives)
                        .any(|value| field == Some(value.as_bytes()))
                }
                _ => self
                    .terminal
                    .iter()
                    .chain(&self.alternatives)
                    .any(|value| data == value.as_bytes()),
            }
        };
        self.finished = is_terminal;
        Ok(is_terminal)
    }
}

fn protobuf_bytes_field(mut input: &[u8], wanted: u64) -> Result<Option<&[u8]>, Error> {
    fn varint(input: &mut &[u8]) -> Result<u64, Error> {
        let mut value = 0u64;
        for shift in (0..70).step_by(7) {
            let byte = *input.first().ok_or("truncated protobuf varint")?;
            *input = &input[1..];
            if shift == 63 && byte > 1 {
                return Err("protobuf varint overflow".into());
            }
            value |= u64::from(byte & 127) << shift;
            if byte < 128 {
                return Ok(value);
            }
        }
        Err("protobuf varint overflow".into())
    }
    while !input.is_empty() {
        let tag = varint(&mut input)?;
        if tag >> 3 == 0 {
            return Err("invalid protobuf field zero".into());
        }
        let count = match tag & 7 {
            0 => {
                varint(&mut input)?;
                0
            }
            1 => 8,
            2 => usize::try_from(varint(&mut input)?)?,
            5 => 4,
            _ => return Err("unsupported protobuf wire type".into()),
        };
        if input.len() < count {
            return Err("truncated protobuf field".into());
        }
        if tag >> 3 == wanted {
            if tag & 7 != 2 {
                return Err("expected length-delimited protobuf field".into());
            }
            return Ok(Some(&input[..count]));
        }
        input = &input[count..];
    }
    Ok(None)
}

async fn attempt(
    lane: usize,
    spec: &Request,
    plan: &Plan,
    connection: &mut Option<Connection>,
    stop: &tokio::sync::watch::Receiver<bool>,
    sequence_deadline: Option<tokio::time::Instant>,
) -> Record {
    let mut row = Record {
        id: spec.id.clone(),
        template_id: None,
        pass_index: None,
        sequence_index: None,
        lane,
        start_ns: now(),
        headers_ns: None,
        terminal_ns: None,
        drained_ns: 0,
        status: 0,
        response_headers: BTreeMap::new(),
        protocol_metadata: BTreeMap::new(),
        events: Vec::new(),
        error: None,
        attempts: Vec::new(),
    };
    let started = tokio::time::Instant::now();
    let request_deadline = started + Duration::from_secs_f64(plan.timeout_s);
    let sequence_limited = sequence_deadline.is_some_and(|deadline| deadline <= request_deadline);
    let deadline = sequence_deadline.map_or(request_deadline, |value| value.min(request_deadline));
    let timeout = deadline.saturating_duration_since(started);
    // Binding a prior response can consume the remaining chain budget. Never
    // poll/send a successor after that budget has already expired.
    if timeout.is_zero() {
        row.error = Some("sequence deadline exceeded before request send".into());
        row.drained_ns = now();
        if let Some(observer) = &plan.event_output {
            if let Err(error) = observer.emit("drained", &row) {
                row.error = Some(error.to_string());
            }
        }
        return row;
    }
    // A failed/replaced connection is initialized separately from the request
    // send clock. Every retry is explicit in the plan; POST is never retried.
    let mut cancellation = stop.clone();
    let work = async {
        if !connection.as_ref().is_some_and(|c| c.matches(spec)) {
            if let Some(c) = connection.as_mut() {
                c.drain().await;
            }
            *connection = Some(Connection::open(spec, timeout).await?);
        }
        connection
            .as_mut()
            .unwrap()
            .execute(
                spec,
                &mut row,
                (plan.max_frame_bytes, plan.max_response_bytes),
                plan.event_output.as_ref(),
            )
            .await
    };
    let result = tokio::select! {
        result = tokio::time::timeout_at(deadline, work) => result.map_err(|_| {
            if sequence_limited {"sequence deadline exceeded".into()}
            else {"request deadline exceeded".into()}
        }).and_then(|r| r),
        _ = cancellation.wait_for(|v| *v) => Err::<(), Error>("client interrupted".into()),
    };
    if let Err(error) = result {
        row.error = Some(error.to_string());
        if let Some(c) = connection.as_mut() {
            c.drain().await;
        }
        *connection = None;
        row.drained_ns = now();
    }
    if row.drained_ns == 0 {
        row.drained_ns = now();
    }
    if let Some(observer) = &plan.event_output {
        if let Err(error) = observer.emit("drained", &row) {
            row.error = Some(error.to_string());
        }
    }
    row
}

fn should_retry_attempt(
    spec: &Request,
    row: &mut Record,
    stopped: bool,
    deadline_elapsed: bool,
) -> bool {
    if stopped || deadline_elapsed {
        return false;
    }
    let missing_required_answer = row.error.is_none()
        && !spec.empty_output_json_pointers.is_empty()
        && !has_nonempty_json_output(
            spec,
            &row.events,
            &spec.empty_output_json_pointers,
            false,
        )
        .unwrap_or(false);
    if missing_required_answer {
        row.error = Some("no generated text received".into());
    }
    row.error.is_some()
}

async fn request(
    lane: usize,
    spec: &Request,
    plan: &Plan,
    connection: &mut Option<Connection>,
    stop: &tokio::sync::watch::Receiver<bool>,
    sequence_deadline: Option<tokio::time::Instant>,
) -> Record {
    let mut row = attempt(lane, spec, plan, connection, stop, sequence_deadline).await;
    let started = row.start_ns;
    let mut previous = Vec::new();
    for (index, body) in spec.retry_bodies.iter().enumerate() {
        let deadline_elapsed =
            sequence_deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline);
        if !should_retry_attempt(spec, &mut row, *stop.borrow(), deadline_elapsed) {
            break;
        }
        let empty = row.error.as_deref() == Some("no generated text received");
        previous.push(row);
        let mut retry = spec.clone();
        retry.body = if empty {
            spec.empty_output_retry_bodies
                .get(index)
                .unwrap_or(body)
                .clone()
        } else {
            body.clone()
        };
        row = attempt(lane, &retry, plan, connection, stop, sequence_deadline).await;
    }
    // Keep every failed attempt. Logical request latency starts at its FIRST
    // send, including explicit recovery; a retry never erases elapsed time.
    if !previous.is_empty() {
        row.start_ns = started;
        row.attempts = previous;
    }
    row
}

fn validate_sequences(groups: Option<&[Vec<usize>]>, count: usize) -> Result<(), Error> {
    if let Some(groups) = groups {
        let mut seen = vec![false; count];
        for group in groups {
            if group.is_empty() {
                return Err("empty request sequence".into());
            }
            for &index in group {
                let slot = seen
                    .get_mut(index)
                    .ok_or("sequence request index out of range")?;
                if *slot {
                    return Err("duplicate sequence request index".into());
                }
                *slot = true;
            }
        }
        if seen.iter().any(|v| !v) {
            return Err("sequences must partition all requests".into());
        }
    }
    Ok(())
}

fn claim_next_group(
    next: &AtomicUsize,
    total_groups: usize,
    min_duration_ns: Option<u64>,
    phase_started_ns: u64,
) -> Option<usize> {
    loop {
        let current = next.load(Ordering::Acquire);
        if current >= total_groups {
            let Some(limit_ns) = min_duration_ns else {
                return None;
            };
            if now().saturating_sub(phase_started_ns) >= limit_ns {
                return None;
            }
        }
        if next
            .compare_exchange_weak(
                current,
                current + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            return Some(current);
        }
    }
}

async fn phase(
    plan: Arc<Plan>,
    specs: Vec<Request>,
    groups: Option<Vec<Vec<usize>>>,
    admission: Arc<AtomicBool>,
    failure: tokio::sync::mpsc::UnboundedSender<String>,
    failure_reason: Arc<std::sync::Mutex<Option<String>>>,
    concurrency: usize,
    connections: Vec<Option<Connection>>,
    stop: tokio::sync::watch::Receiver<bool>,
    min_duration_ns: Option<u64>,
    phase_started_ns: u64,
    is_sequences: bool,
) -> (Vec<Record>, Vec<Option<Connection>>) {
    let groups = Arc::new(groups.unwrap_or_else(|| (0..specs.len()).map(|i| vec![i]).collect()));
    let specs = Arc::new(specs);
    let next = Arc::new(AtomicUsize::new(0));
    let physical_next = Arc::new(AtomicUsize::new(0));
    let mut jobs = Vec::new();
    let barrier = Arc::new(tokio::sync::Barrier::new(concurrency));
    for (lane, mut connection) in connections.into_iter().enumerate() {
        let (
            plan,
            specs,
            groups,
            next,
            physical_next,
            stop,
            barrier,
            admission,
            failure,
            failure_reason,
        ) = (
            plan.clone(),
            specs.clone(),
            groups.clone(),
            next.clone(),
            physical_next.clone(),
            stop.clone(),
            barrier.clone(),
            admission.clone(),
            failure.clone(),
            failure_reason.clone(),
        );
        jobs.push(tokio::spawn(async move {
            let mut rows = Vec::new();
            if lane < concurrency {
                barrier.wait().await;
                while !*stop.borrow() && !admission.load(Ordering::Acquire) {
                    let Some(seq_num) =
                        claim_next_group(&next, groups.len(), min_duration_ns, phase_started_ns)
                    else {
                        break;
                    };
                    let pass = seq_num / groups.len();
                    let group = &groups[seq_num % groups.len()];
                    let sequence_deadline = plan.sequence_timeout_s.map(|seconds|
                        tokio::time::Instant::now() + Duration::from_secs_f64(seconds));
                    let mut previous = std::collections::HashMap::new();
                    for &request_index in group {
                        if *stop.borrow() || admission.load(Ordering::Acquire) {
                            break;
                        }
                        let template = &specs[request_index];
                        let logical_id = if min_duration_ns.is_some() {
                            let ordinal = if is_sequences {
                                physical_next.fetch_add(1, Ordering::Relaxed)
                            } else {
                                seq_num
                            };
                            format!("requests-{ordinal}")
                        } else {
                            template.id.clone()
                        };
                        let pass_spec = match instantiate_pass_spec(template, pass, logical_id) {
                            Ok(spec) => spec,
                            Err(error) => {
                                let reason = format!("repeat suffix binding: {error}");
                                *failure_reason.lock().unwrap() = Some(reason.clone());
                                admission.store(true, Ordering::Release);
                                let _ = failure.send(reason);
                                break;
                            }
                        };
                        let spec = match bind_response(&pass_spec, &rows, &previous) {
                            Ok(spec) => spec,
                            Err(error) => {
                                let reason = format!("response binding: {error}");
                                *failure_reason.lock().unwrap() = Some(reason.clone());
                                admission.store(true, Ordering::Release);
                                let _ = failure.send(reason);
                                break;
                            }
                        };
                        let mut row =
                            request(lane, &spec, &plan, &mut connection, &stop, sequence_deadline)
                                .await;
                        if min_duration_ns.is_some() {
                            row.template_id = Some(template.id.clone());
                            row.pass_index = Some(pass);
                            if is_sequences {
                                row.sequence_index = Some(seq_num);
                            }
                        }
                        let failed = row.error.is_some();
                        if failed && plan.fail_fast && !admission.swap(true, Ordering::AcqRel) {
                            let reason = format!(
                                "request failure: {}: {}",
                                row.id,
                                row.error.as_deref().unwrap_or("unknown")
                            );
                            *failure_reason.lock().unwrap() = Some(reason.clone());
                            let _ = failure.send(reason);
                        }
                        previous.insert(request_index, rows.len());
                        rows.push(row);
                        // A dependent request must never run after its predecessor failed.
                        if failed {
                            break;
                        }
                    }
                }
            }
            (rows, connection)
        }));
    }
    let mut rows = Vec::new();
    let mut connections = Vec::new();
    for job in jobs {
        let (mut lane_rows, connection) = job.await.expect("native benchmark lane panicked");
        rows.append(&mut lane_rows);
        connections.push(connection);
    }
    (rows, connections)
}

pub mod event_output;
pub mod failure_gate;
pub mod grpc_script;
mod plan_input;
pub mod queue_service;
mod send_time;
mod start_barrier;
mod transport;
pub mod websocket;
mod websocket_script;

/// One signal/cancellation owner shared by all benchmark protocol adapters.
pub fn signal_owner() -> (
    tokio::sync::watch::Receiver<bool>,
    Arc<AtomicBool>,
    tokio::task::JoinHandle<()>,
) {
    let (stop_tx, stop) = tokio::sync::watch::channel(false);
    let interrupted = Arc::new(AtomicBool::new(false));
    let interrupted_task = interrupted.clone();
    // Register both handlers before any network/driver creation. Standalone
    // native clients may receive parent-death cancellation during startup.
    let mut terminate = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        .expect("SIGTERM registration");
    let mut interrupt = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())
        .expect("SIGINT registration");
    let signal = tokio::spawn(async move {
        tokio::select! { _ = interrupt.recv() => {}, _ = terminate.recv() => {} }
        interrupted_task.store(true, Ordering::Release);
        let _ = stop_tx.send(true);
    });
    (stop, interrupted, signal)
}

pub async fn run(plan: Plan) -> Result<Report, Error> {
    let (stop, interrupted, signal) = signal_owner();
    let result = run_with_cancellation(plan, stop, interrupted).await;
    signal.abort();
    let _ = signal.await;
    result
}

pub async fn run_with_cancellation(
    plan: Plan,
    signal_stop: tokio::sync::watch::Receiver<bool>,
    interrupted: Arc<AtomicBool>,
) -> Result<Report, Error> {
    let started = now();
    let plan = Arc::new(plan);
    let gate = failure_gate::Gate::start(
        signal_stop,
        plan.failure_log.clone(),
        plan.failure_drain_grace_s,
    );
    let stop = gate.stop.clone();
    let mut connections = Vec::new();
    let mut errors = Vec::new();
    let first = plan.warmup.first().unwrap_or(&plan.requests[0]);
    for _ in 0..plan.concurrency {
        let mut cancellation = stop.clone();
        let connected = tokio::select! {
            result = Connection::open(first, Duration::from_secs_f64(plan.timeout_s)) => result,
            _ = cancellation.wait_for(|v| *v) => Err::<Connection, Error>("initialization interrupted".into()),
        };
        match connected {
            Ok(connection) => connections.push(Some(connection)),
            Err(error) => {
                errors.push(format!("initialization: {error}"));
                connections.push(None);
            }
        }
        if *stop.borrow() {
            break;
        }
    }
    let initialization_ns = now() - started;
    if let Some(barrier) = &plan.start_barrier {
        if let Err(error) = barrier.wait("warmup", &stop).await {
            errors.push(error.to_string());
        }
    }
    let warmup_started_ns = now();
    let mut warmup = Vec::new();
    // Fixed waves of independent requests or explicitly declared causal chains.
    let warmup_groups: Vec<Vec<usize>> = plan
        .warmup_sequences
        .clone()
        .unwrap_or_else(|| (0..plan.warmup.len()).map(|i| vec![i]).collect());
    for wave in warmup_groups.chunks(plan.warmup_concurrency) {
        if !errors.is_empty() || *stop.borrow() {
            break;
        }
        let (mut rows, owners) = phase(
            plan.clone(),
            plan.warmup.clone(),
            Some(wave.to_vec()),
            gate.admission.clone(),
            gate.trigger.clone(),
            gate.reason.clone(),
            plan.warmup_concurrency,
            connections,
            stop.clone(),
            None,
            warmup_started_ns,
            plan.warmup_sequences.is_some(),
        )
        .await;
        connections = owners;
        if rows.iter().any(|r| r.error.is_some()) {
            errors.push("warmup failed".into());
        }
        warmup.append(&mut rows);
    }
    let warmup_drained_ns = now();
    if let Some(barrier) = &plan.start_barrier {
        if errors.is_empty() {
            if let Err(error) = barrier.wait("measured", &stop).await {
                errors.push(error.to_string());
            }
        }
    }
    let measured_started_ns = now();
    let min_duration_ns = plan
        .min_duration_s
        .map(|seconds| (seconds * 1e9) as u64);
    let mut requests = Vec::new();
    let groups = plan
        .sequences
        .clone()
        .unwrap_or_else(|| (0..plan.requests.len()).map(|i| vec![i]).collect());
    let stages = plan
        .sequence_stages
        .clone()
        .unwrap_or_else(|| vec![(0..groups.len()).collect()]);
    for stage in stages {
        if !errors.is_empty() || *stop.borrow() || gate.admission.load(Ordering::Acquire) {
            break;
        }
        let stage_groups = stage.iter().map(|&i| groups[i].clone()).collect();
        let (mut rows, owners) = phase(
            plan.clone(),
            plan.requests.clone(),
            Some(stage_groups),
            gate.admission.clone(),
            gate.trigger.clone(),
            gate.reason.clone(),
            plan.concurrency,
            connections,
            stop.clone(),
            min_duration_ns,
            measured_started_ns,
            plan.sequences.is_some(),
        )
        .await;
        connections = owners;
        requests.append(&mut rows);
    }
    let measured_drained_ns = now();
    let cleanup_started = now();
    for c in connections.iter_mut().flatten() {
        c.drain().await;
    }
    if let Some(reason) = gate.finish().await {
        errors.push(reason);
    }
    let interrupted = interrupted.load(Ordering::Acquire);
    let elapsed_ns = measured_drained_ns.saturating_sub(measured_started_ns);
    let count_ok = if let Some(limit_ns) = min_duration_ns {
        requests.len() >= plan.requests.len() && elapsed_ns >= limit_ns
    } else {
        requests.len() == plan.requests.len()
    };
    let passed = !interrupted
        && errors.is_empty()
        && count_ok
        && requests.iter().all(|r| r.error.is_none());
    Ok(Report {
        timing_identity: TIMING_IDENTITY,
        clock: "CLOCK_MONOTONIC/client-host/ns",
        arrival_schedule: if plan.min_duration_s.is_some() {
            if plan.sequences.is_some() {
                "sustained-ordered-sequences-v1"
            } else {
                "sustained-closed-loop-v1"
            }
        } else if plan.sequences.is_some() {
            "bounded-ordered-sequences-v1"
        } else {
            "bounded-closed-loop-v1"
        },
        warmup_schedule: if plan.warmup_sequences.is_some() {
            "fixed-sequence-waves-v1"
        } else {
            "fixed-waves-v1"
        },
        initialization_ns,
        warmup_started_ns,
        warmup_drained_ns,
        measured_started_ns,
        measured_drained_ns,
        cleanup_ns: now() - cleanup_started,
        warmup,
        requests,
        passed,
        interrupted,
        errors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sequence_deadline_is_optional_positive_and_bounded() {
        let directory = std::env::temp_dir().join(format!("omni-sequence-deadline-plan-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("body.json"), "{}").unwrap();
        let path = directory.join("plan.json");
        let mut plan = serde_json::json!({"version":1,"concurrency":1,"warmup_concurrency":1,"timeout_s":1,
            "requests":[{"id":"one","url":"http://localhost:1/graph","body_file":"body.json","framing":"json"}]});
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(Plan::read(&path).unwrap().sequence_timeout_s.is_none());
        plan["sequence_timeout_s"] = serde_json::json!(0.25);
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert_eq!(Plan::read(&path).unwrap().sequence_timeout_s, Some(0.25));
        for invalid in [serde_json::json!(0), serde_json::json!(-1), serde_json::json!(1e300), serde_json::json!("0.25")] {
            plan["sequence_timeout_s"] = invalid;
            std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
            assert!(Plan::read(&path).is_err());
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn terminal_value_plan_validation_is_additive_and_strict() {
        let directory =
            std::env::temp_dir().join(format!("omni-terminal-value-plan-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("body.json"), "{}").unwrap();
        let path = directory.join("plan.json");
        let request = serde_json::json!({"id":"one","url":"http://localhost:1/graph","body_file":"body.json",
            "framing":"ndjson","terminal":"finish","terminal_json_pointer":"/kind"});
        let mut plan = serde_json::json!({"version":1,"concurrency":1,"warmup_concurrency":1,"timeout_s":1,"requests":[request]});
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(Plan::read(&path).unwrap().requests[0]
            .terminal_json_equals
            .is_empty());
        plan["requests"][0]["terminal_json_equals"] =
            serde_json::json!({"/proof":[],"/optional":null});
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert_eq!(
            Plan::read(&path).unwrap().requests[0]
                .terminal_json_equals
                .len(),
            2
        );
        let valid = plan.clone();
        for change in 0..3 {
            let mut invalid = valid.clone();
            match change {
                0 => invalid["requests"][0]["terminal_json_pointer"] = serde_json::Value::Null,
                1 => {
                    invalid["requests"][0]["terminal_json_equals"] =
                        serde_json::json!({"not-absolute":[]})
                }
                _ => invalid["requests"][0]["framing"] = serde_json::json!("binary"),
            }
            std::fs::write(&path, serde_json::to_vec(&invalid).unwrap()).unwrap();
            assert!(Plan::read(&path).is_err());
        }
        std::fs::remove_dir_all(directory).unwrap();
    }
    #[test]
    fn json_terminal_exact_values_distinguish_business_and_physical_finish() {
        let mut decoder = Decoder::new(Framing::Ndjson, Some("finish".into()), 1024);
        decoder.terminal_json_pointer = Some("/kind".into());
        decoder
            .terminal_json_equals
            .insert("/data/__system_finish__".into(), serde_json::json!([]));
        for frame in [
            br#"{"kind":"finish","data":{"result":2}}"#.as_slice(),
            br#"{"kind":"wait","data":{"__system_finish__":[]}}"#,
            br#"{"kind":"finish","data":{"__system_finish__":true}}"#,
            br#"{"kind":"error","data":"drain failed"}"#,
        ] {
            assert!(!decoder.is_terminal(frame).unwrap());
        }
        let terminal = br#"{"kind":"finish","data":{"__system_finish__":[],"result":2}}"#;
        assert!(decoder.is_terminal(terminal).unwrap());
        assert!(decoder.is_terminal(terminal).is_err());
    }
    #[test]
    fn json_terminal_constraints_are_generic_and_absent_is_not_null() {
        let mut decoder = Decoder::new(Framing::Ndjson, Some("done".into()), 1024);
        decoder.terminal_json_pointer = Some("/status".into());
        decoder
            .terminal_json_equals
            .insert("/proof".into(), serde_json::Value::Null);
        decoder
            .terminal_json_equals
            .insert("/result".into(), serde_json::json!({"count":2,"ok":true}));
        assert!(!decoder
            .is_terminal(br#"{"status":"done","result":{"count":2,"ok":true}}"#)
            .unwrap());
        assert!(!decoder
            .is_terminal(br#"{"status":"done","proof":null,"result":{"count":1,"ok":true}}"#)
            .unwrap());
        assert!(decoder
            .is_terminal(br#"{"status":"done","proof":null,"result":{"count":2,"ok":true}}"#)
            .unwrap());
        // Plans omitting the additive field retain original string matching.
        let mut original = Decoder::new(Framing::Ndjson, Some("finish".into()), 1024);
        original.terminal_json_pointer = Some("/kind".into());
        assert!(original.is_terminal(br#"{"kind":"finish"}"#).unwrap());
    }
    #[test]
    fn sse_fragmentation_all_splits_preserves_shared_framing() {
        let wire = b": heartbeat\r\ndata: {\r\ndata: \"output_ids\":[1,2]}\r\n\r\ndata: [DONE]\n\n";
        for split in 0..=wire.len() {
            let mut decoder = Decoder::new(Framing::Sse, Some("[DONE]".into()), 1024);
            let mut events = decoder.feed(&wire[..split], false).unwrap();
            events.extend(decoder.feed(&wire[split..], false).unwrap());
            decoder.feed(&[], true).unwrap();
            assert_eq!(events.len(), 2);
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&events[0]).unwrap(),
                serde_json::json!({"output_ids":[1,2]})
            );
            assert!(!decoder.is_terminal(&events[0]).unwrap());
            assert!(decoder.is_terminal(&events[1]).unwrap());
        }
    }
    #[test]
    fn sse_fragmentation_heartbeat_and_multiline() {
        let mut d = Decoder::new(Framing::Sse, Some("[DONE]".into()), 1024);
        assert!(d
            .feed(b": ping\r\ndata: {\"x\":", false)
            .unwrap()
            .is_empty());
        let frames = d
            .feed(b"1}\r\ndata: more\r\n\r\ndata: [DONE]\n\n", true)
            .unwrap();
        assert_eq!(
            frames,
            vec![b"{\"x\":1}\nmore".to_vec(), b"[DONE]".to_vec()]
        );
        assert!(!d.is_terminal(&frames[0]).unwrap());
        assert!(d.is_terminal(&frames[1]).unwrap());
        assert!(d.is_terminal(b"late output").is_err());
    }
    #[test]
    fn truncated_and_oversized_frames_fail() {
        assert!(Decoder::new(Framing::Sse, None, 64)
            .feed(b"data: x\n", true)
            .is_err());
        assert!(Decoder::new(Framing::Ndjson, None, 3)
            .feed(b"long\n", false)
            .is_err());
        assert!(Decoder::new(Framing::Grpc, None, 8)
            .feed(&[0, 0, 0, 0, 9], false)
            .is_err());
        assert!(Decoder::new(Framing::Grpc, None, 8)
            .feed(&[0, 0, 0, 0, 2, 1], true)
            .is_err());
    }
    #[test]
    fn grpc_terminal_may_also_carry_the_request_id() {
        let mut d = Decoder::new(Framing::Grpc, Some("finish".into()), 1024);
        assert!(d.is_terminal(b"\x12\x03\x1a\x01x\x0a\x06finish").unwrap());
        assert!(protobuf_bytes_field(b"\x0a\x80", 1).is_err());
        assert!(protobuf_bytes_field(b"\x00", 1).is_err());
    }
    #[test]
    fn empty_output_json_pointers_detects_reasoning_only_stream() {
        let spec = Request {
            id: "r0".into(),
            url: "http://127.0.0.1:8181/v1/chat/completions".into(),
            method: "POST".into(),
            headers: BTreeMap::new(),
            body_file: String::new(),
            send_time_unix_ms_offsets: vec![],
            send_time_unix_ns_json_pointers: vec![],
            framing: Framing::Sse,
            terminal: Some("[DONE]".into()),
            terminal_json_pointer: None,
            terminal_json_equals: BTreeMap::new(),
            expected_frames: Default::default(),
            terminal_alternatives: vec![],
            output_json_pointers: vec![
                "/choices/0/delta/content".into(),
                "/choices/0/delta/reasoning_content".into(),
            ],
            empty_output_json_pointers: vec!["/choices/0/delta/content".into()],
            disconnect_after_output: false,
            output_contract: None,
            response_bindings: vec![],
            retry_body_files: vec![],
            empty_output_retry_body_files: vec![],
            repeat_suffix_json_pointers: vec![],
            body: Bytes::new(),
            retry_bodies: vec![],
            empty_output_retry_bodies: vec![],
        };
        let events = vec![
            Event {
                observed_ns: 1,
                data: br#"{"choices":[{"delta":{"reasoning_content":"thinking"}}]}"#.to_vec(),
            },
            Event {
                observed_ns: 2,
                data: b"[DONE]".to_vec(),
            },
        ];
        assert!(has_nonempty_json_output(&spec, &events, &spec.output_json_pointers, true).unwrap());
        assert!(!has_nonempty_json_output(&spec, &events, &spec.empty_output_json_pointers, false).unwrap());
    }
    #[test]
    fn reasoning_only_stream_does_not_overwrite_error_when_stopped_before_retry() {
        let mut row = Record {
            id: "r-stop".into(),
            template_id: None,
            pass_index: None,
            sequence_index: None,
            lane: 0,
            start_ns: 0,
            headers_ns: Some(1),
            terminal_ns: Some(2),
            drained_ns: 2,
            status: 200,
            response_headers: BTreeMap::new(),
            protocol_metadata: BTreeMap::new(),
            error: None,
            events: vec![
                Event {
                    observed_ns: 1,
                    data: br#"{"choices":[{"delta":{"reasoning_content":"step"}}]}"#.to_vec(),
                },
                Event {
                    observed_ns: 2,
                    data: b"[DONE]".to_vec(),
                },
            ],
            attempts: vec![],
        };
        let spec = Request {
            id: "r-stop".into(),
            url: "http://127.0.0.1:8181/v1/chat/completions".into(),
            method: "POST".into(),
            headers: BTreeMap::new(),
            body_file: String::new(),
            send_time_unix_ms_offsets: vec![],
            send_time_unix_ns_json_pointers: vec![],
            framing: Framing::Sse,
            terminal: Some("[DONE]".into()),
            terminal_json_pointer: None,
            terminal_json_equals: BTreeMap::new(),
            expected_frames: Default::default(),
            terminal_alternatives: vec![],
            output_json_pointers: vec![
                "/choices/0/delta/content".into(),
                "/choices/0/delta/reasoning_content".into(),
            ],
            empty_output_json_pointers: vec!["/choices/0/delta/content".into()],
            disconnect_after_output: false,
            output_contract: None,
            response_bindings: vec![],
            retry_body_files: vec![],
            empty_output_retry_body_files: vec![],
            repeat_suffix_json_pointers: vec![],
            body: Bytes::new(),
            retry_bodies: vec![Bytes::from_static(b"{}")],
            empty_output_retry_bodies: vec![Bytes::from_static(b"{}")],
        };
        assert!(!should_retry_attempt(&spec, &mut row, true, false));
        assert!(row.error.is_none(), "stop must preserve reasoning-only ok=True");
        assert!(!should_retry_attempt(&spec, &mut row, false, true));
        assert!(row.error.is_none(), "deadline must preserve reasoning-only ok=True");
        assert!(should_retry_attempt(&spec, &mut row, false, false));
        assert_eq!(row.error.as_deref(), Some("no generated text received"));
    }

    #[test]
    fn min_duration_and_repeat_suffix_plan_validation() {
        let directory = std::env::temp_dir()
            .join(format!("omni-sustained-plan-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("body.json"), r#"{"session_id":"s-0","x":1}"#).unwrap();
        let path = directory.join("plan.json");
        let mut plan = serde_json::json!({
            "version": 1,
            "concurrency": 2,
            "warmup_concurrency": 1,
            "timeout_s": 5.0,
            "min_duration_s": 0.2,
            "requests": [{
                "id": "requests-0",
                "url": "http://127.0.0.1:1/v1/chat/completions",
                "body_file": "body.json",
                "framing": "json",
                "repeat_suffix_json_pointers": ["/session_id"]
            }]
        });
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        let parsed = Plan::read(&path).unwrap();
        assert_eq!(parsed.min_duration_s, Some(0.2));
        let pass0 = instantiate_pass_spec(&parsed.requests[0], 0, "requests-0".into()).unwrap();
        assert_eq!(pass0.body, parsed.requests[0].body);
        let pass2 = instantiate_pass_spec(&parsed.requests[0], 2, "requests-2".into()).unwrap();
        let body_json: serde_json::Value = serde_json::from_slice(&pass2.body).unwrap();
        assert_eq!(body_json["session_id"], "s-0-p2");

        // Non-string pointer must fail closed
        plan["requests"][0]["repeat_suffix_json_pointers"] = serde_json::json!(["/x"]);
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(Plan::read(&path).is_err());

        // Non-positive min_duration_s must fail closed
        plan["requests"][0]["repeat_suffix_json_pointers"] = serde_json::json!(["/session_id"]);
        plan["min_duration_s"] = serde_json::json!(0.0);
        std::fs::write(&path, serde_json::to_vec(&plan).unwrap()).unwrap();
        assert!(Plan::read(&path).is_err());
        std::fs::remove_dir_all(directory).unwrap();
    }

    #[tokio::test]
    async fn sustained_closed_loop_cycles_passes_with_dense_ids_and_suffixed_sessions() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let seen_sessions = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let seen_clone = seen_sessions.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else {
                    break;
                };
                let seen = seen_clone.clone();
                tokio::spawn(async move {
                    let mut buf = vec![0u8; 8192];
                    loop {
                        let Ok(n) = socket.read(&mut buf).await else {
                            break;
                        };
                        if n == 0 {
                            break;
                        }
                        let req = String::from_utf8_lossy(&buf[..n]);
                        if let Some(idx) = req.find("\r\n\r\n") {
                            let body = &req[idx + 4..];
                            if let Ok(val) = serde_json::from_str::<serde_json::Value>(body) {
                                if let Some(sid) = val["session_id"].as_str() {
                                    seen.lock().unwrap().push(sid.to_owned());
                                }
                            }
                        }
                        tokio::time::sleep(Duration::from_millis(15)).await;
                        let payload = r#"{"text":"ok"}"#;
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{}",
                            payload.len(),
                            payload
                        );
                        if socket.write_all(resp.as_bytes()).await.is_err() {
                            break;
                        }
                    }
                });
            }
        });
        let directory = std::env::temp_dir()
            .join(format!("omni-sustained-loop-{}", std::process::id()));
        std::fs::create_dir_all(&directory).unwrap();
        std::fs::write(directory.join("b0.json"), r#"{"session_id":"s0"}"#).unwrap();
        std::fs::write(directory.join("b1.json"), r#"{"session_id":"s1"}"#).unwrap();
        let path = directory.join("plan.json");
        let plan_json = serde_json::json!({
            "version": 1,
            "concurrency": 2,
            "warmup_concurrency": 1,
            "timeout_s": 5.0,
            "min_duration_s": 0.15,
            "requests": [
                {
                    "id": "requests-0",
                    "url": format!("http://{address}/v1/audio/transcriptions"),
                    "body_file": "b0.json",
                    "framing": "json",
                    "repeat_suffix_json_pointers": ["/session_id"]
                },
                {
                    "id": "requests-1",
                    "url": format!("http://{address}/v1/audio/transcriptions"),
                    "body_file": "b1.json",
                    "framing": "json",
                    "repeat_suffix_json_pointers": ["/session_id"]
                }
            ]
        });
        std::fs::write(&path, serde_json::to_vec(&plan_json).unwrap()).unwrap();
        let plan = Plan::read(&path).unwrap();
        let (_stop_tx, stop_rx) = tokio::sync::watch::channel(false);
        let report = run_with_cancellation(plan, stop_rx, Arc::new(AtomicBool::new(false)))
            .await
            .unwrap();
        server.abort();
        assert!(report.passed, "errors={:?}", report.errors);
        assert_eq!(report.arrival_schedule, "sustained-closed-loop-v1");
        assert!(report.requests.len() > 2);
        let wall_s = (report.measured_drained_ns - report.measured_started_ns) as f64 / 1e9;
        assert!(wall_s >= 0.15, "wall_s={wall_s}");
        let mut ordinals: Vec<usize> = report
            .requests
            .iter()
            .map(|r| r.id.strip_prefix("requests-").unwrap().parse::<usize>().unwrap())
            .collect();
        ordinals.sort_unstable();
        assert_eq!(ordinals, (0..report.requests.len()).collect::<Vec<_>>());
        assert!(report.requests.iter().all(|r| r.template_id.is_some() && r.pass_index.is_some()));
        assert!(report.requests.iter().any(|r| r.pass_index.unwrap() >= 1));
        let sessions = seen_sessions.lock().unwrap();
        assert!(sessions.iter().any(|s| s == "s0" || s == "s1"));
        assert!(sessions.iter().any(|s| s.ends_with("-p1")));
        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[cfg(feature = "live-python")]
pub mod live;

impl Plan {
    /// Attach a native presentation observer before starting the batch owner.
    pub fn set_event_output(&mut self, observer: event_output::Observer) {
        self.event_output = Some(observer);
    }
}
