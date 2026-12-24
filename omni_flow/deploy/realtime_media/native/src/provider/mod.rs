//! Original realtime compute-instance owner, now using native-only providers.
//! Inference runs on the shared CPU lane; the versioned service owns FIFO and
//! physical receipts, not its observing future or a Python worker.
mod ffi;
use omni_native_runtime::{
    bindings::business::NativeAffinity,
    io::receipt::Receipt,
    service_abi::{ExecutionContract, NativeService, Service, ServiceFuture},
    task,
};
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    fmt,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    Load,
    Runtime,
    Invalid,
    Assertion,
    Unknown,
}
#[derive(Clone, Debug)]
pub struct Failure {
    kind: Kind,
    message: String,
    physical_confirmed: bool,
}
impl Failure {
    fn new(kind: Kind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            physical_confirmed: true,
        }
    }
    fn invalid(message: impl Into<String>) -> Self {
        Self::new(Kind::Invalid, message)
    }
    fn unknown(message: impl Into<String>) -> Self {
        Self {
            kind: Kind::Unknown,
            message: message.into(),
            physical_confirmed: false,
        }
    }
    fn permits_fallback(&self) -> bool {
        self.physical_confirmed && matches!(self.kind, Kind::Load | Kind::Runtime)
    }
}
impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}
impl std::error::Error for Failure {}
#[derive(Clone)]
struct Outcome {
    result: Result<Value, Failure>,
    physical_confirmed: bool,
}
impl Outcome {
    fn from_result(result: Result<Value, Failure>) -> Self {
        let physical_confirmed = result
            .as_ref()
            .err()
            .is_none_or(|error| error.physical_confirmed);
        Self {
            result,
            physical_confirmed,
        }
    }
    fn unknown(message: impl Into<String>) -> Self {
        Self::from_result(Err(Failure::unknown(message)))
    }
    fn encode(&self) -> Vec<u8> {
        let value = match &self.result {
            Ok(value) => json!({"value": value}),
            Err(error) => json!({
                "error": error.message,
                "native_error": {
                    "kind": format!("{:?}", error.kind),
                    "physical_confirmed": self.physical_confirmed,
                },
            }),
        };
        serde_json::to_vec(&value).expect("native realtime DTO")
    }
}
#[derive(Clone, Copy, Debug)]
enum Provider {
    Silero,
    Ten,
    Auto,
}
impl Provider {
    fn parse(value: &Value) -> Result<Self, Failure> {
        match value.as_str() {
            Some("silero") => Ok(Self::Silero),
            Some("ten_vad" | "ten-vad") => Ok(Self::Ten),
            Some("auto") => Ok(Self::Auto),
            _ => Err(Failure::invalid(
                "native realtime provider must be silero, ten_vad or auto",
            )),
        }
    }
}
fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn threshold(value: &Value) -> Result<f64, Failure> {
    match value.get("threshold") {
        None => Ok(0.5),
        Some(Value::Number(v)) => v
            .as_f64()
            .ok_or_else(|| Failure::invalid("invalid VAD threshold")),
        Some(Value::String(v)) => v
            .parse()
            .map_err(|_| Failure::invalid("invalid VAD threshold")),
        Some(Value::Bool(v)) => Ok(if *v { 1. } else { 0. }),
        _ => Err(Failure::invalid("invalid VAD threshold")),
    }
}
struct Model {
    detector: Option<ffi::Detector>,
}
struct Admission {
    tail: Option<Receipt<Outcome>>,
    closing: bool,
    unknown: Option<Failure>,
}
struct Instance {
    affinity: NativeAffinity,
    admission: Mutex<Admission>,
    model: Mutex<Model>,
}
impl Instance {
    fn new() -> Result<Self, Failure> {
        Ok(Self {
            affinity: NativeAffinity::new().map_err(|error| Failure::new(Kind::Runtime, error))?,
            admission: Mutex::new(Admission {
                tail: None,
                closing: false,
                unknown: None,
            }),
            model: Mutex::new(Model { detector: None }),
        })
    }
}
struct State {
    instances: HashMap<String, Arc<Instance>>,
    closed: bool,
}
#[derive(Default)]
struct Metrics {
    calls: AtomicU64,
    input: AtomicU64,
    output: AtomicU64,
    accepted: AtomicU64,
    cpu_ns: AtomicU64,
    queue_ns: AtomicU64,
}
struct Owner {
    pid: u32,
    provider: Provider,
    assets: Arc<ffi::Assets>,
    state: Mutex<State>,
    // Explicit root of this SAME owner, only while original instances exist.
    // It is not a second session table; physical Unknown remains inspectable.
    retained: Mutex<Option<Arc<Owner>>>,
    metrics: Metrics,
}
impl Owner {
    fn check(&self) -> Result<(), Failure> {
        if self.pid != std::process::id() {
            Err(Failure::unknown(
                "realtime compute owner inherited across fork",
            ))
        } else {
            Ok(())
        }
    }
    fn release_if_empty(self: &Arc<Self>) {
        let retired = {
            let state = self.state.lock().unwrap();
            if state.instances.is_empty() {
                self.retained.lock().unwrap().take()
            } else {
                None
            }
        };
        drop(retired);
    }
    fn execute(
        &self,
        instance: &Instance,
        operation: &str,
        options: &Value,
        body: &[u8],
    ) -> Result<Value, Failure> {
        instance
            .affinity
            .check_current()
            .map_err(Failure::unknown)?;
        let mut model = instance
            .model
            .lock()
            .map_err(|_| Failure::unknown("native detector state poisoned"))?;
        match operation {
            "open" => {
                if model.detector.is_some() {
                    return Err(Failure::invalid("detector already initialized"));
                }
                if !options.is_object() {
                    return Err(Failure::invalid(
                        "VAD constructor options must be an object",
                    ));
                }
                let onnx = options.get("onnx").is_none_or(truthy);
                let silero = if onnx { 1 } else { 2 };
                let candidates = match self.provider {
                    Provider::Silero => vec![silero],
                    Provider::Ten => vec![3],
                    Provider::Auto => vec![3, silero],
                };
                let mut last = None;
                for (index, backend) in candidates.iter().enumerate() {
                    // The original Silero loader only reads `onnx`; threshold
                    // conversion belongs to TEN construction (the independent
                    // Segmenter validates its own threshold later).
                    let threshold = if *backend == 3 {
                        threshold(options)?
                    } else {
                        0.5
                    };
                    match self.assets.detector(*backend, threshold) {
                        Ok(detector) => {
                            let pending_failure = detector.open_failure.clone();
                            model.detector = Some(detector);
                            if let Some(error) = pending_failure {
                                return Err(error);
                            }
                            return Ok(
                                json!({"provider":if *backend==3{"ten_vad"}else{"silero"},"sample_rate":16000,"frame_samples":if *backend==3{256}else{512}}),
                            );
                        }
                        Err(error) if error.permits_fallback() && index + 1 < candidates.len() => {
                            last = Some(error)
                        }
                        Err(error) => return Err(error),
                    }
                }
                Err(last.unwrap_or_else(|| Failure::invalid("empty provider declaration")))
            }
            "probability" => model
                .detector
                .as_mut()
                .ok_or_else(|| Failure::invalid("compute initialization failed"))?
                .probability(body)
                .map(|value| json!(value)),
            "reset" => {
                model
                    .detector
                    .as_mut()
                    .ok_or_else(|| Failure::invalid("compute initialization failed"))?
                    .reset()?;
                Ok(Value::Null)
            }
            "close" => {
                if let Some(detector) = model.detector.as_mut() {
                    detector.close()?;
                }
                let closed = model.detector.take();
                drop(model);
                drop(closed);
                Ok(Value::Null)
            }
            _ => Err(Failure::invalid(format!(
                "unsupported realtime compute operation {operation:?}"
            ))),
        }
    }
    fn enqueue(
        self: &Arc<Self>,
        id: String,
        operation: String,
        options: Value,
        body: Vec<u8>,
        shutdown: bool,
    ) -> Result<Receipt<Outcome>, Failure> {
        self.check()?;
        let mut state = self.state.lock().unwrap();
        if state.closed && !shutdown {
            return Err(Failure::invalid("realtime compute service is closed"));
        }
        let opening = operation == "open";
        let closing = operation == "close";
        let instance = if opening {
            if state.instances.contains_key(&id) {
                return Err(Failure::invalid("compute owner already open"));
            }
            let instance = Arc::new(Instance::new()?);
            state.instances.insert(id.clone(), instance.clone());
            instance
        } else {
            match state.instances.get(&id).cloned() {
                Some(instance) => instance,
                None if closing => {
                    // Original close is idempotent for an already retired/never
                    // opened owner. Unknown instances are never removed here.
                    let (producer, pending) = omni_native_runtime::promise::promise();
                    producer.resolve(Outcome::from_result(Ok(Value::Null)));
                    return Ok(Receipt::new(pending));
                }
                None => return Err(Failure::invalid("compute owner is closed")),
            }
        };
        let mut admission = instance.admission.lock().unwrap();
        if let Some(error) = &admission.unknown {
            return Err(error.clone());
        }
        if admission.closing {
            if closing {
                return admission
                    .tail
                    .clone()
                    .ok_or_else(|| Failure::unknown("closing detector lost its physical receipt"));
            }
            return Err(Failure::invalid("compute owner is closing"));
        }
        let previous = admission.tail.clone();
        let owner = self.clone();
        let running = instance.clone();
        let key = id.clone();
        let pending = task::submit_owned(async move {
            // Submission can begin running before submit_owned returns. Join
            // the original short admission lock so FIFO/root/counters are
            // committed before any physical execution or completion.
            {
                let committed = running.admission.lock().unwrap();
                drop(committed);
            }
            if let Some(previous) = previous {
                match previous.observe(true).await {
                    Ok(Some(outcome)) if outcome.physical_confirmed => {}
                    _ => {
                        let failure = Failure::unknown(
                            "previous detector execution has no physical completion proof",
                        );
                        running
                            .admission
                            .lock()
                            .unwrap()
                            .unknown
                            .get_or_insert(failure.clone());
                        owner.metrics.accepted.fetch_sub(1, Ordering::Relaxed);
                        return Outcome::from_result(Err(failure));
                    }
                }
            }
            let worker_owner = owner.clone();
            let worker_instance = running.clone();
            let op = operation.clone();
            let queued = Instant::now();
            // This is the same shared SDK worker assignment for the lifetime
            // of this detector. Even a library with thread affinity is never
            // created, invoked or destroyed from a different worker.
            let work = running.affinity.run(async move {
                worker_owner.metrics.queue_ns.fetch_add(
                    queued.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    Ordering::Relaxed,
                );
                let start = Instant::now();
                let outcome = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker_owner.execute(&worker_instance, &op, &options, &body)
                })) {
                    Ok(value) => Outcome::from_result(value),
                    Err(_) => Outcome::unknown("native detector execution panicked"),
                };
                worker_owner.metrics.cpu_ns.fetch_add(
                    start.elapsed().as_nanos().min(u64::MAX as u128) as u64,
                    Ordering::Relaxed,
                );
                outcome
            });
            let outcome = match work {
                Ok(work) => match work.await {
                    Some(value) => value,
                    None => Outcome::unknown("native detector producer stopped after submission"),
                },
                Err(error) => Outcome::from_result(Err(Failure::new(Kind::Runtime, error))),
            };
            if !outcome.physical_confirmed {
                let failure =
                    outcome.result.as_ref().err().cloned().unwrap_or_else(|| {
                        Failure::unknown("detector outcome lacks physical proof")
                    });
                running
                    .admission
                    .lock()
                    .unwrap()
                    .unknown
                    .get_or_insert(failure);
            }
            if closing && outcome.physical_confirmed && outcome.result.is_err() {
                // No physical close was accepted (e.g. shared CPU admission
                // rejected). Keep the same instance and permit an explicit
                // subsequent close; no request/model state is replayed.
                running.admission.lock().unwrap().closing = false;
            }
            if closing && outcome.physical_confirmed && outcome.result.is_ok() {
                let removed = {
                    let mut state = owner.state.lock().unwrap();
                    if state
                        .instances
                        .get(&key)
                        .is_some_and(|current| Arc::ptr_eq(current, &running))
                    {
                        state.instances.remove(&key)
                    } else {
                        None
                    }
                };
                drop(removed);
                owner.release_if_empty();
            }
            owner.metrics.accepted.fetch_sub(1, Ordering::Relaxed);
            outcome
        });
        match pending {
            Ok(pending) => {
                // The same original state lock prevents retirement before this
                // atomic FIFO commit. Rejected submission never changes tail.
                let receipt = Receipt::new(pending);
                admission.tail = Some(receipt.clone());
                admission.closing = closing;
                self.metrics.accepted.fetch_add(1, Ordering::Relaxed);
                let mut root = self.retained.lock().unwrap();
                if root.is_none() {
                    *root = Some(self.clone());
                }
                Ok(receipt)
            }
            Err(error) => {
                drop(admission);
                if opening {
                    state.instances.remove(&id);
                }
                Err(Failure::new(Kind::Runtime, error))
            }
        }
    }
    fn shutdown(self: &Arc<Self>) {
        if self.check().is_err() {
            return;
        }
        let ids = {
            let mut state = self.state.lock().unwrap();
            state.closed = true;
            state.instances.keys().cloned().collect::<Vec<_>>()
        };
        for id in ids {
            if let Err(error) = self.enqueue(id.clone(), "close".into(), Value::Null, vec![], true)
            {
                eprintln!("native realtime owner {id} remains undrained: {error}");
            }
        }
        self.release_if_empty();
    }
}
pub struct ComputeService {
    owner: Arc<Owner>,
    playback: Option<Arc<NativeService>>,
}
struct Frame {
    id: String,
    operation: String,
    options: Value,
    body: Vec<u8>,
}
fn decode(mut frame: Vec<u8>) -> Result<Frame, Failure> {
    let header = frame
        .get(..4)
        .ok_or_else(|| Failure::invalid("missing compute header"))?;
    let size = u32::from_le_bytes(header.try_into().unwrap()) as usize;
    let end = 4usize
        .checked_add(size)
        .filter(|end| *end <= frame.len())
        .ok_or_else(|| Failure::invalid("invalid compute header length"))?;
    let value: Value = serde_json::from_slice(&frame[4..end])
        .map_err(|error| Failure::invalid(error.to_string()))?;
    let id = value["owner"]
        .as_str()
        .filter(|value| !value.is_empty())
        .ok_or_else(|| Failure::invalid("compute owner required"))?
        .to_owned();
    let operation = value["operation"]
        .as_str()
        .ok_or_else(|| Failure::invalid("compute operation required"))?
        .to_owned();
    let body = frame.split_off(end);
    Ok(Frame {
        id,
        operation,
        options: value["options"].clone(),
        body,
    })
}
impl ComputeService {
    /// Startup-only loading of an explicit deployed capability component. This
    /// can fail for a missing SDK/artifact; no Python factory is retained.
    pub fn new(
        configuration: Value,
        playback: Option<Arc<NativeService>>,
    ) -> Result<Arc<Self>, Failure> {
        if let Some(service) = &playback {
            service
                .execution_contract()
                .require_native_framework("Entry realtime playback", false)
                .map_err(Failure::invalid)?;
        }
        let provider = Provider::parse(&configuration["provider"])?;
        if matches!(provider, Provider::Ten)
            && configuration["ten_vad_library"]
                .as_str()
                .is_none_or(str::is_empty)
        {
            return Err(Failure::new(
                Kind::Load,
                "explicit TEN provider requires its native library",
            ));
        }
        let assets = ffi::Assets::new(&configuration)?;
        // Startup-only CPython worker attachment is an explicit compiled
        // capability. No request-time path initializes a Python callback.
        NativeAffinity::initialize().map_err(|error| Failure::new(Kind::Runtime, error))?;
        Ok(Arc::new(Self {
            owner: Arc::new(Owner {
                pid: std::process::id(),
                provider,
                assets,
                state: Mutex::new(State {
                    instances: HashMap::new(),
                    closed: false,
                }),
                retained: Mutex::new(None),
                metrics: Metrics::default(),
            }),
            playback,
        }))
    }
    pub fn statistics(&self) -> Result<Value, Failure> {
        self.owner.check()?;
        let m = &self.owner.metrics;
        let (active, unconfirmed) = {
            let state = self.owner.state.lock().unwrap();
            let unconfirmed = state
                .instances
                .iter()
                .filter_map(|(id, instance)| {
                    let admission = instance.admission.lock().unwrap();
                    admission.unknown.as_ref().map(|error| {
                        json!({
                            "owner": id,
                            "closing": admission.closing,
                            "diagnostic": error.message,
                            "physical_confirmed": false,
                        })
                    })
                })
                .collect::<Vec<_>>();
            (state.instances.len(), unconfirmed)
        };
        Ok(json!({
            "native_calls": m.calls.load(Ordering::Relaxed),
            "python_calls": 0,
            "input_bytes": m.input.load(Ordering::Relaxed),
            "output_bytes": m.output.load(Ordering::Relaxed),
            "worker_queue_ns": m.queue_ns.load(Ordering::Relaxed),
            "gil_wait_ns": 0,
            "python_body_ns": 0,
            "native_cpu_ns": m.cpu_ns.load(Ordering::Relaxed),
            "accepted_executions": m.accepted.load(Ordering::Relaxed),
            "active_instances": active,
            "unconfirmed_instances": unconfirmed,
            "native_build": self.owner.assets.description(),
        }))
    }
}
impl Service for ComputeService {
    fn execution_contract(&self) -> ExecutionContract {
        ExecutionContract::NATIVE.union(
            self.playback
                .as_ref()
                .map(|p| p.execution_contract())
                .unwrap_or(ExecutionContract::NATIVE),
        )
    }
    fn call(&self, bytes: Vec<u8>) -> ServiceFuture {
        let owner = self.owner.clone();
        owner.metrics.calls.fetch_add(1, Ordering::Relaxed);
        owner
            .metrics
            .input
            .fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let request = owner.check().and_then(|_| decode(bytes));
        if let Ok(frame) = &request {
            if frame.operation.starts_with("playback_") {
                let service = self.playback.clone();
                let mut options = frame.options.as_object().cloned().unwrap_or_default();
                options.insert("operation".into(), json!(frame.operation));
                return Box::pin(async move {
                    match service {
                        Some(service) => {
                            match service.call(&serde_json::to_vec(&options).unwrap()).await {
                                Some(Ok(value)) => value,
                                Some(Err(error)) => {
                                    Outcome::from_result(Err(Failure::new(Kind::Runtime, error)))
                                        .encode()
                                }
                                None => Outcome::unknown("playback service stopped").encode(),
                            }
                        }
                        None => {
                            Outcome::from_result(Err(Failure::invalid("playback service required")))
                                .encode()
                        }
                    }
                });
            }
        }
        let accepted = request.and_then(|frame| {
            owner.enqueue(frame.id, frame.operation, frame.options, frame.body, false)
        });
        Box::pin(async move {
            let outcome = match accepted {
                Ok(receipt) => match receipt.observe(true).await {
                    Ok(Some(value)) => value,
                    _ => Outcome::unknown("native detector observation lost"),
                },
                Err(error) => Outcome::from_result(Err(error)),
            };
            let bytes = outcome.encode();
            owner
                .metrics
                .output
                .fetch_add(bytes.len() as u64, Ordering::Relaxed);
            bytes
        })
    }
}
impl Drop for ComputeService {
    fn drop(&mut self) {
        self.owner.shutdown();
    }
}
#[cfg(test)]
mod tests;
