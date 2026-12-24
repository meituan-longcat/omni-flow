//! Bounded operator-profiler lifecycle on one lazy native owner thread.
use serde_json::{json, Value};
use std::collections::{HashSet, VecDeque};
use std::sync::{mpsc, Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_RETIRED_SESSIONS: usize = crate::hyperparams::observability::PROFILER_MAX_RETIRED_SESSIONS;

#[derive(Clone, Copy, Debug, Default)]
pub struct ProfileOptions {
    pub with_stack: bool,
    pub record_shapes: bool,
    pub profile_memory: bool,
}

pub trait ProfileInstance: Send {
    fn start(&mut self) -> Result<(), String>;
    fn stop(&mut self) -> Result<(), String>;
    fn export(&mut self, path: &str) -> Result<(), String>;
    fn boundary_handle(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        None
    }
}
pub trait ProfileAdapter: Send + Sync + 'static {
    fn cuda_available(&self) -> Result<bool, String>;
    fn npu_available(&self) -> Result<bool, String> {
        Ok(false)
    }
    fn prepare(&self, activities: &[String]) -> Result<Box<dyn ProfileInstance>, String>;
    fn prepare_with_options(
        &self,
        activities: &[String],
        _options: &ProfileOptions,
    ) -> Result<Box<dyn ProfileInstance>, String> {
        self.prepare(activities)
    }
}

#[derive(Default)]
struct RetiredSessions {
    set: HashSet<String>,
    order: VecDeque<String>,
}
impl RetiredSessions {
    fn contains(&self, session: &str) -> bool {
        self.set.contains(session)
    }
    fn insert(&mut self, session: String) {
        if self.set.insert(session.clone()) {
            self.order.push_back(session);
            while self.order.len() > MAX_RETIRED_SESSIONS {
                if let Some(evicted) = self.order.pop_front() {
                    self.set.remove(&evicted);
                }
            }
        }
    }
}
pub fn valid_session(session: &str) -> bool {
    !session.is_empty()
        && session.len() <= 100
        && session
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'-'))
}
fn error(message: impl Into<String>) -> Value {
    json!({"success":false,"error":message.into()})
}
pub struct ProfilerState {
    adapter: Arc<dyn ProfileAdapter>,
    profile: Option<Box<dyn ProfileInstance>>,
    session: Option<String>,
    result: Value,
    retired: RetiredSessions,
    deadline: Option<Instant>,
    role: String,
}
impl ProfilerState {
    pub fn new(adapter: Arc<dyn ProfileAdapter>) -> Self {
        Self {
            adapter,
            profile: None,
            session: None,
            result: json!({"success":true,"running":false}),
            retired: RetiredSessions::default(),
            deadline: None,
            role: String::new(),
        }
    }
    pub fn control(&mut self, body: &Value, role: &str) -> Value {
        let action = body.get("action").and_then(Value::as_str).unwrap_or("");
        if action == "status" {
            return self.result.clone();
        }
        let Some(session) = body
            .get("session")
            .and_then(Value::as_str)
            .filter(|s| valid_session(s))
        else {
            return error("invalid profiler session");
        };
        if action == "stop" {
            if self.session.as_deref() != Some(session) {
                self.retired.insert(session.into());
                return json!({"success":true,"running":false,"session":session,"status":"not_started"});
            }
            let Some(profile) = self.profile.as_mut() else {
                return self.result.clone();
            };
            if let Err(e) = profile.stop() {
                self.result["success"] = json!(false);
                self.result["running"] = json!(true);
                self.result["error"] = json!(e);
                return self.result.clone();
            }
            let mut profile = self.profile.take().unwrap();
            self.deadline = None;
            self.retired.insert(session.into());
            self.result["success"] = json!(true);
            self.result["running"] = json!(false);
            self.result.as_object_mut().unwrap().remove("error");
            if let Err(e) = profile.export(self.result["path"].as_str().unwrap()) {
                self.result["success"] = json!(false);
                self.result["error"] = json!(e);
            }
            return self.result.clone();
        }
        if action != "start" {
            return error("action must be start, stop or status");
        }
        if self.profile.is_some() {
            return if self.session.as_deref() == Some(session) {
                self.result.clone()
            } else {
                error("another profiler session is running")
            };
        }
        if self.retired.contains(session) {
            return error("retired session");
        }
        let duration = body
            .get("duration_s")
            .and_then(Value::as_f64)
            .unwrap_or_else(|| {
                if body.get("duration_s").is_none() {
                    10.0
                } else {
                    f64::NAN
                }
            });
        if !(duration > 0.0 && duration <= 120.0) {
            return error("duration_s must be > 0 and <= 120");
        }
        let default_activities = json!(["CPU", "GPU"]);
        let Some(activities) = body
            .get("activities")
            .unwrap_or(&default_activities)
            .as_array()
            .filter(|a| !a.is_empty() && a.iter().all(|v| v == "CPU" || v == "GPU" || v == "NPU"))
        else {
            return error("activities must contain CPU, GPU, and/or NPU");
        };
        let cuda = match if activities.iter().any(|v| v == "GPU") {
            self.adapter.cuda_available()
        } else {
            Ok(false)
        } {
            Ok(v) => v,
            Err(e) => return error(e),
        };
        let npu = match if activities.iter().any(|v| v == "NPU") {
            self.adapter.npu_available()
        } else {
            Ok(false)
        } {
            Ok(v) => v,
            Err(e) => return error(e),
        };
        let effective: Vec<_> = activities
            .iter()
            .filter(|v| (*v != "GPU" || cuda) && (*v != "NPU" || npu))
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        if effective.is_empty() {
            let msg = if activities.iter().any(|v| v == "NPU") && !activities.iter().any(|v| v == "GPU") {
                "NPU profiler is unavailable"
            } else {
                "CUDA is unavailable"
            };
            return error(msg);
        }
        let path = match output_path(body, session, role) {
            Ok(path) => path,
            Err(e) => return error(e),
        };
        let options = ProfileOptions {
            with_stack: body.get("with_stack").and_then(Value::as_bool).unwrap_or(false),
            record_shapes: body.get("record_shapes").and_then(Value::as_bool).unwrap_or(false),
            profile_memory: body.get("profile_memory").and_then(Value::as_bool).unwrap_or(false),
        };
        let profile = match self.adapter.prepare_with_options(&effective, &options) {
            Ok(profile) => profile,
            Err(e) => return error(e),
        };
        self.profile = Some(profile);
        self.session = Some(session.into());
        self.role = role.into();
        self.result = json!({"success":true,"running":true,"session":session,"path":path,"activities":effective,"all_threads":true});
        if let Err(e) = self.profile.as_mut().unwrap().start() {
            let cleanup = self.control(&json!({"action":"stop","session":session}), role);
            self.deadline = None;
            let mut result = cleanup.clone();
            result["success"] = json!(false);
            result["error"] = json!(e);
            result["cleanup"] = cleanup;
            return result;
        }
        self.deadline = Some(Instant::now() + Duration::from_secs_f64(duration));
        self.result.clone()
    }
}
fn safe(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-') {
                c
            } else {
                '_'
            }
        })
        .collect();
    while out.contains("..") {
        out = out.replace("..", "_");
    }
    out
}
fn output_path(body: &Value, session: &str, role: &str) -> Result<String, String> {
    let raw = match body.get("output_dir") {
        None | Some(Value::Null) | Some(Value::Bool(false)) => "/tmp/omni_flow_profiler",
        Some(Value::String(s)) if s.is_empty() => "/tmp/omni_flow_profiler",
        Some(Value::String(s)) => s,
        _ => return Err("output_dir must be a path string".into()),
    };
    let directory = super::validate_export_target(raw, "OMNI_FLOW_PROFILER_DIR", "omni_flow_profiler", None)?;
    std::fs::create_dir_all(&directory).map_err(|e| e.to_string())?;
    let host = std::fs::read_to_string("/proc/sys/kernel/hostname").unwrap_or_default();
    let safe_session = safe(session);
    let prefix = body
        .get("profile_prefix")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(safe);
    let stem = match prefix {
        Some(prefix) => format!("{prefix}-{safe_session}"),
        None => safe_session,
    };
    Ok(directory
        .join(format!(
            "{stem}-{}-{}-{}.trace.json",
            safe(host.trim()),
            std::process::id(),
            safe(role)
        ))
        .to_string_lossy()
        .into_owned())
}
enum Command {
    Control(Value, String, omni_native_runtime::promise::Resolver<Value>),
    Inspect(mpsc::SyncSender<Option<Arc<dyn std::any::Any + Send + Sync>>>),
    Seed(
        Box<dyn ProfileInstance>,
        Option<String>,
        Value,
        mpsc::SyncSender<()>,
    ),
    Shutdown,
}
struct Worker {
    tx: mpsc::Sender<Command>,
    join: JoinHandle<()>,
}
struct Life {
    adapter: Arc<dyn ProfileAdapter>,
    worker: Mutex<Option<Worker>>,
}
impl Drop for Life {
    fn drop(&mut self) {
        if let Some(worker) = self.worker.get_mut().unwrap().take() {
            let _ = worker.tx.send(Command::Shutdown);
            let _ = worker.join.join();
        }
    }
}
#[derive(Clone)]
pub struct ProcessProfiler {
    life: Arc<Life>,
}
impl ProcessProfiler {
    pub fn new(adapter: Arc<dyn ProfileAdapter>) -> Self {
        Self {
            life: Arc::new(Life {
                adapter,
                worker: Mutex::new(None),
            }),
        }
    }
    pub fn worker_started(&self) -> bool {
        self.life.worker.lock().unwrap().is_some()
    }
    pub fn close(&self) {
        let worker = self.life.worker.lock().unwrap().take();
        if let Some(worker) = worker {
            let _ = worker.tx.send(Command::Shutdown);
            let _ = worker.join.join();
        }
    }
    pub fn boundary_handle(&self) -> Option<Arc<dyn std::any::Any + Send + Sync>> {
        let tx = self.life.worker.lock().unwrap().as_ref()?.tx.clone();
        let (reply, wait) = mpsc::sync_channel(0);
        tx.send(Command::Inspect(reply)).ok()?;
        wait.recv().ok().flatten()
    }
    pub fn seed(&self, profile: Box<dyn ProfileInstance>, session: Option<String>, result: Value) {
        if !self.worker_started() {
            self.control(json!({"action":"__seed","session":"__seed"}), String::new());
        }
        let tx = self
            .life
            .worker
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .tx
            .clone();
        let (reply, wait) = mpsc::sync_channel(0);
        if tx
            .send(Command::Seed(profile, session, result, reply))
            .is_ok()
        {
            let _ = wait.recv();
        }
    }
    pub fn control(&self,body:Value,role:String)->Value {
        omni_native_runtime::task::block_on(self.control_async(body,role))
    }
    pub async fn control_async(&self, body: Value, role: String) -> Value {
        let tx = {
            let mut worker = self.life.worker.lock().unwrap();
            if worker.is_none() {
                if body.get("action") == Some(&json!("status")) {
                    return json!({"success":true,"running":false});
                }
                let (tx, rx) = mpsc::channel();
                let adapter = self.life.adapter.clone();
                let join = thread::Builder::new()
                    .name("omni-profiler".into())
                    .spawn(move || {
                        let mut state = ProfilerState::new(adapter);
                        loop {
                            let command = if let Some(deadline) = state.deadline {
                                match rx.recv_timeout(
                                    deadline.saturating_duration_since(Instant::now()),
                                ) {
                                    Ok(command) => command,
                                    Err(mpsc::RecvTimeoutError::Timeout) => {
                                        state.deadline = None;
                                        let session = state.session.clone().unwrap_or_default();
                                        let role = state.role.clone();
                                        state.control(
                                            &json!({"action":"stop","session":session}),
                                            &role,
                                        );
                                        continue;
                                    }
                                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                                }
                            } else {
                                match rx.recv() {
                                    Ok(command) => command,
                                    Err(_) => break,
                                }
                            };
                            match command {
                                Command::Inspect(reply) => {
                                    let _ = reply.send(
                                        state.profile.as_ref().and_then(|p| p.boundary_handle()),
                                    );
                                }
                                Command::Seed(profile, session, result, reply) => {
                                    state.profile = Some(profile);
                                    state.session = session;
                                    state.result = result;
                                    let _ = reply.send(());
                                }
                                Command::Control(body, role, reply) => {
                                    reply.resolve(state.control(&body, &role));
                                }
                                Command::Shutdown => {
                                    if state.profile.is_some() {
                                        let session = state.session.clone().unwrap_or_default();
                                        let role = state.role.clone();
                                        state.control(
                                            &json!({"action":"stop","session":session}),
                                            &role,
                                        );
                                    }
                                    break;
                                }
                            }
                        }
                    })
                    .expect("profiler owner worker");
                *worker = Some(Worker { tx, join });
            }
            worker.as_ref().unwrap().tx.clone()
        };
        let (reply, wait) = omni_native_runtime::promise::promise();
        if tx.send(Command::Control(body, role, reply)).is_err() {
            return error("profiler owner stopped");
        }
        wait.await.unwrap_or_else(||error("profiler owner stopped"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct DummyInstance;
    impl ProfileInstance for DummyInstance {
        fn start(&mut self) -> Result<(), String> { Ok(()) }
        fn stop(&mut self) -> Result<(), String> { Ok(()) }
        fn export(&mut self, _: &str) -> Result<(), String> { Ok(()) }
    }
    struct RecordingAdapter {
        saw_with_stack: Arc<AtomicBool>,
    }
    impl ProfileAdapter for RecordingAdapter {
        fn cuda_available(&self) -> Result<bool, String> { Ok(false) }
        fn prepare(&self, _: &[String]) -> Result<Box<dyn ProfileInstance>, String> {
            Ok(Box::new(DummyInstance))
        }
        fn prepare_with_options(
            &self,
            _: &[String],
            options: &ProfileOptions,
        ) -> Result<Box<dyn ProfileInstance>, String> {
            self.saw_with_stack.store(options.with_stack, Ordering::SeqCst);
            Ok(Box::new(DummyInstance))
        }
    }

    #[test]
    fn retired_sessions_evict_fifo_and_prefix_and_options_apply() {
        let saw_with_stack = Arc::new(AtomicBool::new(false));
        let mut state = ProfilerState::new(Arc::new(RecordingAdapter {
            saw_with_stack: saw_with_stack.clone(),
        }));
        for index in 0..(MAX_RETIRED_SESSIONS + 5) {
            let result = state.control(
                &json!({"action": "stop", "session": format!("retired-{index}")}),
                "worker",
            );
            assert_eq!(result["success"], true);
        }
        let started = state.control(
            &json!({
                "action": "start",
                "session": "fresh-after-cap",
                "activities": ["CPU"],
                "with_stack": true,
                "profile_prefix": "webui-custom",
            }),
            "worker",
        );
        assert_eq!(started["success"], true);
        assert!(saw_with_stack.load(Ordering::SeqCst));
        assert!(started["path"].as_str().unwrap().contains("webui-custom-fresh-after-cap-"));
        let stopped = state.control(
            &json!({"action": "stop", "session": "fresh-after-cap"}),
            "worker",
        );
        assert_eq!(stopped["success"], true);
    }

    #[test]
    fn npu_activity_is_accepted_and_filtered_by_adapter_availability() {
        let mut state = ProfilerState::new(Arc::new(RecordingAdapter {
            saw_with_stack: Arc::new(AtomicBool::new(false)),
        }));
        // RecordingAdapter defaults npu_available() -> false, so CPU+NPU degrades cleanly to CPU.
        let ok = state.control(
            &json!({"action": "start", "session": "npu-cpu", "activities": ["CPU", "NPU"]}),
            "worker",
        );
        assert_eq!(ok["success"], true);
        let _ = state.control(&json!({"action": "stop", "session": "npu-cpu"}), "worker");

        // NPU-only fails closed with clear NPU error when NPU profiler is unavailable.
        let err = state.control(
            &json!({"action": "start", "session": "npu-only", "activities": ["NPU"]}),
            "worker",
        );
        assert_eq!(err["success"], false);
        assert!(err["error"].as_str().unwrap().contains("NPU"));
    }

    #[test]
    fn profiler_output_dir_blocks_outside_roots_and_sanitizes_session() {
        let mut state = ProfilerState::new(Arc::new(RecordingAdapter {
            saw_with_stack: Arc::new(AtomicBool::new(false)),
        }));
        let denied = state.control(
            &json!({
                "action": "start",
                "session": "s1",
                "activities": ["CPU"],
                "output_dir": "/etc/evil_profiler_dir"
            }),
            "worker",
        );
        assert_eq!(denied["success"], false);
        let sanitized = state.control(
            &json!({
                "action": "start",
                "session": "..escape",
                "activities": ["CPU"],
            }),
            "worker",
        );
        assert_eq!(sanitized["success"], true);
        let trace_path = sanitized["path"].as_str().unwrap();
        assert!(!trace_path.contains(".."));
        let _ = state.control(&json!({"action": "stop", "session": "..escape"}), "worker");
    }
}
