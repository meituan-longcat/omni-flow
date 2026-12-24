//! Per-invocation image response policy. No graph, lease, ACK or cancellation owner.
use omni_flow_control::{extensions::Transform, Error, Result};
use serde_json::{json, Map, Value};
use std::sync::Mutex;

#[derive(Default)]
struct State {
    fields: Map<String, Value>,
    image: Option<String>,
    failure: Option<String>,
    system_finished: bool,
    terminal_sent: bool,
    closed: bool,
}
pub struct ImageOutput {
    task: String,
    phase: Option<String>,
    graph: String,
    state: Mutex<State>,
}
impl ImageOutput {
    pub fn new(config: Value) -> Result<Self> {
        let task = config
            .get("task")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Protocol("image output requires task".into()))?
            .to_owned();
        let graph = config
            .get("graph")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Protocol("image output requires graph".into()))?
            .to_owned();
        let phase = config
            .get("phase")
            .filter(|v| !v.is_null())
            .map(|v| {
                v.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| Error::Protocol("phase must be a string".into()))
            })
            .transpose()?;
        Ok(Self {
            task,
            graph,
            phase,
            state: Mutex::new(State::default()),
        })
    }
    fn frame(&self, kind: &str, data: Value) -> Value {
        let mut frame = json!({"kind":kind,"task":self.task,"data":data});
        if let Some(phase) = &self.phase {
            frame["phase"] = json!(phase);
        }
        frame
    }
}
impl Transform for ImageOutput {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> Result<Value> {
        let mut state = self
            .state
            .lock()
            .map_err(|_| Error::Runtime("image output lock poisoned".into()))?;
        let mut frames = Vec::new();
        let op = value.get("op").and_then(Value::as_str).unwrap_or("result");
        if !matches!(op, "result" | "abort" | "status") {
            return Err(Error::Protocol("invalid image output operation".into()));
        }
        if !state.closed && op != "status" {
            let failure = if op == "abort" {
                Some("cancelled".to_owned())
            } else {
                value.get("error").filter(|v| !v.is_null()).map(|v| {
                    v.as_str()
                        .filter(|s| !s.is_empty())
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("{} graph execution failed", self.graph))
                })
            };
            if let Some(failure) = failure {
                frames.push(self.frame("error", json!(failure)));
                state.failure = Some(failure);
                state.closed = true;
                state.fields.clear();
                state.image = None;
            } else {
                let wait = value
                    .get("wait")
                    .and_then(Value::as_object)
                    .filter(|v| !v.is_empty());
                let payload = wait.or_else(|| value.get("finish").and_then(Value::as_object));
                let mut chunk = Map::new();
                if let Some(payload) = payload {
                    if let Some(summary) = payload
                        .get("latents_summary")
                        .filter(|v| !v.is_null() && v.as_str() != Some(""))
                    {
                        let decoded = summary
                            .as_str()
                            .and_then(|s| serde_json::from_str::<Value>(s).ok())
                            .unwrap_or_else(|| summary.clone());
                        chunk.insert("latents_summary".into(), decoded);
                    }
                    if let Some(image) = payload
                        .get("image_b64")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        state.image = Some(image.to_owned());
                        chunk.insert("image_path".into(), json!(image));
                    }
                }
                state.fields.extend(chunk.clone());
                if wait.is_some() && !chunk.is_empty() {
                    frames.push(self.frame("wait", json!(chunk)));
                }
                if value.get("system_finish").and_then(Value::as_bool) == Some(true) {
                    state.system_finished = true;
                    state.closed = true;
                    if state.image.is_some() {
                        frames.push(self.frame("finish", json!(std::mem::take(&mut state.fields))));
                        state.terminal_sent = true;
                    } else {
                        state.fields.clear();
                    }
                }
            }
        }
        Ok(
            json!({"frames":frames,"continue":!state.closed,"image_path":state.image,
            "system_finished":state.system_finished,"terminal_sent":state.terminal_sent,"failure":state.failure}),
        )
    }
}
