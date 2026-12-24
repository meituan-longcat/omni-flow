//! Example protocol adapter for dual-role playback rollback.
use omni_flow_control::{
    extensions::{Implementation, Registry, Transform},
    Error, Result,
};
use serde_json::{json, Value};
use std::sync::{Arc, Mutex};
fn invalid(s: &str) -> Error {
    Error::Protocol(s.into())
}
fn integer(v: &Value) -> Result<i64> {
    v.as_i64()
        .ok_or_else(|| invalid("playback step must be int64"))
}
struct Ledger(Mutex<Value>);
impl Transform for Ledger {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> Result<Value> {
        let mut guard = self
            .0
            .lock()
            .map_err(|_| invalid("playback state poisoned"))?;
        let s = &mut *guard;
        match v["op"].as_str().unwrap_or("") {
            "get" => {
                let key = v["field"]
                    .as_str()
                    .ok_or_else(|| invalid("playback field required"))?;
                let fallback = |keys: &[&str]| {
                    keys.iter()
                        .find_map(|k| s.get(*k).filter(|v| !v.is_null()).cloned())
                        .unwrap_or(Value::Null)
                };
                Ok(match key {
                    "rollback_thinker_step" => {
                        fallback(&["played_thinker_step", "user_step", "base_thinker_step"])
                    }
                    "rollback_talker_step" => fallback(&["played_talker_step", "base_talker_step"]),
                    "final_thinker_step" => {
                        fallback(&["candidate_thinker_step", "base_thinker_step"])
                    }
                    "final_talker_step" => fallback(&["candidate_talker_step", "base_talker_step"]),
                    _ => s
                        .get(key)
                        .cloned()
                        .ok_or_else(|| invalid("unknown playback field"))?,
                })
            }
            "set" => {
                let key = v["field"].as_str().unwrap_or("");
                if !["done", "cancelled"].contains(&key) || !v["value"].is_boolean() {
                    return Err(invalid("unsupported playback mutation"));
                }
                s[key] = v["value"].clone();
                Ok(Value::Null)
            }
            "thinker" => {
                let steps = v["steps"]
                    .as_array()
                    .ok_or_else(|| invalid("thinker steps must be an array"))?;
                let tokens = v["tokens"]
                    .as_array()
                    .ok_or_else(|| invalid("thinker tokens must be an array"))?;
                let steps = steps.iter().map(integer).collect::<Result<Vec<_>>>()?;
                if let Some(last) = steps.last() {
                    s["candidate_thinker_step"] = json!(last);
                }
                if !tokens.is_empty() && !steps.is_empty() && s["user_step"].is_null() {
                    s["user_step"] = json!(steps[0]
                        .checked_sub(1)
                        .ok_or_else(|| invalid("step overflow"))?);
                }
                Ok(Value::Null)
            }
            "audio" | "ack" => {
                let playback = integer(&v["playback_step"])?;
                let thinker = integer(&v["thinker_step"])?;
                let talker = integer(&v["talker_step"])?;
                if v["op"] == "ack" {
                    if playback < integer(&s["played_playback_step"])? {
                        return Err(invalid("playback.ack cannot move backwards"));
                    }
                    if playback > integer(&s["latest_playback_step"])? {
                        return Err(invalid("playback.ack is ahead of generated audio"));
                    }
                    s["played_playback_step"] = json!(playback);
                    s["played_thinker_step"] = json!(thinker);
                    s["played_talker_step"] = json!(talker);
                } else {
                    s["latest_playback_step"] =
                        json!(playback.max(integer(&s["latest_playback_step"])?));
                    s["candidate_thinker_step"] = json!(thinker);
                    s["candidate_talker_step"] = json!(talker);
                }
                Ok(Value::Null)
            }
            _ => Err(invalid("unknown playback operation")),
        }
    }
}
pub fn register(r: &Registry) -> Result<()> {
    r.register("minicpmo.playback",Arc::new(|v|{
 let thinker=integer(&v["base_thinker_step"])?;let talker=integer(&v["base_talker_step"])?;let id=v["generation_id"].as_str().ok_or_else(||invalid("generation id required"))?;
 let state=json!({"generation_id":id,"base_thinker_step":thinker,"base_talker_step":talker,"user_step":null,"candidate_thinker_step":null,"candidate_talker_step":null,"latest_playback_step":-1,"played_playback_step":-1,"played_thinker_step":null,"played_talker_step":null,"done":false,"cancelled":false});
 Ok(Implementation::Transform(Arc::new(Ledger(Mutex::new(state)))))
}))
}
