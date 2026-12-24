//! Token/audio checkpoint authority for the declared Qwen input/output protocol.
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
        .ok_or_else(|| invalid("playback value must be int64"))
}
fn ints(v: &Value) -> Result<Vec<i64>> {
    v.as_array()
        .ok_or_else(|| invalid("playback timeline must be an array"))?
        .iter()
        .map(integer)
        .collect()
}
struct Ledger {
    state: Mutex<Value>,
}
fn n(v: &Value, k: &str) -> i64 {
    v[k].as_i64().unwrap()
}
fn user(s: &Value) -> i64 {
    s["user_step"]
        .as_i64()
        .map(|v| n(s, "base_step").max(v.saturating_sub(3)))
        .unwrap_or(n(s, "base_step"))
}
fn alignment(v: Value) -> Result<Value> {
    if v.as_str() == Some("") {
        return Ok(json!({}));
    }
    let v = if let Some(s) = v.as_str() {
        serde_json::from_str(s).map_err(|_| invalid("invalid decoder metadata JSON"))?
    } else {
        v
    };
    let rows = if let Value::Array(a) = v { a } else { vec![v] };
    let mut chosen = json!({});
    let mut best = None;
    for row in rows {
        if let Some(end) = row.get("text_token_end").filter(|v| !v.is_null()) {
            let end = integer(end)?;
            if best.is_none_or(|n| end > n) {
                best = Some(end);
                chosen = row;
            }
        }
    }
    Ok(chosen)
}
impl Transform for Ledger {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> Result<Value> {
        let mut lock = self
            .state
            .lock()
            .map_err(|_| invalid("playback state poisoned"))?;
        let s = &mut *lock;
        match v["op"].as_str().unwrap_or("") {
            "get" => {
                let key = v["field"]
                    .as_str()
                    .ok_or_else(|| invalid("field required"))?;
                Ok(match key {
                    "user_message_step" => json!(user(s)),
                    "rollback_step" => s["played_token_step"]
                        .as_i64()
                        .map(|i| json!(i))
                        .unwrap_or(json!(user(s))),
                    "still_playing" => json!(
                        !s["cancelled"].as_bool().unwrap()
                            && (!s["done"].as_bool().unwrap()
                                || n(s, "played_samples") < n(s, "generated_samples"))
                    ),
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
                let tokens = ints(&v["tokens"])?;
                let mut steps = ints(&v["steps"])?;
                if !tokens.is_empty() && steps.is_empty() {
                    return Err(invalid("Thinker output tokens are missing absolute steps"));
                }
                if let Some(last) = steps.last() {
                    s["candidate_step"] = json!(last);
                }
                if tokens.is_empty() {
                    return Ok(Value::Null);
                }
                if steps.len() != tokens.len() {
                    let end = *steps.last().unwrap();
                    let start = end
                        .checked_sub(tokens.len() as i64 - 1)
                        .ok_or_else(|| invalid("timeline overflow"))?;
                    steps = (start..=end).collect();
                }
                if s["user_step"].is_null() {
                    s["user_step"] = json!(steps[0]
                        .checked_sub(1)
                        .ok_or_else(|| invalid("timeline overflow"))?);
                }
                let mut previous = s["thinker_token_steps"]
                    .as_array()
                    .unwrap()
                    .last()
                    .and_then(Value::as_i64);
                for (id, step) in tokens.into_iter().zip(steps) {
                    if previous.is_some_and(|p| step <= p) {
                        continue;
                    }
                    s["thinker_token_steps"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(step));
                    s["thinker_token_ids"]
                        .as_array_mut()
                        .unwrap()
                        .push(json!(id));
                    previous = Some(step);
                }
                Ok(Value::Null)
            }
            "token" => {
                let step = integer(&v["step"])?;
                if step == n(s, "base_step") {
                    return Ok(s["base_token_id"].clone());
                }
                let index = s["thinker_token_steps"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .position(|v| v.as_i64() == Some(step));
                Ok(index
                    .map(|i| s["thinker_token_ids"][i].clone())
                    .unwrap_or(Value::Null))
            }
            "audio" => {
                let seq = integer(&v["audio_seq"])?;
                let samples = integer(&v["pcm_samples"])?;
                let rate = integer(&v["sample_rate"])?;
                if samples < 0 || rate <= 0 {
                    return Err(invalid("invalid PCM sample count or rate"));
                }
                let generated = n(s, "generated_samples")
                    .checked_add(samples)
                    .ok_or_else(|| invalid("sample counter overflow"))?;
                let align = alignment(v["decoder_metadata"].clone())?;
                let raw = align
                    .get("text_token_end")
                    .filter(|v| !v.is_null())
                    .map(integer)
                    .transpose()?
                    .unwrap_or(0);
                let lag = integer(&v["alignment_lag_tokens"])?;
                let count = raw
                    .saturating_sub(lag.max(0))
                    .max(0)
                    .min(s["thinker_token_steps"].as_array().unwrap().len() as i64);
                let checkpoint = if count > 0 {
                    integer(&s["thinker_token_steps"][count as usize - 1])?
                } else {
                    user(s)
                };
                s["sample_rate"] = json!(rate);
                s["generated_samples"] = json!(generated);
                s["latest_audio_seq"] = json!(seq);
                s["audio_checkpoints"][seq.to_string()] = json!(checkpoint);
                Ok(
                    json!({"alignment_kind":align.get("alignment_kind").cloned().unwrap_or(Value::Null),"text_token_end":count,"thinker_step":checkpoint}),
                )
            }
            "ack" => {
                let seq = integer(&v["audio_seq"])?;
                let samples = integer(&v["played_samples"])?;
                if seq < n(s, "played_audio_seq") {
                    return Err(invalid("playback.ack audio_seq cannot move backwards"));
                }
                let checkpoint = s["audio_checkpoints"]
                    .get(seq.to_string())
                    .cloned()
                    .ok_or_else(|| invalid("playback.ack references an unknown audio chunk"))?;
                if samples < 0 || samples > n(s, "generated_samples") {
                    return Err(invalid(
                        "playback.ack played_samples is outside generated audio",
                    ));
                }
                s["played_audio_seq"] = json!(seq);
                s["played_samples"] = json!(samples.max(n(s, "played_samples")));
                s["played_token_step"] = checkpoint.clone();
                Ok(checkpoint)
            }
            _ => Err(invalid("unknown playback operation")),
        }
    }
}
pub fn register(r: &Registry) -> Result<()> {
    r.register("qwen3_omni.playback",Arc::new(|v|{
 let base=integer(&v["base_step"])?;
 let state=json!({"base_step":base,"base_token_id":v.get("base_token_id").cloned().unwrap_or(Value::Null),"generated_samples":0,"played_samples":0,"latest_audio_seq":-1,"played_audio_seq":-1,"sample_rate":24000,"user_step":null,"candidate_step":null,"thinker_token_steps":[],"thinker_token_ids":[],"audio_checkpoints":{},"played_token_step":null,"done":false,"cancelled":false});
 Ok(Implementation::Transform(Arc::new(Ledger{state:Mutex::new(state)})))
}))
}
