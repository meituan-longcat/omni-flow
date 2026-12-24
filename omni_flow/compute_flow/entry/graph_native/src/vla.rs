//! Shared VLA wire validation; model prompts and normalization remain policies.
use omni_flow_compute_entry::{Error, Result};
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
pub struct Request {
    pub images: Map<String, Value>,
    pub state: Vec<f64>,
    pub task: String,
    pub unnorm_key: Option<String>,
    pub seed: Option<i64>,
    pub inference: Map<String, Value>,
    pub request_id: Option<String>,
}
fn optional(v: Option<&Value>, name: &str) -> Result<Option<String>> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.trim().into())),
        _ => Err(invalid(format!("{name} must be a non-empty string"))),
    }
}
pub fn parse(mut fields: Map<String, Value>, expected: &str) -> Result<Request> {
    if fields.get("input_request").is_some_and(Value::is_array) {
        let Value::Array(mut a) = fields.remove("input_request").unwrap() else {
            unreachable!()
        };
        if a.len() != 1 {
            return Err(invalid(
                "input_request must contain exactly one graph value",
            ));
        }
        fields.insert("input_request".into(), a.remove(0));
    }
    let r = super::request::raw_object(fields)?;
    super::request::reject_tools(&r)?;
    if let Some(model) = optional(r.get("model"), "model")? {
        if model.to_lowercase() != expected {
            return Err(invalid("request model does not match service"));
        }
    }
    let obs = match r.get("observation") {
        None => &r,
        Some(v) => v
            .as_object()
            .ok_or_else(|| invalid("observation must be an object"))?,
    };
    let mut images = match obs.get("images") {
        None | Some(Value::Null) => Map::new(),
        Some(v) => v
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("observation.images must be an object"))?,
    };
    for (k, v) in obs {
        if let Some(k) = k.strip_prefix("observation.images.") {
            images.entry(k).or_insert(v.clone());
        }
    }
    if let Some(v) = obs.get("image") {
        images.entry("image").or_insert(v.clone());
    }
    images.retain(|_, v| !v.is_null());
    if images.is_empty() || images.keys().any(|k| k.trim().is_empty()) {
        return Err(invalid("observation must contain named camera images"));
    }
    let state = obs
        .get("state")
        .or_else(|| obs.get("observation.state"))
        .or_else(|| r.get("state"))
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid("observation.state must be a non-empty numeric array"))?;
    let state = state
        .iter()
        .map(|v| {
            v.as_f64()
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("state must be finite numeric values"))
        })
        .collect::<Result<Vec<_>>>()?;
    let task = obs
        .get("task")
        .or_else(|| r.get("task"))
        .or_else(|| r.get("instruction"))
        .or_else(|| r.get("prompt"))
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or_else(|| invalid("observation.task must be a non-empty string"))?
        .trim()
        .into();
    if r.get("reset").is_some_and(|v| !v.is_boolean()) {
        return Err(invalid("reset must be boolean"));
    }
    let seed = match r.get("seed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_i64()
                .ok_or_else(|| invalid("seed must be an integer"))?,
        ),
    };
    let inference = match r.get("inference") {
        None | Some(Value::Null) => Map::new(),
        Some(v) => v
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("inference must be an object"))?,
    };
    optional(r.get("session_id"), "session_id")?;
    Ok(Request {
        images,
        state,
        task,
        unnorm_key: optional(r.get("unnorm_key"), "unnorm_key")?,
        seed,
        inference,
        request_id: optional(r.get("request_id"), "request_id")?,
    })
}
pub fn hash31(value: &Value) -> u32 {
    let text = value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| omni_flow_compute_entry::sorted_identity_json(value));
    let digest = Sha256::digest(text.as_bytes());
    (u64::from_be_bytes(digest[..8].try_into().unwrap()) & 0x7fff_ffff) as u32
}
pub fn select_stats<'a>(
    all: &'a Map<String, Value>,
    key: Option<&str>,
) -> Result<(String, &'a Value)> {
    let key = match key {
        Some(k) => k,
        None if all.len() == 1 => all.keys().next().unwrap(),
        None => {
            return Err(invalid(
                "unnorm_key is required for multiple dataset statistics",
            ))
        }
    };
    Ok((
        key.into(),
        all.get(key)
            .ok_or_else(|| invalid(format!("unknown unnorm_key {key:?}")))?,
    ))
}
