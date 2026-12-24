//! Checkpoint input semantics; lifecycle and output formatting are shared.
#[path = "../../native/replay_token.rs"]
pub mod replay_token;
use omni_flow_compute_entry::{chat_request, http_request, Error, Result};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: &str) -> Error {
    Error::Protocol(s.into())
}
fn object(value: Option<&Value>, name: &str) -> Result<Map<String, Value>> {
    http_request::object(value, &format!("{name} must be an object"))
}
fn audio(part: &Value) -> bool {
    matches!(
        part.get("type").and_then(Value::as_str),
        Some("audio" | "audio_url" | "input_audio")
    )
}
fn single_text(message: &mut Value) {
    if let Some(parts) = message.get("content").and_then(Value::as_array) {
        if parts.len() == 1 && parts[0]["type"] == "text" {
            message["content"] = json!(parts[0]["text"].as_str().unwrap_or(""));
        }
    }
}
fn extract_replay_token_from_part(part: &Value) -> Option<&str> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "replay_token" {
        return part.get("replay_token").and_then(Value::as_str);
    }
    if kind == "omni_event"
        && matches!(
            part.get("name").and_then(Value::as_str),
            Some("replay_token" | "replay_token_i" | "replay_token_a")
        )
    {
        return part.get("data").and_then(Value::as_str);
    }
    if matches!(kind, "image" | "image_url" | "audio" | "audio_url" | "input_audio") {
        return part.get("replay_token").and_then(Value::as_str);
    }
    None
}
fn is_replay_or_text_part(part: &Value) -> bool {
    matches!(part.get("type").and_then(Value::as_str), Some("text" | "input_text"))
        || extract_replay_token_from_part(part).is_some()
}
fn reference_audio(messages: &mut Vec<Value>, prompt: &str) {
    let existing = messages.iter().any(|message| {
        message["role"] == "system"
            && message["content"]
                .as_array()
                .is_some_and(|parts| parts.iter().any(audio))
    });
    let mut reference = vec![];
    if !existing {
        for message in messages
            .iter_mut()
            .filter(|message| message["role"] != "system" && message["role"] != "assistant")
        {
            if let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) {
                let mut kept = vec![];
                for part in std::mem::take(parts) {
                    if audio(&part) && extract_replay_token_from_part(&part).is_none() {
                        reference.push(part)
                    } else {
                        kept.push(part)
                    }
                }
                *parts = kept;
            }
        }
    }
    if !reference.is_empty() {
        let mut content = vec![json!({"type":"text","text":prompt})];
        content.extend(reference);
        messages.insert(0, json!({"role":"system","content":content}));
    }
    for message in messages.iter_mut().filter(|m| m["role"] == "user") {
        single_text(message);
    }
}
fn suffix(messages: &mut [Value], suffix: &str) {
    let Some(message) = messages.iter_mut().rev().find(|m| m["role"] == "user") else {
        return;
    };
    let content = message
        .as_object_mut()
        .unwrap()
        .entry("content")
        .or_insert(json!(""));
    if let Some(text) = content.as_str() {
        if !text.ends_with(suffix) {
            *content = json!(format!("{text}{suffix}"));
        }
        return;
    }
    if let Some(parts) = content.as_array_mut() {
        if let Some(part) = parts.iter_mut().rev().find(|p| p["type"] == "text") {
            let text = part["text"].as_str().unwrap_or("");
            if !text.ends_with(suffix) {
                part["text"] = json!(format!("{text}{suffix}"));
            }
        } else {
            parts.push(json!({"type":"text","text":suffix}));
        }
    }
}
fn merge(target: &mut Map<String, Value>, source: Map<String, Value>) {
    for (key, value) in source {
        if let (Some(existing), Some(additional)) = (
            target.get_mut(&key).and_then(Value::as_object_mut),
            value.as_object(),
        ) {
            merge(existing, additional.clone());
        } else {
            target.insert(key, value);
        }
    }
}
struct Converter {
    models: Map<String, Value>,
}
impl Converter {
    fn convert(&self, value: Value) -> Result<Value> {
        let body = value
            .as_object()
            .ok_or_else(|| invalid("request body must be an object"))?;
        let id = body.get("model").and_then(Value::as_str).unwrap_or("");
        let model = self
            .models
            .get(id)
            .ok_or_else(|| invalid("unknown model"))?;
        let mut messages = body
            .get("messages")
            .and_then(Value::as_array)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("messages must be a non-empty array"))?
            .clone();
        if messages.iter().any(|m| !m.is_object()) {
            return Err(invalid("each message must be an object"));
        }
        let has_media = messages.iter().any(|m| {
            m["content"].as_array().is_some_and(|parts| {
                parts
                    .iter()
                    .any(|p| {
                        extract_replay_token_from_part(p).is_none()
                            && (audio(p) || matches!(p["type"].as_str(), Some("image" | "image_url")))
                    })
            })
        });
        if let Some(prompt) = model
            .get("reference_audio_system_prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            reference_audio(&mut messages, prompt);
        }
        if model.get("text_only").and_then(Value::as_bool) == Some(true) {
            for message in &mut messages {
                single_text(message);
            }
            if messages.iter().any(|m| {
                if m["content"].is_string() {
                    return false;
                }
                if m["role"] == "assistant" {
                    if let Some(parts) = m["content"].as_array() {
                        return !parts.iter().all(is_replay_or_text_part);
                    }
                }
                true
            }) {
                return Err(invalid("generation mode requires text-only messages"));
            }
        }
        if let Some(value) = model
            .get("generation_suffix")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            suffix(&mut messages, value);
        }
        let preset = if has_media {
            model
                .get("multimodal_sampling_params")
                .or_else(|| model.get("sampling_params"))
        } else {
            model.get("sampling_params")
        };
        let mut sampling = object(preset, "sampling defaults")?;
        sampling.extend(object(body.get("sampling_params"), "sampling_params")?);
        for (source, target) in [
            ("max_tokens", "max_new_tokens"),
            ("max_completion_tokens", "max_new_tokens"),
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("repetition_penalty", "repetition_penalty"),
        ] {
            if let Some(v) = body.get(source).filter(|v| !v.is_null()) {
                sampling.insert(target.into(), v.clone());
            }
        }
        sampling.entry("max_new_tokens").or_insert(json!(512));
        sampling.entry("temperature").or_insert(json!(0.7));
        let extra = object(body.get("extra_body"), "extra_body")?;
        object(body.get("metadata"), "metadata")?;
        let mut infos = object(model.get("input_extra_infos"), "default input_extra_infos")?;
        merge(
            &mut infos,
            object(
                body.get("input_extra_infos")
                    .or_else(|| extra.get("input_extra_infos")),
                "input_extra_infos",
            )?,
        );
        let converted =
            json!({"messages":messages,"sampling_params":sampling,"input_extra_infos":infos});
        let input = chat_request::merge(body, converted.as_object().unwrap())?;
        let request_id = format!("chatcmpl-{}", http_request::identifier()?);
        let session = body
            .get("session_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                body.get("metadata")
                    .and_then(|m| m.get("session_id"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
            })
            .unwrap_or(&request_id);
        let stream = match body.get("stream") {
            None => false,
            Some(Value::Bool(v)) => *v,
            _ => return Err(invalid("stream must be boolean")),
        };
        Ok(
            json!({"name":"send_request","meta":{"session_id":session},"input_params":{"input_request":input},
            "timeout":body.get("timeout").cloned().unwrap_or(json!(600)),"_openai":{"model":id,"stream":stream,"request_id":request_id}}),
        )
    }
}
impl Transform for Converter {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> omni_flow_control::Result<Value> {
        self.convert(value)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
mod request;
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    request::register(registry)?;
    registry.register(
        "longcat_next.chat_envelope",
        Arc::new(|config| {
            let models = config
                .get("models")
                .and_then(Value::as_object)
                .ok_or_else(|| {
                    omni_flow_control::Error::Protocol("models must be an object".into())
                })?
                .clone();
            Ok(Implementation::Transform(Arc::new(Converter { models })))
        }),
    )
}
