//! Qwen3 Omni request policy; frame layout, IO and graph ownership are shared.
mod playback;
mod realtime;
mod realtime_request;
use omni_flow_compute_entry::{text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    multimodal::{self, Tokens},
    ParsedColumns, RequestContext, RequestParser,
};
use omni_flow_control::extensions::Registry;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::{Arc, OnceLock};
fn invalid(s: impl Into<String>) -> Error {
    Error::Protocol(s.into())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    tokenizer: text_request::Config,
    modality_tokens: Tokens,
    im_end_token_id: u32,
}
struct Parser {
    text: text_request::Parser,
    tokens: Tokens,
    im_end: u32,
    prefix_valid: OnceLock<std::result::Result<(), String>>,
}
fn truth(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn normalize(mut body: Map<String, Value>) -> Result<Map<String, Value>> {
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid("messages must be a non-empty list"))?;
    for message in messages {
        if !["system", "user", "assistant", "tool"]
            .contains(&message.get("role").and_then(Value::as_str).unwrap_or(""))
        {
            return Err(invalid("unsupported message role"));
        }
    }
    let raw = body.remove("modalities").unwrap_or(Value::Null);
    let raw = match raw {
        Value::Null => json!(["text", "audio"]),
        Value::String(v) => json!([v]),
        v => v,
    };
    let mut modalities = vec![];
    for value in raw
        .as_array()
        .filter(|v| !v.is_empty())
        .ok_or_else(|| invalid("modalities must be a non-empty list"))?
    {
        let value = value.as_str().unwrap_or("").trim().to_lowercase();
        if value != "text" && value != "audio" {
            return Err(invalid("unsupported output modality"));
        }
        if !modalities.contains(&value) {
            modalities.push(value);
        }
    }
    let voice = body
        .get("voice")
        .or_else(|| body.get("speaker"))
        .cloned()
        .unwrap_or(Value::Null);
    let extra = body.entry("input_extra_infos").or_insert(json!({}));
    if extra.is_null() {
        *extra = json!({});
    }
    extra
        .as_object_mut()
        .ok_or_else(|| invalid("input_extra_infos must be an object"))?
        .extend(
            json!({
        "output_modalities":modalities,"audio_enabled":modalities.iter().any(|v|v=="audio"),
        "text_enabled":modalities.iter().any(|v|v=="text"),"voice":voice,"speaker":voice})
            .as_object()
            .unwrap()
            .clone(),
        );
    body.insert("modalities".into(), json!(modalities));
    body.insert(
        "stream".into(),
        json!(body.get("stream").is_some_and(truth)),
    );
    // Apply common alias/grammar normalization before supplying the model default.
    let mut body = omni_flow_compute_entry::chat_request::normalize(&body)?;
    body.get_mut("sampling_params")
        .unwrap()
        .as_object_mut()
        .unwrap()
        .entry("max_new_tokens")
        .or_insert(json!(2048));
    Ok(body)
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(
        &self,
        mut fields: Map<String, Value>,
        _context: &RequestContext,
    ) -> Result<Vec<ParsedColumns>> {
        let raw = fields
            .remove("input_request")
            .ok_or_else(|| invalid("missing input_request"))?;
        let raw = match raw {
            Value::String(s) => serde_json::from_str(&s).map_err(|e| invalid(e.to_string()))?,
            v => v,
        };
        let request = normalize(
            raw.as_object()
                .ok_or_else(|| invalid("chat request must be an object"))?
                .clone(),
        )?;
        fields.insert("input_request".into(), json!(request));
        let (prepared, mut ids) = self.text.prepare_tokens_with_media(fields, true)?;
        let request = Value::Object(prepared.request.clone());
        if truth(&request["input_extra_infos"]["realtime"]) && !truth(&request["raw_text"]) {
            let valid = self.prefix_valid.get_or_init(|| {
                let probe = json!([{"role":"user","content":""}]);
                let closed = self
                    .text
                    .render(probe.clone(), false)
                    .map_err(|e| e.to_string())?;
                let opened = self.text.render(probe, true).map_err(|e| e.to_string())?;
                if !opened.starts_with(&closed) || opened.len() != closed.len() + 3 {
                    return Err(
                        "Qwen realtime rollback requires a three-token assistant generation prefix"
                            .into(),
                    );
                }
                Ok(())
            });
            valid.as_ref().map_err(|e| invalid(e.clone()))?;
            if request["step"].as_i64().unwrap_or(0) > 0
                && !request["input_extra_infos"]["realtime_previous_token_id"].is_null()
            {
                let previous = request["input_extra_infos"]["realtime_previous_token_id"]
                    .as_u64()
                    .ok_or_else(|| invalid("previous token must be uint32"))?;
                let prefix_vals = self.text.encode(if previous == u64::from(self.im_end) {
                    "\n"
                } else {
                    "<|im_end|>\n"
                })?;
                let mut prefixed: Vec<u32> = Vec::with_capacity(prefix_vals.len() + ids.len());
                for v in prefix_vals {
                    prefixed.push(v.as_u64().unwrap() as u32);
                }
                prefixed.extend_from_slice(&ids);
                ids = prefixed;
            }
        }
        multimodal::frames_typed(prepared, ids, &self.tokens)
    }

    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let raw = fields
            .remove("input_request")
            .ok_or_else(|| invalid("missing input_request"))?;
        let raw = match raw {
            Value::String(v) => serde_json::from_str(&v).map_err(|e| invalid(e.to_string()))?,
            v => v,
        };
        let request = normalize(
            raw.as_object()
                .ok_or_else(|| invalid("chat request must be an object"))?
                .clone(),
        )?;
        fields.insert("input_request".into(), json!(request));
        let mut prepared = self.text.prepare(fields, true)?;
        let request = Value::Object(prepared.request.clone());
        if truth(&request["input_extra_infos"]["realtime"]) && !truth(&request["raw_text"]) {
            let valid = self.prefix_valid.get_or_init(|| {
                let probe = json!([{"role":"user","content":""}]);
                let closed = self
                    .text
                    .render(probe.clone(), false)
                    .map_err(|e| e.to_string())?;
                let opened = self.text.render(probe, true).map_err(|e| e.to_string())?;
                if !opened.starts_with(&closed) || opened.len() != closed.len() + 3 {
                    return Err(
                        "Qwen realtime rollback requires a three-token assistant generation prefix"
                            .into(),
                    );
                }
                Ok(())
            });
            valid.as_ref().map_err(|e| invalid(e.clone()))?;
            if request["step"].as_i64().unwrap_or(0) > 0
                && !request["input_extra_infos"]["realtime_previous_token_id"].is_null()
            {
                let previous = request["input_extra_infos"]["realtime_previous_token_id"]
                    .as_u64()
                    .ok_or_else(|| invalid("previous token must be uint32"))?;
                let mut ids = self.text.encode(if previous == u64::from(self.im_end) {
                    "\n"
                } else {
                    "<|im_end|>\n"
                })?;
                ids.extend(
                    prepared.fields["full_text_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .cloned(),
                );
                prepared.fields.insert("full_text_ids".into(), json!(ids));
            }
        }
        multimodal::frames(prepared, &self.tokens)
    }
}
struct ChatEnvelope {
    default_model: String,
}
impl omni_flow_control::extensions::Transform for ChatEnvelope {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> omni_flow_control::Result<Value> {
        let body = value.as_object().ok_or_else(|| {
            omni_flow_control::Error::Protocol("request must be an object".into())
        })?;
        let normalized = normalize(body.clone())
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
        let id = format!(
            "chatcmpl-{}",
            omni_flow_compute_entry::http_request::identifier()
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?
        );
        let session = body
            .get("session_id")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .or_else(|| {
                body.get("metadata")
                    .and_then(|m| m.get("session_id"))
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
            })
            .unwrap_or(&id);
        let model = body
            .get("model")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .unwrap_or(&self.default_model);
        Ok(
            json!({"name":"chat","meta":{"session_id":session},"input_params":{"input_request":normalized},
            "timeout":body.get("timeout").cloned().unwrap_or(json!(600)),
            "_openai":{"model":model,"request_id":id,"stream":normalized.get("stream")}}),
        )
    }
}
/// Request policy shared by graph input streams and HTTP envelopes.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RequestOptions {
    default_modalities: Option<Vec<String>>,
    output_modalities: Option<Vec<String>>,
    input_types: Option<Vec<String>>,
}
struct NormalizeRequest { config: RequestOptions }
impl omni_flow_control::extensions::Transform for NormalizeRequest {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> omni_flow_control::Result<Value> {
        let run = || -> Result<Value> {
            let mut body = value.as_object().ok_or_else(|| invalid("request must be an object"))?.clone();
            if !body.contains_key("modalities") {
                if let Some(default) = &self.config.default_modalities { body.insert("modalities".into(), json!(default)); }
            }
            let body = normalize(body)?;
            if let Some(allowed) = &self.config.output_modalities {
                if body["modalities"].as_array().unwrap().iter().any(|v| !v.as_str().is_some_and(|v| allowed.iter().any(|a| a==v))) {
                    return Err(invalid("unsupported output modality"));
                }
            }
            if let Some(allowed) = &self.config.input_types {
                for message in body["messages"].as_array().unwrap() {
                    if let Some(parts) = message["content"].as_array() {
                        if parts.iter().any(|part| !part["type"].as_str().is_some_and(|v| allowed.iter().any(|a| a==v))) { return Err(invalid("unsupported input modality")); }
                    }
                }
            }
            Ok(json!(body))
        };
        run().map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register("qwen3_omni.normalize_request", Arc::new(|config| Ok(
        omni_flow_control::extensions::Implementation::Transform(Arc::new(NormalizeRequest {config:serde_json::from_value(config).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?})),
    )))?;
    playback::register(registry)?;
    realtime::register(registry)?;
    realtime_request::register(registry)?;
    registry.register(
        "qwen3_omni.chat_envelope",
        Arc::new(|config| {
            let model = config
                .get("default_model")
                .and_then(Value::as_str)
                .filter(|v| !v.is_empty())
                .ok_or_else(|| {
                    omni_flow_control::Error::Protocol(
                        "chat envelope requires default_model".into(),
                    )
                })?;
            Ok(omni_flow_control::extensions::Implementation::Transform(
                Arc::new(ChatEnvelope {
                    default_model: model.into(),
                }),
            ))
        }),
    )?;
    registry.register_with_context(
        "qwen3_omni.parse_request",
        Arc::new(|config, context| {
            let config: Config = serde_json::from_value(config)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            config
                .modality_tokens
                .validate()
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            let text = text_request::Parser::new(config.tokenizer)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(Parser {
                    text,
                    tokens: config.modality_tokens,
                    im_end: config.im_end_token_id,
                    prefix_valid: OnceLock::new(),
                }),
                context,
            )
        }),
    )
}

#[cfg(test)]
mod request_tests {
    use super::*;
    use omni_flow_control::extensions::Transform;
    #[test]
    fn normalization_preserves_sampling_and_voice_policy() {
        let request = normalize(json!({"messages":[{"role":"user","content":"hello"}],
            "modalities":["text"],"max_tokens":17,"temperature":0.2}).as_object().unwrap().clone()).unwrap();
        assert_eq!(request["sampling_params"]["max_new_tokens"],17);
        assert_eq!(request["sampling_params"]["temperature"],0.2);
        assert_eq!(request["input_extra_infos"]["text_enabled"],true);
        assert_eq!(request["input_extra_infos"]["audio_enabled"],false);
        let request = normalize(json!({"messages":[{"role":"user","content":"hello"}],"voice":"Ethan"})
            .as_object().unwrap().clone()).unwrap();
        assert_eq!(request["input_extra_infos"]["voice"],"Ethan");
        assert_eq!(request["input_extra_infos"]["speaker"],"Ethan");
    }
    #[test]
    fn stream_constraints_reject_other_modalities_without_changing_inputs() {
        let normalize = NormalizeRequest {config:RequestOptions {default_modalities:Some(vec!["text".into()]),
            output_modalities:Some(vec!["text".into()]), input_types:Some(vec!["text".into(),"input_audio".into(),"audio_url".into()])}};
        let request = json!({"messages":[{"role":"user","content":[{"type":"audio_url","audio_url":{"url":"data:audio/wav;base64,AAAA"}}]}]});
        let output = normalize.transform(request.clone()).unwrap();
        assert_eq!(output["messages"],request["messages"]);
        assert_eq!(output["modalities"],json!(["text"]));
        let mut invalid_output = request.clone(); invalid_output["modalities"] = json!(["audio"]);
        assert!(normalize.transform(invalid_output).is_err());
        let mut invalid_input = request; invalid_input["messages"][0]["content"][0]["type"] = json!("image_url");
        assert!(normalize.transform(invalid_input).is_err());
    }
}
