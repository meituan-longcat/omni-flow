//! Whisper decoder-prefix and request semantics; graph IO/ACK stay shared.
use omni_flow_compute_entry::{chat_request, Error, Result};
use omni_flow_compute_entry_graph::{multimodal::affinity_key, RequestParser};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{collections::HashMap, sync::Arc};
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    decoder_start_token_id: u32,
    default_max_new_tokens: u32,
    tokens: HashMap<String, u32>,
    language_aliases: HashMap<String, String>,
}
struct Parser {
    config: Config,
}
const SAMPLING: &[&str] = &[
    "max_new_tokens",
    "stop",
    "stop_token_ids",
    "stop_regex",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "frequency_penalty",
    "presence_penalty",
    "repetition_penalty",
    "min_new_tokens",
    "n",
    "ignore_eos",
    "skip_special_tokens",
    "spaces_between_special_tokens",
    "no_stop_trim",
    "stream_interval",
    "logit_bias",
    "sampling_seed",
    "timestamp_granularities",
    "json_schema",
    "regex",
    "ebnf",
    "structural_tag",
];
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
fn audio(request: &Map<String, Value>) -> Result<Value> {
    for key in ["audio", "audio_url", "audio_path"] {
        if let Some(value) = request.get(key).filter(|v| !v.is_null()) {
            return Ok(value.clone());
        }
    }
    if let Some(messages) = request.get("messages").and_then(Value::as_array) {
        for message in messages {
            if let Some(parts) = message.get("content").and_then(Value::as_array) {
                for part in parts {
                    if matches!(
                        part["type"].as_str(),
                        Some("audio_url" | "input_audio" | "audio")
                    ) {
                        if let Some(value) = part
                            .get("audio_url")
                            .or_else(|| part.get("input_audio"))
                            .or_else(|| part.get("audio"))
                            .filter(|v| !v.is_null())
                        {
                            return Ok(value.clone());
                        }
                    }
                }
            }
        }
    }
    Err(invalid("Whisper request contains no audio payload"))
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let raw = fields
            .remove("input_request")
            .unwrap_or_else(|| json!(fields));
        let raw = match raw {
            Value::String(text) => serde_json::from_str(&text).map_err(invalid)?,
            value => value,
        };
        let mut request = raw
            .as_object()
            .ok_or_else(|| invalid("input_request must be a JSON object"))?
            .clone();
        let payload = audio(&request)?;
        request.entry("messages").or_insert(json!([]));
        let normalized = chat_request::normalize(&request)?;
        if normalized
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
        {
            return Err(invalid("Whisper output protocol does not support tools"));
        }
        let mut sampling: Map<String, Value> = normalized["sampling_params"]
            .as_object()
            .unwrap()
            .iter()
            .filter(|(key, _)| SAMPLING.contains(&key.as_str()))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        let maximum = request
            .get("max_new_tokens")
            .filter(|v| truthy(v))
            .or_else(|| sampling.get("max_new_tokens").filter(|v| truthy(v)));
        let maximum = match maximum {
            None => self.config.default_max_new_tokens,
            Some(value) => value
                .as_u64()
                .or_else(|| value.as_str().and_then(|v| v.parse().ok()))
                .and_then(|v| u32::try_from(v).ok())
                .filter(|v| *v > 0)
                .ok_or_else(|| invalid("max_new_tokens must be a positive integer"))?,
        };
        let control = |key: &str, default: &str| -> Result<String> {
            match request.get(key).filter(|v| truthy(v)) {
                None => Ok(default.into()),
                Some(value) => value
                    .as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| invalid(format!("{key} must be a string"))),
            }
        };
        let language = control("language", "en")?;
        let task = control("task", "transcribe")?;
        let code = self
            .config
            .language_aliases
            .get(&language.trim().to_lowercase())
            .ok_or_else(|| invalid(format!("unsupported Whisper language: {language}")))?;
        let task_code = task.trim().to_lowercase();
        if !matches!(task_code.as_str(), "transcribe" | "translate") {
            return Err(invalid("Whisper task must be transcribe or translate"));
        }
        if let Some(value) = request
            .get("timestamp_granularities")
            .filter(|v| !v.is_null())
        {
            sampling.insert("timestamp_granularities".into(), value.clone());
        }
        let timestamps = sampling.get("timestamp_granularities").is_some_and(truthy);
        let token = |name: String| -> Result<u32> {
            self.config
                .tokens
                .get(&name)
                .copied()
                .ok_or_else(|| invalid(format!("Whisper tokenizer does not define {name:?}")))
        };
        let ids = vec![
            self.config.decoder_start_token_id,
            token(format!("<|{code}|>"))?,
            token(format!("<|{task_code}|>"))?,
            token(
                if timestamps {
                    "<|0.00|>"
                } else {
                    "<|notimestamps|>"
                }
                .into(),
            )?,
        ];
        sampling.insert("max_new_tokens".into(), json!(maximum));
        sampling.insert("language".into(), json!(language));
        sampling.insert("task".into(), json!(task));
        sampling.entry("temperature").or_insert(json!(0.));
        sampling.entry("top_p").or_insert(json!(1.));
        sampling.entry("skip_special_tokens").or_insert(json!(true));
        sampling.insert("stream_interval".into(), json!(1));
        let hash = affinity_key(&payload)?;
        Ok(vec![json!({"audio":payload,"hash_id":hash,"input_ids":ids,
            "sampling_params":serde_json::to_string(&sampling).map_err(invalid)?})
        .as_object()
        .unwrap()
        .clone()])
    }
}
impl Transform for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> omni_flow_control::Result<Value> {
        let fields = value
            .as_object()
            .ok_or_else(|| {
                omni_flow_control::Error::Protocol("request fields must be an object".into())
            })?
            .clone();
        self.parse(fields)
            .map(|mut frames| json!(frames.remove(0)))
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
fn parser(value: Value) -> omni_flow_control::Result<Parser> {
    let config: Config = serde_json::from_value(value)
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
    if config.default_max_new_tokens == 0 {
        return Err(omni_flow_control::Error::Protocol(
            "default_max_new_tokens must be positive".into(),
        ));
    }
    Ok(Parser { config })
}
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register(
        "whisper.prepare_request",
        Arc::new(|config| Ok(Implementation::Transform(Arc::new(parser(config)?)))),
    )?;
    registry.register_with_context(
        "whisper.parse_request",
        Arc::new(|config, context| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(config)?),
                context,
            )
        }),
    )
}
