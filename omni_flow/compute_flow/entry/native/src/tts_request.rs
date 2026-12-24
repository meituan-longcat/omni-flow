//! Common TTS validation and graph fields. Model policy stays in example crates.
use crate::{template_json::request_json, Error, Result};
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use serde_json::{json, Map, Value};

/// Reserved placeholder token ID used by TTS conditioning inputs across TTS
/// native entry crates (mirrors `omni_flow.compute_flow.defaults.TTS_CONDITION_TOKEN_ID`).
pub const TTS_CONDITION_TOKEN_ID: u32 = 2_000_000_001;

pub fn invalid(s: impl Into<String>) -> Error {
    Error::Protocol(s.into())
}
fn present(v: &Value) -> bool {
    !v.is_null() && v.as_str().is_none_or(|s| !s.trim().is_empty())
}
fn clean(v: &Value, name: &str) -> Result<Option<String>> {
    if v.is_null() {
        return Ok(None);
    }
    let s = v
        .as_str()
        .ok_or_else(|| invalid(format!("{name} must be a string")))?
        .trim();
    Ok((!s.is_empty()).then(|| s.to_owned()))
}
fn integer(v: &Value, name: &str, min: i64) -> Result<Option<i64>> {
    if v.is_null() {
        return Ok(None);
    }
    let n = v
        .as_i64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        .or_else(|| {
            v.as_f64()
                .filter(|f| f.is_finite() && *f >= i64::MIN as f64 && *f < i64::MAX as f64)
                .map(|f| f as i64)
        })
        .ok_or_else(|| invalid(format!("{name} must be an integer")))?;
    if n < min {
        return Err(invalid(format!("{name} must be >= {min}")));
    }
    Ok(Some(n))
}
fn number(v: &Value, name: &str) -> Result<Option<f64>> {
    if v.is_null() {
        return Ok(None);
    }
    let n = v
        .as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse().ok()))
        .filter(|n| n.is_finite() && *n > 0.)
        .ok_or_else(|| invalid(format!("{name} must be a finite positive number")))?;
    Ok(Some(n))
}
#[derive(Debug)]
pub struct Reference {
    pub audio: Value,
    pub text: Option<String>,
}
#[derive(Debug)]
pub struct Request {
    pub payload: Map<String, Value>,
    pub raw_json: String,
    pub references: Vec<Reference>,
    pub sampling: Map<String, Value>,
    pub stream: bool,
}
fn aliases(item: &Map<String, Value>, keys: &[&str], label: &str) -> Result<Value> {
    let values = keys
        .iter()
        .filter_map(|key| item.get(*key))
        .filter(|v| present(v))
        .collect::<Vec<_>>();
    if values.iter().any(|v| *v != values[0]) {
        return Err(invalid(format!("conflicting {label} fields")));
    }
    Ok(values.first().map(|v| (*v).clone()).unwrap_or(Value::Null))
}
impl Request {
    pub fn parse(raw: Value) -> Result<Self> {
        let (payload, raw_json) = if let Value::String(text) = raw {
            (
                serde_json::from_str::<Value>(&text).map_err(|e| invalid(e.to_string()))?,
                text,
            )
        } else {
            let text = request_json(&raw);
            (raw, text)
        };
        let payload = payload
            .as_object()
            .ok_or_else(|| invalid("TTS request must be an object"))?
            .clone();
        let v = Value::Object(payload.clone());
        let input = aliases(&payload, &["input", "text"], "input/text")?;
        if clean(&input, "input")?.is_none() {
            return Err(invalid("input is required"));
        }
        for key in ["model", "voice", "language", "instructions"] {
            clean(&v[key], key)?;
        }
        let option = |key: &str, default: &str| -> String {
            v.get(key)
                .map(|v| {
                    v.as_str()
                        .map(str::to_owned)
                        .unwrap_or_else(|| v.to_string())
                })
                .unwrap_or_else(|| default.into())
                .trim()
                .to_lowercase()
        };
        let format = option("response_format", "wav");
        if !["wav", "mp3", "flac", "pcm", "aac", "opus"].contains(&format.as_str()) {
            return Err(invalid("invalid response_format"));
        }
        let stream = v
            .get("stream")
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| invalid("stream must be a boolean"))
            })
            .transpose()?
            .unwrap_or(false);
        if stream && format != "pcm" {
            return Err(invalid("stream=true requires response_format='pcm'"));
        }
        if !["audio", "raw", "pcm", "json", "ndjson"]
            .contains(&option("stream_format", "audio").as_str())
        {
            return Err(invalid("stream_format must be audio or json"));
        }
        if !["none", "sentence", "clause"].contains(&option("split_granularity", "none").as_str()) {
            return Err(invalid("invalid split_granularity"));
        }
        let speed = number(&v["speed"], "speed")?.unwrap_or(1.);
        if !(0.25..=4.).contains(&speed) {
            return Err(invalid("speed must be between 0.25 and 4.0"));
        }
        integer(
            &v["initial_codec_chunk_frames"],
            "initial_codec_chunk_frames",
            0,
        )?;
        integer(&v["max_segment_chars"], "max_segment_chars", 0)?;
        let token_count = integer(&v["token_count"], "token_count", 1)?;
        let duration = integer(&v["duration_tokens"], "duration_tokens", 1)?;
        if token_count.is_some() && duration.is_some() && token_count != duration {
            return Err(invalid("token_count and duration_tokens conflict"));
        }
        let mut sampling = Map::new();
        for (key, min) in [("max_new_tokens", 1), ("top_k", 0), ("seed", 0)] {
            if let Some(n) = integer(&v[key], key, min)? {
                sampling.insert(key.into(), json!(n));
            }
        }
        for key in ["temperature", "top_p", "repetition_penalty"] {
            if let Some(n) = number(&v[key], key)? {
                if key == "top_p" && n > 1. {
                    return Err(invalid("top_p must be <= 1"));
                }
                sampling.insert(key.into(), json!(n));
            }
        }
        if let Some(n) = duration.or(token_count) {
            sampling.insert("duration_tokens".into(), json!(n));
        }
        let mut references = Vec::new();
        if !v["references"].is_null() {
            for item in v["references"]
                .as_array()
                .ok_or_else(|| invalid("references must be a list"))?
            {
                let item = item
                    .as_object()
                    .ok_or_else(|| invalid("reference must be an object"))?;
                let audio = aliases(
                    item,
                    &["audio_path", "audio", "source", "ref_audio"],
                    "reference audio",
                )?;
                if audio.is_null() {
                    return Err(invalid("reference requires audio_path"));
                }
                let text = clean(
                    &aliases(item, &["text", "ref_text", "transcript"], "reference text")?,
                    "reference text",
                )?;
                references.push(Reference { audio, text });
            }
        }
        let audio = &v["ref_audio"];
        let text = clean(&v["ref_text"], "ref_text")?;
        if present(audio) {
            if let Some(first) = references.first_mut() {
                if first.audio != *audio {
                    return Err(invalid("ref_audio conflicts with references[0]"));
                }
                if first.text.is_some() && text.is_some() && first.text != text {
                    return Err(invalid("ref_text conflicts with references[0]"));
                }
                if first.text.is_none() {
                    first.text = text;
                }
            } else {
                references.push(Reference {
                    audio: audio.clone(),
                    text,
                });
            }
        } else if text.is_some() {
            if let Some(first) = references.first_mut() {
                if first.text.is_none() {
                    first.text = text;
                }
            } else {
                references.push(Reference {
                    audio: Value::Null,
                    text,
                });
            }
        }
        Ok(Self {
            payload,
            raw_json,
            references,
            sampling,
            stream,
        })
    }
    pub fn graph_fields(
        mut self,
        family: &str,
        default_max: u64,
        overrides: Map<String, Value>,
    ) -> Result<Map<String, Value>> {
        if default_max == 0 {
            return Err(invalid("default_max_new_tokens must be positive"));
        }
        let max = self
            .sampling
            .get("max_new_tokens")
            .cloned()
            .unwrap_or(json!(default_max));
        if let Some(seed) = self.sampling.remove("seed") {
            self.sampling.insert("sampling_seed".into(), seed);
        }
        self.sampling.insert("max_new_tokens".into(), max.clone());
        self.sampling.entry("temperature").or_insert(json!(0.8));
        self.sampling.entry("top_p").or_insert(json!(0.8));
        self.sampling.extend(overrides);
        self.payload.insert("stream".into(), json!(self.stream));
        let mut hash = Blake2bVar::new(4).map_err(|e| invalid(e.to_string()))?;
        hash.update(self.raw_json.as_bytes());
        let mut digest = [0; 4];
        hash.finalize_variable(&mut digest)
            .map_err(|e| invalid(e.to_string()))?;
        Ok(json!({"parsed_request":self.raw_json,"request_step":-1,"request_hash":u32::from_le_bytes(digest)&0x7fffffff,
            "max_new_tokens":max,"sampling_params":Value::Object(self.sampling).to_string(),
            "input_extra_infos":json!({"tts_request":request_json(&Value::Object(self.payload)),"model_family":family}).to_string()}).as_object().unwrap().clone())
    }
}

/// Model semantics only; IO, scheduling and graph ownership are not hooks.
pub trait Policy: Send + Sync {
    fn execution_contract(&self)->omni_native_runtime::service_abi::ExecutionContract {
        omni_native_runtime::service_abi::ExecutionContract::UNVERIFIED
    }
    fn model_family(&self) -> &str;
    fn validate(&self, request: &Request) -> Result<()>;
    fn sampling_overrides(&self, request: &Request) -> Result<Map<String, Value>>;
}
pub struct Parser<P> {
    pub policy: P,
    pub default_max_new_tokens: u64,
}
impl<P: Policy> Parser<P> {
    pub fn parse(&self, fields: Map<String, Value>) -> Result<Map<String, Value>> {
        let raw = fields
            .get("tts_request")
            .or_else(|| fields.get("input_request"))
            .or_else(|| fields.get("request_spec"))
            .ok_or_else(|| invalid("parse_request requires tts_request"))?;
        let request = Request::parse(raw.clone())?;
        self.policy.validate(&request)?;
        let overrides = self.policy.sampling_overrides(&request)?;
        request.graph_fields(
            self.policy.model_family(),
            self.default_max_new_tokens,
            overrides,
        )
    }
}
