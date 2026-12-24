//! Public answer semantics for this example's token protocol.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_flow_control::{extensions::Transform, Error, Result};
use serde_json::{json, Value};
use std::sync::Arc;

pub struct Answer {
    codec: Option<Arc<RequestCodec>>,
}
impl Answer {
    pub fn new(config: Value) -> Result<Self> {
        let codec = match config.get("tokenizer_json") {
            None | Some(Value::Null) => None,
            Some(value) => Some(Arc::new(
                RequestCodec::new(
                    value
                        .as_str()
                        .ok_or_else(|| Error::Protocol("tokenizer_json must be a string".into()))?,
                    None,
                    None,
                )
                .map_err(Error::Protocol)?,
            )),
        };
        Ok(Self { codec })
    }
    pub fn codec(&self) -> Option<Arc<RequestCodec>> {
        self.codec.clone()
    }
}
impl Transform for Answer {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> Result<Value> {
        let tokens = value
            .get("tokens")
            .and_then(Value::as_array)
            .ok_or_else(|| Error::Protocol("answer tokens must be an array".into()))?;
        let ids = tokens
            .iter()
            .map(|token| {
                token
                    .as_u64()
                    .and_then(|token| u32::try_from(token).ok())
                    .ok_or_else(|| {
                        Error::Protocol("answer tokens must contain uint32 integers".into())
                    })
            })
            .collect::<Result<Vec<_>>>()?;
        let fallback = value
            .get("text")
            .and_then(Value::as_str)
            .ok_or_else(|| Error::Protocol("answer text must be a string".into()))?;
        let original = || json!({"tokens":ids,"text":fallback});
        // An explicit answer delimiter takes precedence over the reasoning end.
        let start = ids
            .iter()
            .position(|id| *id == 128025)
            .or_else(|| ids.iter().position(|id| *id == 128024))
            .map(|index| index + 1);
        let (Some(start), Some(codec)) = (start, self.codec.as_ref()) else {
            return Ok(original());
        };
        let end = ids[start..]
            .iter()
            .position(|id| *id == 128026)
            .map(|index| start + index)
            .unwrap_or(ids.len());
        let answer = &ids[start..end];
        if answer.is_empty() {
            return Ok(original());
        }
        // Legacy checkpoints and unusable spans retain the complete old result.
        let Ok(decoded) = codec.process(&json!({"decode_ids":answer,"skip_special_tokens":true}))
        else {
            return Ok(original());
        };
        let text = decoded["text"].as_str().unwrap_or("").trim();
        if text.is_empty() {
            return Ok(original());
        }
        Ok(json!({"tokens":answer,"text":text}))
    }
}
