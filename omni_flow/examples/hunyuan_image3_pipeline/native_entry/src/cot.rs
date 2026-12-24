//! Decode the sampled CoT span with the shared Rust tokenizer codec.
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_flow_control::{
    extensions::{Implementation, Registry, Transform},
    Error, Result,
};
use serde_json::{json, Value};
struct Cot {
    codec: RequestCodec,
}
impl Transform for Cot {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, value: Value) -> Result<Value> {
        let ids = value["tokens"]
            .as_array()
            .ok_or_else(|| Error::Protocol("cot tokens must be an array".into()))?;
        if ids.is_empty() {
            return Ok(Value::Null);
        }
        let end = value.get("end_id").filter(|v| !v.is_null());
        let count = end
            .and_then(|end| ids.iter().position(|id| id == end))
            .map(|i| i + 1)
            .unwrap_or(ids.len());
        let decoded=self.codec.process(&json!({"decode_ids":ids[..count],"clean_up_tokenization_spaces":value.get("cleanup").cloned().unwrap_or(json!(false))})).map_err(Error::Protocol)?;
        let text = decoded["text"].as_str().unwrap();
        if text.is_empty() {
            return Ok(Value::Null);
        }
        let prefix = value["prefix"]
            .as_str()
            .ok_or_else(|| Error::Protocol("cot prefix must be a string".into()))?;
        Ok(json!(format!("{prefix}{text}")))
    }
}
pub(crate) fn register(r: &Registry) -> Result<()> {
    r.register(
        "hunyuan.cot",
        std::sync::Arc::new(|c| {
            let source = c["tokenizer_json"]
                .as_str()
                .ok_or_else(|| Error::Protocol("cot tokenizer JSON required".into()))?;
            let codec = RequestCodec::new(source, None, None).map_err(Error::Protocol)?;
            Ok(Implementation::Transform(std::sync::Arc::new(Cot {
                codec,
            })))
        }),
    )
}
