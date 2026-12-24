//! Closed wire payload capability for native graph ingress and egress.
use crate::{Error, Result};
use serde::Deserialize;
use serde_json::Value;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
#[allow(dead_code)]
struct TensorMetaWire {
    shape: Vec<usize>,
    dtype: String,
    device: String,
    #[serde(default)]
    source: Option<Value>,
    #[serde(default)]
    value: Value,
    #[serde(default = "yes")]
    is_tensor: bool,
    #[serde(default)]
    replica_group: Option<String>,
    #[serde(default)]
    replica_index: Option<i64>,
    #[serde(default)]
    schema: Option<String>,
    #[serde(default)]
    cache_hit: bool,
    #[serde(default)]
    cache_key: Option<String>,
    #[serde(default)]
    aux: Value,
}
fn yes() -> bool {
    true
}

pub fn validate(value: &Value) -> Result<()> {
    match value {
        Value::Object(fields) => {
            if fields.contains_key(super::constants::PY_OBJECT_REF_KEY) {
                return Err(Error::Protocol("native wire payload rejects opaque Python references".into()));
            }
            if let Some(adapter) = fields.get("__omni_transport_adapter_v1__") {
                if fields.len()!=2 || adapter.as_str()!=Some("omni.tensor-meta/v1") {
                    return Err(Error::Protocol("native wire payload has an unsupported adapter".into()));
                }
                for value in fields.values() { validate(value)?; }
                serde_json::from_value::<TensorMetaWire>(fields.get("value").cloned().unwrap_or_default())
                    .map_err(|error|Error::Protocol(format!("invalid native tensor metadata: {error}")))?;
            } else {
                for value in fields.values() { validate(value)?; }
            }
        }
        Value::Array(values) => for value in values { validate(value)?; },
        _ => {},
    }
    Ok(())
}
pub fn event(event: &super::Event) -> Result<()> {
    match event {
        super::Event::DataEvent(data) => {
            data_event(data)?;
        }
        super::Event::DataEventBatch(batch) => {
            let mut validated_user_meta: Option<&super::EventFields> = None;
            for data in &batch.events {
                let skip_user_meta = validated_user_meta
                    .is_some_and(|prev| data.user_meta.ptr_eq(prev));
                data_event_inner(data, !skip_user_meta)?;
                if !skip_user_meta {
                    validated_user_meta = Some(&data.user_meta);
                }
            }
        }
        super::Event::ResultEnvelope(result) => for value in result.data.values() { validate(value)?; },
        _ => {},
    }
    Ok(())
}
pub fn data_event(data: &super::DataEvent) -> Result<()> {
    data_event_inner(data, true)
}
fn data_event_inner(data: &super::DataEvent, check_user_meta: bool) -> Result<()> {
    for value in data.payload.values() {
        validate(value)?;
    }
    if check_user_meta {
        for value in data.user_meta.values() {
            validate(value)?;
        }
    }
    for value in data.framework_meta.values() {
        validate(value)?;
    }
    for settlement in &data.inline_settlements {
        for value in settlement.detail.values() {
            validate(value)?;
        }
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_wire_keeps_json_and_descriptors_but_rejects_opaque_and_unknown_adapters() {
        assert!(validate(&serde_json::json!({"text":"x","tensor":[{"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":{"shape":[4],"dtype":"int64","device":"cpu"}}]})).is_ok());
        for value in [serde_json::json!({"x":[{"__omni_flow_python_object__":"x"}]}),
            serde_json::json!({"__omni_transport_adapter_v1__":"unknown","value":{}}),
            serde_json::json!({"__omni_transport_adapter_v1__":"omni.tensor-meta/v1","value":{"shape":"bad"}})] {
            assert!(validate(&value).is_err());
        }
    }
}
