//! Local helpers shared by example protocol adapters; no request lifecycle.
use omni_flow_control::{
    extensions::{linked_registry, Implementation, Transform},
    Error, Result,
};
use serde_json::{json, Value};
use std::sync::Arc;
pub fn transform(name: &str, config: Value) -> Result<Arc<dyn Transform>> {
    match linked_registry().resolve(name, config)? {
        Implementation::Transform(value) => {
            value.execution_contract().require_native_framework("Entry realtime transform",false).map_err(Error::Protocol)?;
            Ok(value)
        },
        _ => Err(Error::Protocol("transform binding required".into())),
    }
}
pub fn get(ledger: &Arc<dyn Transform>, field: &str) -> Result<Value> {
    ledger.transform(json!({"op":"get","field":field}))
}
pub fn flag(ledger: &Arc<dyn Transform>, field: &str) -> Result<()> {
    ledger
        .transform(json!({"op":"set","field":field,"value":true}))
        .map(|_| ())
}
pub fn flattened(value: &Value) -> Vec<Value> {
    match value {
        Value::Array(a) => a.iter().flat_map(flattened).collect(),
        Value::Null => vec![],
        v => vec![v.clone()],
    }
}
