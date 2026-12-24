//! Frame-clock protocol; graph owner provides the session fallback explicitly.
use omni_flow_compute_entry::{Error, Result};
use omni_flow_compute_entry_graph::{RequestContext, RequestParser};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}
fn integer(v: &Value) -> Result<i64> {
    v.as_i64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .ok_or_else(|| invalid("expected an integer"))
}
pub struct Parser;
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        self.parse_with_context(fields, &RequestContext::default())
    }
    fn parse_with_context(
        &self,
        mut fields: Map<String, Value>,
        context: &RequestContext,
    ) -> Result<Vec<Map<String, Value>>> {
        let raw = fields.remove("input_request").unwrap_or(json!(fields));
        let raw = match raw {
            Value::String(s) => serde_json::from_str(&s).map_err(invalid)?,
            v => v,
        };
        let mut request = raw
            .as_object()
            .ok_or_else(|| invalid("input_request must be a JSON object"))?
            .clone();
        request.entry("messages").or_insert(json!([]));
        let request = omni_flow_compute_entry::chat_request::normalize(&request)?;
        if request
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|v| !v.is_empty())
        {
            return Err(invalid("PersonaPlex does not support tools"));
        }
        let sequence = integer(request.get("sequence_no").unwrap_or(&json!(0)))?;
        if sequence < 0 {
            return Err(invalid("sequence_no must be >= 0"));
        }
        let operation = request
            .get("operation")
            .filter(|v| truthy(v))
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| invalid("operation must be a string"))
            })
            .transpose()?
            .unwrap_or(if sequence == 0 { "open" } else { "frame" });
        if !["open", "frame", "flush", "reset"].contains(&operation) {
            return Err(invalid("unsupported operation"));
        }
        if ["open", "reset"].contains(&operation) && sequence != 0 {
            return Err(invalid("open/reset requires sequence_no=0"));
        }
        let generation = request
            .get("generation_id")
            .filter(|v| truthy(v))
            .map(|v| {
                v.as_str()
                    .ok_or_else(|| invalid("generation_id must be a string"))
            })
            .transpose()?
            .unwrap_or(&context.session_id);
        if generation.is_empty() {
            return Err(invalid("generation_id cannot be empty"));
        }
        let audio = match request.get("audio").filter(|v| !v.is_null()) {
            Some(v) => v.clone(),
            None if operation == "flush" => json!(vec![0.; 1920]),
            None => return Err(invalid("frame request requires 24 kHz mono PCM in 'audio'")),
        };
        let prompt = match request.get("prompt_token_ids").filter(|v| truthy(v)) {
            None => vec![],
            Some(v) => v
                .as_array()
                .ok_or_else(|| invalid("prompt_token_ids must be an array"))?
                .iter()
                .map(integer)
                .collect::<Result<Vec<_>>>()?,
        };
        let mut sampling = request["sampling_params"].as_object().unwrap().clone();
        sampling.insert("max_new_tokens".into(), json!(1));
        sampling.entry("temperature").or_insert(json!(0.7));
        sampling.entry("top_k").or_insert(json!(25));
        let mut extra = match request.get("input_extra_infos").filter(|v| truthy(v)) {
            None => Map::new(),
            Some(v) => v
                .as_object()
                .ok_or_else(|| invalid("input_extra_infos must be an object"))?
                .clone(),
        };
        for key in ["persona", "voice", "text_prompt", "voice_prompt"] {
            if let Some(v) = request.get(key).filter(|v| !v.is_null()) {
                extra.insert(key.into(), v.clone());
            }
        }
        Ok(vec![json!({"audio":audio,"frame_sequence_no":sequence,"operation":operation,
            "requested_prefill":request.get("prefill").map(truthy).unwrap_or(["open","reset"].contains(&operation)),
            "prompt_token_ids":prompt,"generation_id":generation,"stream_id":generation,
            "session_final":request.get("session_final").map(truthy).unwrap_or(operation=="flush"),
            "sampling_params":serde_json::to_string(&sampling).map_err(invalid)?,
            "input_extra_infos":serde_json::to_string(&extra).map_err(invalid)?}).as_object().unwrap().clone()])
    }
}
impl Transform for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, mut value: Value) -> omni_flow_control::Result<Value> {
        let session = value
            .get("session_id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let fields = value
            .as_object_mut()
            .ok_or_else(|| omni_flow_control::Error::Protocol("expected fields".into()))?;
        fields.remove("session_id");
        self.parse_with_context(
            fields.clone(),
            &RequestContext {
                session_id: session,
                request_id: String::new(),
            },
        )
        .map(|v| json!(v[0]))
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register(
        "personaplex.prepare_request",
        Arc::new(|_| Ok(Implementation::Transform(Arc::new(Parser)))),
    )?;
    registry.register_with_context(
        "personaplex.parse_request",
        Arc::new(|_, ctx| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(Parser),
                ctx,
            )
        }),
    )
}
