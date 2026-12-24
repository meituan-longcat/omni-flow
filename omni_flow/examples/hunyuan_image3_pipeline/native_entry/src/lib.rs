//! Hunyuan request semantics. Graph ownership remains with the shared runtime.
mod answer;
mod compiler;
mod control_frame;
mod cot;
mod conversation;
mod http;
mod image_output;
mod joint_frame;
mod llm_output;
mod parse;
mod request_policy;
mod resolution;
use omni_flow_compute_entry::{chat_request, http_request, Error, Result};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Map, Value};
use std::sync::Arc;

fn invalid(message: &str) -> Error {
    Error::Protocol(message.into())
}
fn object(value: Option<&Value>, name: &str) -> Result<Map<String, Value>> {
    http_request::object(value, &format!("{name} must be an object"))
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
        let messages = body
            .get("messages")
            .and_then(Value::as_array)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("messages must be a non-empty array"))?;
        let extra = object(body.get("extra_body"), "extra_body")?;
        let metadata = object(body.get("metadata"), "metadata")?;
        // Explicit null suppresses extra_body fallback, as in the original API.
        let selected = |key: &str| body.get(key).or_else(|| extra.get(key));
        let mut sampling = object(model.get("sampling_params"), "sampling defaults")?;
        sampling.extend(object(selected("sampling_params"), "sampling_params")?);
        for (source, target) in [
            ("max_tokens", "max_new_tokens"),
            ("max_completion_tokens", "max_new_tokens"),
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("stop", "stop"),
        ] {
            if let Some(value) = selected(source).filter(|v| !v.is_null()) {
                sampling.insert(target.into(), value.clone());
            }
        }
        let mut diffusion = object(model.get("diffusion_params"), "diffusion defaults")?;
        diffusion.extend(object(selected("diffusion_params"), "diffusion_params")?);
        // Use the same grammar normalization as every other native entry.
        let normalized = chat_request::merge(
            body,
            json!({"messages": messages,
            "sampling_params": sampling})
            .as_object()
            .unwrap(),
        )?;
        if normalized
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| !tools.is_empty())
        {
            return Err(invalid("this output protocol does not support tools"));
        }
        let task = model
            .get("dispatch_task")
            .or_else(|| model.get("task"))
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("model task must be a string"))?;
        let mut input = json!({"task": task, "messages": messages,
            "sampling_params": normalized["sampling_params"], "diffusion_params": diffusion});
        for key in [
            "bot_task",
            "use_system_prompt",
            "system_prompt",
            "infer_align_image_size",
            "need_ratio",
        ] {
            if let Some(value) = selected(key)
                .or_else(|| model.get(key))
                .filter(|v| !v.is_null())
            {
                input[key] = value.clone();
            }
        }
        let request_id = format!("chatcmpl-{}", http_request::identifier()?);
        let session = body
            .get("session_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                metadata
                    .get("session_id")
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
            json!({"name": "send_request", "meta": {"session_id": session}, "input_params": input,
            "timeout": selected("timeout").cloned().unwrap_or(json!(600)),
            "_openai": {"model": id, "stream": stream, "request_id": request_id}}),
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
pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    http::register(registry)?;
    resolution::register(registry)?;
    joint_frame::register(registry)?;
    control_frame::register(registry)?;
    cot::register(registry)?;
    compiler::register(registry)?;
    parse::register(registry)?;
    request_policy::register(registry)?;
    registry.register(
        "hunyuan.history",
        Arc::new(|_| {
            Ok(Implementation::Transform(Arc::new(
                conversation::History::default(),
            )))
        }),
    )?;
    registry.register(
        "hunyuan.answer",
        Arc::new(|config| {
            Ok(Implementation::Transform(Arc::new(answer::Answer::new(
                config,
            )?)))
        }),
    )?;
    registry.register(
        "hunyuan.understand_output",
        Arc::new(|_| {
            Ok(Implementation::Transform(Arc::new(
                llm_output::LlmOutput::understand(),
            )))
        }),
    )?;
    registry.register(
        "hunyuan.llm_output",
        Arc::new(|_| {
            Ok(Implementation::Transform(Arc::new(
                llm_output::LlmOutput::default(),
            )))
        }),
    )?;
    registry.register(
        "hunyuan.image_output",
        Arc::new(|config| {
            Ok(Implementation::Transform(Arc::new(
                image_output::ImageOutput::new(config)?,
            )))
        }),
    )?;
    registry.register(
        "hunyuan.chat_envelope",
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
