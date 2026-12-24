//! Cosmos video prompt and reasoner input semantics; execution uses the shared owner.
use omni_flow_compute_entry::{prompt_json, text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    multimodal::{self, Tokens},
    request, Dtype, RequestParser,
};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::Arc;
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    tokenizer: text_request::Config,
    eos_token_id: u32,
    vision_start_token_id: u32,
}
struct Generator {
    text: text_request::Parser,
    eos: u32,
    vision: u32,
}
fn int(r: &Map<String, Value>, k: &str, d: i64) -> Result<i64> {
    match r.get(k) {
        None => Ok(d),
        Some(v) => v
            .as_i64()
            .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
            .ok_or_else(|| invalid(format!("{k} must be an integer"))),
    }
}
fn float(r: &Map<String, Value>, k: &str, d: f64) -> Result<f64> {
    let v = match r.get(k) {
        None => Some(d),
        Some(v) => v
            .as_f64()
            .or_else(|| v.as_str().and_then(|s| s.parse().ok())),
    };
    v.filter(|n| n.is_finite())
        .ok_or_else(|| invalid(format!("{k} must be finite")))
}
fn format_prompt(prompt: &str, p: &Value) -> String {
    let Ok(mut v) = serde_json::from_str::<Value>(prompt) else {
        return prompt.into();
    };
    if p.get("add_resolution_template") == Some(&json!(false))
        && p.get("add_duration_template") == Some(&json!(false))
    {
        return prompt_json(&v);
    }
    let Some(m) = v.as_object_mut() else {
        return prompt.into();
    };
    let frames = p["num_frames"].as_i64().unwrap();
    let fps = p["fps"].as_f64().unwrap();
    if frames > 1 {
        m.insert(
            "duration".into(),
            json!(format!(
                "{}s",
                if fps > 0. {
                    (frames as f64 / fps) as i64
                } else {
                    0
                }
            )),
        );
        m.insert("fps".into(), json!(fps));
    } else {
        m.remove("duration");
        m.remove("fps");
    }
    m.insert("resolution".into(), json!({"H":p["height"],"W":p["width"]}));
    prompt_json(&v)
}
impl Generator {
    fn encode(&self, prompt: &str, system: bool) -> Result<Vec<Value>> {
        let mut messages = Vec::new();
        if system {
            messages.push(json!({"role":"system","content":"You are a helpful assistant who will generate videos from a give prompt."}));
        }
        messages.push(json!({"role":"user","content":prompt}));
        let mut ids = self.text.render(json!(messages), true)?;
        ids.truncate(4096);
        ids.extend([json!(self.eos), json!(self.vision)]);
        Ok(ids)
    }
}
impl RequestParser for Generator {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn tensor_dtypes(&self) -> &'static [(&'static str, Dtype)] {
        &[
            ("positive_input_ids", Dtype::I32),
            ("negative_input_ids", Dtype::I32),
            ("condition_action", Dtype::F32),
        ]
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let r = request::raw_object(fields)?;
        request::reject_tools(&r)?;
        let mode = r
            .get("mode")
            .or_else(|| r.get("action_mode"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("text_to_video")
            .trim()
            .to_lowercase()
            .replace('-', "_");
        let mode = match mode.as_str() {
            "t2v" => "text_to_video",
            "i2v" => "image_to_video",
            v => v,
        };
        if ![
            "text_to_video",
            "image_to_video",
            "policy",
            "forward_dynamics",
            "inverse_dynamics",
        ]
        .contains(&mode)
        {
            return Err(invalid("unsupported world-model mode"));
        }
        let messages = r
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut parts = Vec::new();
        for m in &messages {
            match &m["content"] {
                Value::String(s) => parts.push(s.clone()),
                Value::Array(a) => {
                    for c in a {
                        if c["type"] == "text" {
                            if let Some(s) = c["text"].as_str() {
                                parts.push(s.into())
                            }
                        }
                    }
                }
                _ => (),
            }
        }
        let prompt = r
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
            .unwrap_or_else(|| {
                parts
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n")
            })
            .trim()
            .to_owned();
        if prompt.is_empty() {
            return Err(invalid("Cosmos3 request requires a non-empty prompt"));
        }
        let media = r
            .get("condition_media")
            .or_else(|| r.get("video"))
            .or_else(|| r.get("image"))
            .or_else(|| r.get("image_url"))
            .cloned()
            .unwrap_or_else(|| {
                for m in messages.iter().rev().filter(|m| m["role"] == "user") {
                    if let Some(a) = m["content"].as_array() {
                        for kind in ["video_url", "image_url"] {
                            for c in a {
                                if c["type"] == kind {
                                    if let Some(s) =
                                        c[kind]["url"].as_str().filter(|s| !s.is_empty())
                                    {
                                        return json!(s);
                                    }
                                }
                            }
                        }
                    }
                }
                Value::Null
            });
        let mut action = r.get("action").cloned().unwrap_or(Value::Null);
        if let Some(s) = action.as_str().filter(|s| !s.trim().is_empty()) {
            action = serde_json::from_str(s).map_err(invalid)?;
        }
        if mode != "text_to_video" && media.is_null() {
            return Err(invalid("mode requires image/video conditioning"));
        }
        if mode == "forward_dynamics" && action.is_null() {
            return Err(invalid("forward_dynamics requires an action chunk"));
        }
        let variant = r
            .get("model_variant")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("edge")
            .trim()
            .to_lowercase();
        if !["edge", "nano"].contains(&variant.as_str()) {
            return Err(invalid("model_variant must be edge or nano"));
        }
        let action_mode = ["policy", "forward_dynamics", "inverse_dynamics"].contains(&mode);
        let chunk = if r.get("action_chunk_size").is_some_and(|v| !v.is_null()) {
            Some(int(&r, "action_chunk_size", 0)?)
        } else if action_mode {
            Some(
                action
                    .as_array()
                    .map(Vec::len)
                    .filter(|n| *n > 0)
                    .unwrap_or(16) as i64,
            )
        } else {
            None
        };
        if chunk.is_some_and(|n| n <= 0) {
            return Err(invalid("action_chunk_size must be positive"));
        }
        let dim = if r.get("raw_action_dim").is_some_and(|v| !v.is_null()) {
            Some(int(&r, "raw_action_dim", 64)?)
        } else {
            None
        };
        if dim.is_some_and(|n| !(1..=64).contains(&n)) {
            return Err(invalid("raw_action_dim must be in [1,64]"));
        }
        let frames = int(
            &r,
            "num_frames",
            if action_mode { chunk.unwrap() + 1 } else { 121 },
        )?;
        if frames < 1 || (frames - 1) % 4 != 0 {
            return Err(invalid("num_frames must be 4k+1"));
        }
        if chunk.is_some_and(|c| frames != c && frames != c + 1) {
            return Err(invalid(
                "num_frames must equal action_chunk_size or action_chunk_size + 1",
            ));
        }
        let h = int(&r, "height", 480)?;
        let w = int(&r, "width", 832)?;
        if h < 16 || w < 16 || h % 16 != 0 || w % 16 != 0 {
            return Err(invalid("height and width must be positive multiples of 16"));
        }
        let steps = int(&r, "num_inference_steps", if action_mode { 30 } else { 35 })?;
        let guidance = float(
            &r,
            "guidance_scale",
            if action_mode {
                1.
            } else if variant == "edge" {
                5.
            } else {
                6.
            },
        )?;
        let shift = float(
            &r,
            "flow_shift",
            if action_mode {
                5.
            } else if variant == "edge" {
                3.
            } else {
                10.
            },
        )?;
        if steps <= 0 || guidance <= 0. || shift <= 0. {
            return Err(invalid(
                "steps, guidance_scale and flow_shift must be positive",
            ));
        }
        let negative = r
            .get("negative_prompt")
            .and_then(Value::as_str)
            .unwrap_or("");
        let domain = r.get("domain_name").cloned().unwrap_or(Value::Null);
        let domain_id = if r.get("domain_id").is_some_and(|v| !v.is_null()) {
            json!(int(&r, "domain_id", 0)?)
        } else {
            Value::Null
        };
        let mut params = json!({"mode":mode,"seed":int(&r,"seed",0)?,"num_frames":frames,"fps":float(&r,"fps",24.)?,"height":h,"width":w,"num_inference_steps":steps,"guidance_scale":guidance,"flow_shift":shift,"negative_prompt":negative,"domain_name":domain,"domain_id":domain_id,"raw_action_dim":dim,"action_chunk_size":chunk,"model_variant":variant});
        for (k, v) in &r {
            if ![
                "prompt",
                "messages",
                "action_mode",
                "condition_media",
                "video",
                "image",
                "image_url",
                "action",
                "use_system_prompt",
                "step",
            ]
            .contains(&k.as_str())
                && !params.as_object().unwrap().contains_key(k)
            {
                params.as_object_mut().unwrap().insert(k.clone(), v.clone());
            }
        }
        let system = r
            .get("use_system_prompt")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let mut out=json!({"hash_id":multimodal::affinity_key(&json!({"media":media,"action":action,"controls":params}))?,"positive_input_ids":self.encode(&format_prompt(&prompt,&params),system)?,"negative_input_ids":self.encode(&format_prompt(negative,&params),system)?,"condition_video_count":if media.is_null(){0}else{1},"diffusion_params":params.to_string(),"decode_context":json!({"raw_action_dim":dim.unwrap_or(64),"domain_name":domain,"mode":mode,"model_variant":variant}).to_string()}).as_object().unwrap().clone();
        if !media.is_null() {
            out.insert("condition_video".into(), media);
        }
        if !action.is_null() {
            out.insert("condition_action".into(), action);
        }
        Ok(vec![out])
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ReasonerConfig {
    tokenizer: text_request::Config,
    modality_tokens: Tokens,
}
struct Reasoner {
    text: text_request::Parser,
    tokens: Tokens,
}
impl RequestParser for Reasoner {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(
        &self,
        mut fields: Map<String, Value>,
        _context: &omni_flow_compute_entry_graph::RequestContext,
    ) -> Result<Vec<omni_flow_compute_entry_graph::ParsedColumns>> {
        let mut r = request::raw_object(fields.clone())?;
        if r.get("enable_thinking") == Some(&json!(false)) {
            let kwargs = r.entry("chat_template_kwargs").or_insert(json!({}));
            if kwargs.is_null() {
                *kwargs = json!({});
            }
            kwargs
                .as_object_mut()
                .ok_or_else(|| invalid("chat_template_kwargs must be an object"))?
                .insert("enable_thinking".into(), json!(false));
        }
        fields.insert("input_request".into(), json!(r));
        let (prepared, ids) = self.text.prepare_tokens_with_media(fields, true)?;
        multimodal::frames_typed(prepared, ids, &self.tokens)
    }

    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let mut r = request::raw_object(fields.clone())?;
        if r.get("enable_thinking") == Some(&json!(false)) {
            let kwargs = r.entry("chat_template_kwargs").or_insert(json!({}));
            if kwargs.is_null() {
                *kwargs = json!({});
            }
            kwargs
                .as_object_mut()
                .ok_or_else(|| invalid("chat_template_kwargs must be an object"))?
                .insert("enable_thinking".into(), json!(false));
        }
        fields.insert("input_request".into(), json!(r));
        multimodal::frames(self.text.prepare(fields, true)?, &self.tokens)
    }
}
struct Adapter(Arc<dyn RequestParser>);
impl Transform for Adapter {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        self.0.execution_contract()
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        self.0
            .parse(
                v.as_object()
                    .ok_or_else(|| omni_flow_control::Error::Protocol("expected fields".into()))?
                    .clone(),
            )
            .map(|v| json!(v))
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
fn generator(v: Value) -> Result<Arc<dyn RequestParser>> {
    let c: Config = serde_json::from_value(v).map_err(invalid)?;
    Ok(Arc::new(Generator {
        text: text_request::Parser::new(c.tokenizer)?,
        eos: c.eos_token_id,
        vision: c.vision_start_token_id,
    }))
}
fn reasoner(v: Value) -> Result<Arc<dyn RequestParser>> {
    let c: ReasonerConfig = serde_json::from_value(v).map_err(invalid)?;
    c.modality_tokens.validate()?;
    Ok(Arc::new(Reasoner {
        text: text_request::Parser::new(c.tokenizer)?,
        tokens: c.modality_tokens,
    }))
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    for (name, prepare, factory) in [
        (
            "cosmos3.parse_request",
            "cosmos3.prepare_request",
            generator as fn(Value) -> Result<Arc<dyn RequestParser>>,
        ),
        (
            "cosmos3.reasoner_parse_request",
            "cosmos3.reasoner_prepare_request",
            reasoner,
        ),
    ] {
        r.register(
            prepare,
            Arc::new(move |v| {
                Ok(Implementation::Transform(Arc::new(Adapter(
                    factory(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?,
                ))))
            }),
        )?;
        r.register_with_context(
            name,
            Arc::new(move |v, c| {
                omni_flow_compute_entry_graph::implementation_with_context(
                    factory(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?,
                    c,
                )
            }),
        )?;
    }
    Ok(())
}
