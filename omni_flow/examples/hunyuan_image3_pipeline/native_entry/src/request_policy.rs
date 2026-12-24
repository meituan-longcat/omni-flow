//! Request semantics only. Media IO and graph resource ownership are external.
use super::{invalid, Result};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Value};
use std::sync::Arc;
struct Policy {
    system: String,
    prompts: Value,
}
fn text(value: &Value) -> Result<&str> {
    value
        .as_str()
        .ok_or_else(|| invalid("message text must be a string"))
}
impl Policy {
    fn apply(&self, v: Value) -> Result<Value> {
        match v["operation"].as_str() {
            Some("plan") => {
                let flow = &v["flow"];
                let task = flow["task"].as_str().unwrap_or("").trim().to_lowercase();
                if !["understand", "generate", "auto_llm", "auto_dit"].contains(&task.as_str()) {
                    return Err(invalid("unsupported Hunyuan flow task"));
                }
                let bot = flow["bot_task"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .unwrap_or("image");
                let auto = task == "auto_llm" || task == "auto_dit";
                let has_images = v["has_images"].as_bool().unwrap_or(false);
                let mut prompt = flow["system_prompt"]
                    .as_str()
                    .filter(|s| !s.is_empty())
                    .map(str::to_owned);
                let mut selector = flow["use_system_prompt"].as_str();
                if auto && has_images && selector.is_none() && prompt.is_none() {
                    selector = Some("en_unified");
                }
                if prompt.is_none() {
                    let key = match selector {
                        Some("dynamic") => match bot {
                            "think" => Some("en_think_recaption"),
                            "recaption" => Some("en_recaption"),
                            "image" => Some("en_vanilla"),
                            _ => None,
                        },
                        Some(
                            s @ ("en_unified" | "en_vanilla" | "en_recaption"
                            | "en_think_recaption"),
                        ) => Some(s),
                        _ => None,
                    };
                    prompt = key
                        .and_then(|k| self.prompts[k].as_str())
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            if selector == Some("dynamic") && bot == "image" {
                                s.trim_matches('\n').to_owned()
                            } else {
                                s.to_owned()
                            }
                        });
                }
                if auto
                    && bot.contains("think_recaption")
                    && prompt.is_none()
                    && flow["use_system_prompt"].is_null()
                    && !has_images
                {
                    let base = self.prompts["en_think_recaption"]
                        .as_str()
                        .ok_or_else(|| invalid("missing think recaption system prompt asset"))?;
                    prompt = Some(format!(
                        "{}\n\nRespond in the same language as the user's input.",
                        base.trim_end()
                    ));
                }
                if task == "generate" {
                    let messages = v["messages"]
                        .as_array()
                        .ok_or_else(|| invalid("messages must be an array"))?;
                    let has_text = messages.iter().filter(|m| m["role"] == "user").any(|m| {
                        m["content"].as_str().is_some_and(|s| !s.is_empty())
                            || m["content"].as_array().is_some_and(|parts| {
                                parts.iter().any(|p| {
                                    p["type"] == "text"
                                        && p["text"].as_str().is_some_and(|s| !s.is_empty())
                                })
                            })
                    });
                    if !has_text {
                        return Err(invalid("task=generate requires user text in messages"));
                    }
                }
                let align = flow["infer_align_image_size"]
                    .as_bool()
                    .unwrap_or(auto && has_images);
                Ok(
                    json!({"task":task,"bot_task":bot,"system_prompt":prompt,"infer_align_image_size":align}),
                )
            }
            Some("flatten") => {
                let mut texts = vec![];
                let mut image = None;
                let mut source = Value::Null;
                for (mi, message) in v["messages"]
                    .as_array()
                    .ok_or_else(|| invalid("messages must be an array"))?
                    .iter()
                    .enumerate()
                {
                    let role = message["role"].as_str().unwrap_or("");
                    if role != "user" && role != "assistant" {
                        continue;
                    }
                    if let Some(s) = message["content"].as_str() {
                        if role == "user" {
                            texts.push(s.to_owned());
                        }
                    } else if let Some(parts) = message["content"].as_array() {
                        for (pi, p) in parts.iter().enumerate() {
                            match p["type"].as_str() {
                                Some("text") if role == "user" => {
                                    texts.push(if p["text"].is_null() {
                                        String::new()
                                    } else {
                                        text(&p["text"])?.into()
                                    })
                                }
                                Some("image_url") => {
                                    image = Some(p.clone());
                                    source = json!([mi, pi]);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                let mut content = vec![];
                if let Some(image) = image {
                    content.push(image)
                }
                content.push(json!({"type":"text","text":texts.join("\n")}));
                Ok(json!({"messages":[{"role":"user","content":content}],"image_source":source}))
            }
            Some("chat") => {
                let mut request = v["request"].clone();
                let Some(messages) = request
                    .get("messages")
                    .and_then(Value::as_array)
                    .filter(|m| !m.is_empty())
                else {
                    return Ok(json!({"request":request,"image_sources":[]}));
                };
                let mut prompt = String::new();
                let mut images = vec![];
                let mut sources = vec![];
                for (mi, message) in messages.iter().enumerate() {
                    if message["role"] != "user" {
                        continue;
                    }
                    if let Some(s) = message["content"].as_str() {
                        prompt.push_str(s)
                    } else if let Some(parts) = message["content"].as_array() {
                        for (pi, p) in parts.iter().enumerate() {
                            match p["type"].as_str() {
                                Some("text") => prompt.push_str(text(
                                    p.get("text").unwrap_or(&Value::String(String::new())),
                                )?),
                                Some("image_url") => {
                                    images.push(p.clone());
                                    sources.push(json!([mi, pi]));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                let prefix = if images.is_empty() {
                    String::new()
                } else {
                    format!("{}\n\n", self.system)
                };
                let image = if images.is_empty() {
                    String::new()
                } else {
                    format!("<boi>{}<eoi>", "<img>".repeat(1024))
                };
                let mut content = vec![
                    json!({"type":"text","text":format!("<|startoftext|>{prefix}User: {image}{prompt}\n\nAssistant:")}),
                ];
                if let Some(url) = images
                    .first()
                    .and_then(|p| p.get("image_url"))
                    .filter(|v| !v.is_null() && v.as_str() != Some(""))
                {
                    request["image_url"] = url.clone();
                }
                content.extend(images);
                request["messages"] = json!([{"role":"user","content":content}]);
                request["raw_text"] = json!(true);
                Ok(json!({"request":request,"image_sources":sources}))
            }
            Some("generation") => {
                let task = v["task"]
                    .as_str()
                    .ok_or_else(|| invalid("missing generation task"))?;
                if !["generate", "auto_llm", "auto_dit"].contains(&task) {
                    return Err(invalid("unsupported generation task"));
                }
                let mut diffusion = v["diffusion"]
                    .as_object()
                    .cloned()
                    .ok_or_else(|| invalid("diffusion must be an object"))?;
                for (key, value) in [
                    ("num_inference_steps", json!(50)),
                    ("guidance_scale", json!(2.5)),
                    ("seed", json!(42)),
                    ("cfg_distilled", json!(false)),
                ] {
                    diffusion.entry(key).or_insert(value);
                }
                let guidance = diffusion["guidance_scale"]
                    .as_f64()
                    .ok_or_else(|| invalid("guidance_scale must be numeric"))?;
                let cfg = if guidance > 1.0
                    && !diffusion["cfg_distilled"]
                        .as_bool()
                        .ok_or_else(|| invalid("cfg_distilled must be boolean"))?
                {
                    2
                } else {
                    1
                };
                let mut sampling = serde_json::Map::new();
                for key in ["json_schema", "regex", "ebnf", "structural_tag"] {
                    if let Some(value) = v["sampling"].get(key) {
                        sampling.insert(key.into(), value.clone());
                    }
                }
                let max = if task == "auto_llm" {
                    v["sampling"]["max_new_tokens"]
                        .as_i64()
                        .filter(|n| *n != 0)
                        .unwrap_or(2048)
                } else if task == "auto_dit" {
                    16
                } else {
                    1
                };
                sampling.insert("max_new_tokens".into(), json!(max));
                if task == "auto_llm" {
                    if let Some(t) = v["sampling"].get("temperature").filter(|t| !t.is_null()) {
                        sampling.insert("temperature".into(), t.clone());
                    }
                }
                let flow = &v["flow"];
                Ok(
                    json!({"messages":v["messages"],"raw_text":false,"sampling_params":sampling,
                    "input_extra_infos":{"mode":if task=="auto_llm"{"gen_text"}else{"gen_image"},
                    "bot_task":v["bot_task"],"cfg_factor":cfg,"cond_image_type":flow.get("cond_image_type").and_then(Value::as_str).filter(|s|!s.is_empty()).unwrap_or("vae_vit"),
                    "height":diffusion["height"],"width":diffusion["width"],"system_prompt":v["system_prompt"],
                    "need_ratio":flow.get("need_ratio").cloned().unwrap_or(json!(task=="auto_llm")),"cot_text":v["cot_text"]},
                    "diffusion_params":diffusion}),
                )
            }
            _ => Err(invalid("unknown Hunyuan request operation")),
        }
    }
}
impl Transform for Policy {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        self.apply(v)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub(crate) fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register(
        "hunyuan.request_policy",
        Arc::new(|v| {
            Ok(Implementation::Transform(Arc::new(Policy {
                system: v["system"].as_str().unwrap_or("").into(),
                prompts: v["prompts"].clone(),
            })))
        }),
    )
}
