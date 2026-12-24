//! Lance prompt layout, encoder envelope, and diffusion query tokens.
use omni_flow_compute_entry::{text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    request::{self, Segment},
    RequestParser,
};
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
    tokenizer: text_request::Config,
    system_prompts: HashMap<String, String>,
    im_start: u32,
    im_end: u32,
    vision_start: u32,
    vision_end: u32,
    placeholder: u32,
}
struct Parser {
    text: text_request::Parser,
    c: Config,
}
fn object(v: Option<&Value>) -> Map<String, Value> {
    match v {
        Some(Value::Object(m)) => m.clone(),
        Some(Value::String(s)) => serde_json::from_str::<Value>(s)
            .ok()
            .and_then(|v| v.as_object().cloned())
            .unwrap_or_default(),
        _ => Map::new(),
    }
}
fn int(v: &Value) -> Result<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .ok_or_else(|| invalid("layout dimension must be a nonnegative integer"))
}
fn text(messages: &Value) -> String {
    let mut pieces = vec![];
    if let Some(messages) = messages.as_array() {
        for m in messages {
            match m.get("content") {
                Some(Value::String(s)) => pieces.push(s.clone()),
                Some(Value::Array(parts)) => {
                    for p in parts {
                        if p["type"] == "text" {
                            pieces.push(p.get("text").and_then(Value::as_str).unwrap_or("").into());
                        }
                    }
                }
                _ => {}
            }
        }
    }
    pieces
        .into_iter()
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}
fn source_task(r: &Map<String, Value>) -> String {
    for key in ["mode", "task"] {
        if let Some(s) = r.get(key).and_then(Value::as_str) {
            let s = s.to_lowercase();
            let s = match s.as_str() {
                "image_edit" => "img2img",
                "x2t_image" => "img2text",
                "x2t_video" => "video2text",
                "t2v" => "text2video",
                "i2v" => "image2video",
                "video_edit" => "video2video",
                s => s,
            };
            if [
                "text2img",
                "img2img",
                "img2text",
                "text2video",
                "image2video",
                "video2video",
                "video2text",
            ]
            .contains(&s)
            {
                return s.into();
            }
        }
    }
    for m in r["messages"].as_array().unwrap() {
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            if parts.iter().any(|p| {
                p.get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|s| s.starts_with("video"))
            }) {
                return "video2text".into();
            }
        }
    }
    "img2text".into()
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let mut r = request::object(fields)?;
        request::reject_tools(&r)?;
        let extra = object(r.get("input_extra_infos"));
        let name = r
            .get("task")
            .or_else(|| r.get("mode"))
            .or_else(|| extra.get("task"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("text2img")
            .to_lowercase();
        let task = match name.as_str() {
            "image" | "generate" => "text2img",
            "img2img" | "edit" => "image_edit",
            "text2video" => "t2v",
            "image2video" => "i2v",
            "video2video" => "video_edit",
            "chat" => "understand",
            s => s,
        };
        let understand = task == "understand";
        let source = source_task(&r);
        let mut media = vec![];
        for m in r["messages"].as_array().unwrap() {
            if let Some(parts) = m.get("content").and_then(Value::as_array) {
                for p in parts {
                    if let Some(kind) = p
                        .get("type")
                        .and_then(Value::as_str)
                        .filter(|s| ["image", "image_url", "video", "video_url"].contains(s))
                    {
                        let v = p.get(kind);
                        let v = match v {
                            Some(Value::Object(m)) => m.get("url"),
                            v => v,
                        };
                        if let Some(v) = v.or_else(|| p.get("url")).filter(|v| !v.is_null()) {
                            media.push(v.clone());
                        }
                    }
                }
            }
        }
        for k in ["image_url", "video_url"] {
            if let Some(v) = r.get(k).filter(|v| !v.is_null()) {
                if !media.contains(v) {
                    media.push(v.clone());
                }
            }
        }
        let prompt = text(&r["messages"]);
        let mut diffusion = object(r.get("diffusion_params"));
        let mut sampling = object(r.get("sampling_params"));
        sampling
            .entry("max_new_tokens")
            .or_insert(json!(if understand { 512 } else { 0 }));
        r.insert("sampling_params".into(), json!(sampling));
        if !understand {
            for (k, d) in [
                ("height", json!(1024)),
                ("width", json!(1024)),
                ("num_frames", json!(1)),
                ("num_inference_steps", json!(50)),
                ("seed", json!(42)),
                ("cfg_text_scale", json!(4.)),
                ("cfg_vit_scale", json!(1.)),
                ("timestep_shift", json!(3.)),
            ] {
                diffusion
                    .entry(k)
                    .or_insert_with(|| r.get(k).cloned().unwrap_or(d));
            }
            diffusion.entry("cfg_interval").or_insert(json!([0.4, 1.]));
            diffusion.insert("task".into(), json!(task));
            let height = int(&diffusion["height"])? / 16;
            let width = int(&diffusion["width"])? / 16;
            let frames = (int(&diffusion["num_frames"])?.max(1) - 1) / 4 + 1;
            diffusion
                .entry("token_height")
                .or_insert(json!(height.max(1)));
            diffusion
                .entry("token_width")
                .or_insert(json!(width.max(1)));
            diffusion.entry("token_frames").or_insert(json!(frames));
            let scale = diffusion["cfg_text_scale"].clone();
            diffusion.entry("guidance_scale").or_insert(scale);
            r.insert("diffusion_params".into(), json!(diffusion));
        }
        if r.get("raw_text").and_then(Value::as_bool) == Some(true) {
            let prepared = self.text.prepare(
                json!({"input_request":r}).as_object().unwrap().clone(),
                false,
            )?;
            let mut control = prepared.fields;
            control.insert("vit_count".into(), json!(0));
            control.insert("vae_count".into(), json!(0));
            control.insert("init_vae_count".into(), json!(0));
            control.insert(
                "lance_modality_kinds_json".into(),
                json!(json!({"version":1,"system_end":0,"kinds":[],"text_ranges":[]}).to_string()),
            );
            return request::segmented(control, vec![]);
        }
        let mut compact=json!({"_normalized_task":source,"prompt":r.get("prompt").and_then(Value::as_str).filter(|s|!s.is_empty()).unwrap_or(&prompt)}).as_object().unwrap().clone();
        if let Some(v) = r.get("system_prompt").filter(|v| !v.is_null()) {
            compact.insert("system_prompt".into(), v.clone());
        }
        for k in [
            "height",
            "width",
            "video_height",
            "video_width",
            "num_frames",
            "resolution",
            "num_inference_steps",
            "steps",
            "timestep_shift",
            "seed",
            "cfg_text_scale",
            "cfg_vit_scale",
        ] {
            if let Some(v) = r
                .get(k)
                .filter(|v| !v.is_null())
                .or_else(|| diffusion.get(k))
                .filter(|v| !v.is_null())
            {
                compact.insert(k.into(), v.clone());
            }
        }
        let envelope = json!(json!(compact).to_string());
        let system = r
            .get("system_prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .or_else(|| self.c.system_prompts.get(&source).map(String::as_str))
            .unwrap_or("You are a helpful assistant.");
        let mut ids = vec![json!(self.c.im_start)];
        ids.extend(self.text.encode(&format!("system\n{system}"))?);
        ids.push(json!(self.c.im_end));
        ids.extend(self.text.encode("\n")?);
        ids.push(json!(self.c.im_start));
        ids.extend(self.text.encode("user\n")?);
        let system_end = ids.len();
        let mut segments = vec![];
        let init = if task == "i2v" {
            if media.len() != 1 {
                return Err(invalid(
                    "Lance image2video requires exactly one source image",
                ));
            }
            Some(media[0].clone())
        } else {
            None
        };
        if init.is_none() {
            for payload in media {
                let kinds = if understand {
                    vec![("cond_vit_image", "vit_image")]
                } else {
                    vec![
                        ("cond_vit_image", "vit_image"),
                        ("cond_vae_image", "vae_image"),
                    ]
                };
                for (kind, key) in kinds {
                    ids.push(json!(self.c.vision_start));
                    let start = ids.len();
                    ids.push(json!(self.c.placeholder));
                    ids.push(json!(self.c.vision_end));
                    segments.push(Segment {
                        kind: kind.into(),
                        start,
                        end: start + 1,
                        payload: payload.clone(),
                        output_fields: vec![key.into()],
                    });
                }
            }
        }
        let text_start = ids.len();
        ids.extend(self.text.encode(&prompt)?);
        let text_end = ids.len();
        ids.push(json!(self.c.im_end));
        ids.extend(self.text.encode("\n")?);
        ids.push(json!(self.c.im_start));
        ids.extend(self.text.encode("assistant\n")?);
        let mut control = request::controls(&r, json!(ids))?;
        control.insert(
            "vit_count".into(),
            json!(segments
                .iter()
                .filter(|s| s.kind == "cond_vit_image")
                .count()),
        );
        control.insert(
            "vae_count".into(),
            json!(segments
                .iter()
                .filter(|s| s.kind == "cond_vae_image")
                .count()),
        );
        control.insert("lance_modality_kinds_json".into(),json!(json!({"version":1,"system_end":system_end,"kinds":segments.iter().map(|s|s.kind.clone()).collect::<Vec<_>>(),"text_ranges":[[text_start,text_end]]}).to_string()));
        control.insert("init_vae_count".into(), json!(usize::from(init.is_some())));
        if let Some(v) = init {
            control.insert("vae_image".into(), v);
            control.insert("lance_encoder_request_json".into(), envelope.clone());
        }
        if !understand {
            let h = (int(&diffusion["height"])? / 16).max(1);
            let w = (int(&diffusion["width"])? / 16).max(1);
            let t = (int(&diffusion["num_frames"])?.max(1) - 1) / 4 + 1;
            let n = h
                .checked_mul(w)
                .and_then(|v| v.checked_mul(t))
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("dynamic layout overflow"))?;
            let mut row = Vec::new();
            row.try_reserve_exact(
                n.checked_add(2)
                    .ok_or_else(|| invalid("dynamic layout overflow"))?,
            )
            .map_err(invalid)?;
            row.push(self.c.vision_start);
            row.resize(n + 1, self.c.placeholder);
            row.push(self.c.vision_end);
            control.insert("dynamic_input_ids".into(), json!(json!([row]).to_string()));
        }

        let mut frames = request::segmented(control, segments)?;
        for f in &mut frames {
            if f.contains_key("vit_image") || f.contains_key("vae_image") {
                f.insert("lance_encoder_request_json".into(), envelope.clone());
            }
        }
        Ok(frames)
    }
}
impl Transform for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        self.parse(
            v.as_object()
                .ok_or_else(|| omni_flow_control::Error::Protocol("expected fields".into()))?
                .clone(),
        )
        .map(|v| json!(v))
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
fn parser(v: Value) -> omni_flow_control::Result<Parser> {
    let c: Config =
        serde_json::from_value(v).map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
    Ok(Parser {
        text: text_request::Parser::new(c.tokenizer.clone())
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?,
        c,
    })
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "lance.prepare_request",
        Arc::new(|v| Ok(Implementation::Transform(Arc::new(parser(v)?)))),
    )?;
    r.register_with_context(
        "lance.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v)?),
                c,
            )
        }),
    )
}
