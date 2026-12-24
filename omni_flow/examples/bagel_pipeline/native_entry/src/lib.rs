//! BAGEL prompt segments and diffusion controls. Execution stays in shared Entry.
use omni_flow_compute_entry::{text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    request::{self, Segment},
    RequestParser,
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
}
struct Parser(text_request::Parser);
fn object(v: Option<&Value>) -> Result<Map<String, Value>> {
    match v {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(v) => v
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("controls must be an object")),
    }
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let mut r = request::object(fields)?;
        request::reject_tools(&r)?;
        let extra = object(r.get("input_extra_infos"))?;
        let name = r
            .get("task")
            .or_else(|| extra.get("task"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("text2text")
            .to_lowercase()
            .replace('-', "_");
        let task = match name.as_str() {
            "t2i" | "text_to_image" => "text2img",
            "i2i" | "image_edit" => "img2img",
            "i2t" | "image_to_text" => "img2text",
            "t2t" | "text_to_text" => "text2text",
            s => s,
        };
        let edit = task == "img2img";
        let generate = ["text2img", "img2img"].contains(&task);
        let mut text = vec![];
        let mut images = vec![];
        for m in r["messages"].as_array().unwrap() {
            match m.get("content") {
                Some(Value::String(s)) if !s.is_empty() => text.push(s.clone()),
                Some(Value::Array(parts)) => {
                    for p in parts {
                        match p.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                if let Some(s) = p
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .filter(|s| !s.is_empty())
                                {
                                    text.push(s.into());
                                }
                            }
                            Some("image_url") => {
                                if let Some(v) = p.get("image_url").filter(|v| !v.is_null()) {
                                    images.push(v.clone());
                                }
                            }
                            _ => return Err(invalid("BAGEL supports text and image content")),
                        }
                    }
                }
                _ => {}
            }
        }
        if ["img2img", "img2text"].contains(&task) && images.is_empty() {
            return Err(invalid("BAGEL task requires an image"));
        }
        if images.len() > 1 {
            return Err(invalid("BAGEL accepts one input image per request"));
        }
        let mut diffusion = object(r.get("diffusion_params"))?;
        for (k, d) in [
            ("height", json!(1024)),
            ("width", json!(1024)),
            ("num_inference_steps", json!(50)),
            ("seed", json!(42)),
            ("guidance_scale", json!(4.)),
        ] {
            diffusion
                .entry(k)
                .or_insert_with(|| r.get(k).or_else(|| extra.get(k)).cloned().unwrap_or(d));
        }
        for (k, d) in [
            ("cfg_text_scale", json!(4.)),
            ("cfg_img_scale", json!(if edit { 2. } else { 1.5 })),
            (
                "cfg_interval",
                json!(if edit { [0., 1.] } else { [0.4, 1.] }),
            ),
            ("timestep_shift", json!(3.)),
            ("cfg_renorm_min", json!(0.)),
            (
                "cfg_renorm_type",
                json!(if edit { "text_channel" } else { "global" }),
            ),
        ] {
            diffusion
                .entry(k)
                .or_insert_with(|| r.get(k).cloned().unwrap_or(d));
        }
        let number = |k: &str| -> Result<u64> {
            diffusion[k]
                .as_u64()
                .or_else(|| diffusion[k].as_str().and_then(|s| s.parse().ok()))
                .ok_or_else(|| invalid(format!("{k} must be a nonnegative integer")))
        };
        let height = number("height")?;
        let width = number("width")?;
        diffusion.insert("decode_shape".into(), json!([height, width]));
        let sampling = r
            .get_mut("sampling_params")
            .unwrap()
            .as_object_mut()
            .unwrap();
        sampling.entry("max_new_tokens").or_insert(json!(512));
        if generate {
            sampling.insert("max_new_tokens".into(), json!(0));
            r.insert("diffusion_params".into(), json!(diffusion));
        }
        let mut ids = vec![];
        let mut segments = vec![];
        for image in images {
            let mut kinds = vec![];
            if edit {
                kinds.push(("cond_vae_image", "vae_image", 151655));
            }
            kinds.push(("cond_vit_image", "vit_image", 151654));
            for (kind, output, token) in kinds {
                ids.push(json!(151652));
                let start = ids.len();
                ids.push(json!(token));
                ids.push(json!(151653));
                segments.push(Segment {
                    kind: kind.into(),
                    start,
                    end: start + 1,
                    payload: image.clone(),
                    output_fields: vec![output.into()],
                });
            }
        }
        ids.push(json!(151644));
        ids.extend(self.0.encode(&text.join("\n"))?);
        ids.push(json!(151645));
        if ["img2text", "text2text"].contains(&task) {
            ids.push(json!(151644));
        }
        let vae = segments
            .iter()
            .filter(|s| s.kind == "cond_vae_image")
            .count();
        let vit = segments
            .iter()
            .filter(|s| s.kind == "cond_vit_image")
            .count();
        let mut control = request::controls(&r, json!(ids))?;
        control.insert("task_name".into(), json!(task));
        control.insert("vae_count".into(), json!(vae));
        control.insert("vit_count".into(), json!(vit));
        let options = r.get("diffusion_params").cloned().unwrap_or(json!({}));
        let seed = options
            .get("seed")
            .or_else(|| r.get("seed"))
            .cloned()
            .unwrap_or(json!(42));
        control.insert(
            "encoder_options".into(),
            json!(json!({"seed":seed,"diffusion_params":options}).to_string()),
        );
        if generate {
            let count = (height / 16)
                .max(1)
                .checked_mul((width / 16).max(1))
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| invalid("image token layout overflow"))?;
            let mut row = Vec::new();
            row.try_reserve_exact(
                count
                    .checked_add(2)
                    .ok_or_else(|| invalid("image layout overflow"))?,
            )
            .map_err(invalid)?;
            row.push(151652u32);
            row.resize(count + 1, 151655);
            row.push(151653);
            control.insert(
                "dynamic_input_ids".into(),
                json!(json!([row, row, row]).to_string()),
            );
        }
        let mut frames = request::segmented(control, segments)?;
        for frame in &mut frames {
            if frame.contains_key("vae_image") {
                frame.insert("seed".into(), seed.clone());
                frame.insert("vae_diffusion_params".into(), json!(options.to_string()));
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
    text_request::Parser::new(c.tokenizer)
        .map(Parser)
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "bagel.prepare_request",
        Arc::new(|v| Ok(Implementation::Transform(Arc::new(parser(v)?)))),
    )?;
    r.register_with_context(
        "bagel.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v)?),
                c,
            )
        }),
    )
}
