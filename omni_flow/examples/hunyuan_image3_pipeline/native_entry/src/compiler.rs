//! Structured serving prompt compiler. Checkpoint assets are immutable inputs.
use super::{invalid, Result};
use omni_flow_compute_entry::tokenizer::RequestCodec;
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Value};
use std::sync::Arc;
struct Compiler {
    codec: RequestCodec,
    assets: Value,
}
struct Output {
    rows: Vec<Vec<u32>>,
    segments: Vec<Value>,
}
impl Compiler {
    fn token(&self, name: &str) -> Result<u32> {
        self.assets["ids"][name]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| invalid("missing structured token id"))
    }
    fn text(&self, out: &mut Output, text: &str, masked: bool) -> Result<()> {
        let ids: Vec<u32> = serde_json::from_value(
            self.codec
                .process(&json!({"text":text,"add_special_tokens":false}))
                .map_err(|_| invalid("structured text encoding failed"))?["input_ids"]
                .clone(),
        )
        .map_err(|_| invalid("invalid encoded ids"))?;
        let cfg = self.token("cfg")?;
        for (index, row) in out.rows.iter_mut().enumerate() {
            if masked && index > 0 {
                row.extend(std::iter::repeat_n(cfg, ids.len()));
            } else {
                row.extend_from_slice(&ids)
            }
        }
        Ok(())
    }
    fn append(out: &mut Output, ids: &[u32]) {
        for row in &mut out.rows {
            row.extend_from_slice(ids);
        }
    }
    fn image(
        &self,
        out: &mut Output,
        info: &Value,
        kind: &str,
        timestep: bool,
        joint: bool,
    ) -> Result<()> {
        let number = |key: &str| {
            info[key]
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|n| *n > 0)
                .ok_or_else(|| invalid("invalid image grid"))
        };
        let vh = number("vae_token_h")?;
        let vw = number("vae_token_w")?;
        let vit = number("vit_token_count")?;
        let vae = vh
            .checked_mul(vw)
            .ok_or_else(|| invalid("image grid overflow"))?;
        let pad = self.token("img")?;
        let boi = self.token("boi")?;
        let eoi = self.token("eoi")?;
        let mut meta = vec![boi];
        if kind != "vit" {
            let base = info["base_size"]
                .as_u64()
                .ok_or_else(|| invalid("missing image base size"))?;
            let size = self.assets["sizes"][base.to_string()]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("unknown image size token"))?;
            let index = info["ratio_index"]
                .as_u64()
                .ok_or_else(|| invalid("missing image ratio"))? as usize;
            let ratio = self.assets["ratios"][index]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or_else(|| invalid("unknown ratio token"))?;
            meta.extend([size, ratio]);
            if timestep {
                meta.push(self.token("timestep")?);
            }
        }
        Self::append(out, &meta);
        let start = out.rows[0].len();
        let length = if kind == "vit" { vit } else { vae };
        for row in &mut out.rows {
            row.try_reserve(length)
                .map_err(|_| invalid("image row allocation failed"))?;
            row.extend(std::iter::repeat_n(pad, length));
        }
        let vae_end = out.rows[0].len();
        if kind == "vae_vit" {
            Self::append(out, &[self.token("joint_img_sep")?]);
            let vit_start = out.rows[0].len();
            for row in &mut out.rows {
                row.try_reserve(vit)
                    .map_err(|_| invalid("image row allocation failed"))?;
                row.extend(std::iter::repeat_n(pad, vit));
            }
            let end = out.rows[0].len();
            if joint {
                out.segments.push(json!({"kind":"cond_joint_image","start":start,"end":end,"vae_start":start,"vae_end":vae_end,"vit_start":vit_start,"vit_end":end,"vae_token_h":vh,"vae_token_w":vw,"vit_token_h":1,"vit_token_w":vit}));
            } else {
                out.segments.push(json!({"kind":"cond_vae_image","start":start,"end":vae_end,"token_h":vh,"token_w":vw}));
                out.segments.push(json!({"kind":"cond_vit_image","start":vit_start,"end":end,"token_h":1,"token_w":vit}));
            }
        } else {
            out.segments.push(json!({"kind":if kind=="vae"{"cond_vae_image"}else{"cond_vit_image"},"start":start,"end":vae_end,"token_h":if kind=="vae"{vh}else{1},"token_w":if kind=="vae"{vw}else{vit}}));
        }
        Self::append(out, &[eoi]);
        Ok(())
    }
    fn cot(&self, out: &mut Output, text: &str) -> Result<()> {
        for (start, end) in [("<think>", "</think>"), ("<recaption>", "</recaption>")] {
            if let (Some(a), Some(b)) = (text.find(start), text.find(end)) {
                if b >= a + start.len() {
                    self.cot(out, &text[..a])?;
                    self.text(out, start, false)?;
                    self.text(out, &text[a + start.len()..b], true)?;
                    self.text(out, end, false)?;
                    return self.cot(out, &text[b + end.len()..]);
                }
            }
        }
        self.text(out, text, true)
    }
    fn compile(&self, v: Value) -> Result<Value> {
        let cfg = v["cfg_factor"]
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|n| *n > 0)
            .ok_or_else(|| invalid("cfg_factor must be positive"))?;
        let mut rows = Vec::new();
        rows.try_reserve(cfg)
            .map_err(|_| invalid("CFG row allocation failed"))?;
        let bos = self.token("bos")?;
        for _ in 0..cfg {
            rows.push(vec![bos]);
        }
        let mut out = Output {
            rows,
            segments: vec![],
        };
        let sep = self.assets["separator"]
            .as_str()
            .ok_or_else(|| invalid("conversation separator required"))?;
        if let Some(system) = v["system_prompt"].as_str().filter(|s| !s.is_empty()) {
            self.text(&mut out, system, false)?;
            self.text(&mut out, sep, false)?;
        }
        let user = self.assets["user_prefix"]
            .as_str()
            .ok_or_else(|| invalid("user prefix required"))?;
        let images = v["images"]
            .as_array()
            .ok_or_else(|| invalid("image metadata must be an array"))?;
        let assistant_images = v["cond_as_assistant_turn"] == true && !images.is_empty();
        let image_prefix = if assistant_images {
            self.assets["assistant_prefix"]
                .as_str()
                .ok_or_else(|| invalid("assistant prefix required"))?
        } else {
            user
        };
        self.text(&mut out, image_prefix, false)?;
        let kind = v["cond_image_type"].as_str().unwrap_or("vae_vit");
        if !["vae", "vit", "vae_vit"].contains(&kind) {
            return Err(invalid("unsupported conditioning image type"));
        }
        for (index, image) in images.iter().enumerate() {
            let begin = out.segments.len();
            self.image(
                &mut out,
                image,
                kind,
                v["cond_timestep"] == true,
                v["joint"] == true,
            )?;
            for segment in &mut out.segments[begin..] {
                segment["source_index"] = json!(index);
            }
        }
        if assistant_images {
            self.text(&mut out, sep, false)?;
            self.text(&mut out, user, false)?;
        }
        self.text(
            &mut out,
            v["prompt"]
                .as_str()
                .ok_or_else(|| invalid("prompt required"))?,
            true,
        )?;
        self.text(&mut out, sep, false)?;
        let assistant = self.assets["assistant_prefix"]
            .as_str()
            .ok_or_else(|| invalid("assistant prefix required"))?;
        let generate = v["mode"] == "gen_image";
        if generate {
            self.text(&mut out, assistant, false)?;
            if let Some(cot) = v["cot_text"].as_str().filter(|s| !s.is_empty()) {
                self.cot(&mut out, cot)?;
            }
            self.text(&mut out, "<answer>", false)?;
            let gen = &v["generation"];
            let meta = json!({"vae_token_h":gen["token_height"],"vae_token_w":gen["token_width"],"vit_token_count":1,"base_size":gen["base_size"],"ratio_index":gen["ratio_index"]});
            self.image(&mut out, &meta, "vae", true, false)?;
            let segment = out.segments.last_mut().unwrap();
            segment["kind"] = json!("gen_trailing");
            self.text(&mut out, "</answer>", false)?;
            self.text(&mut out, sep, false)?;
        } else {
            let bot = v["bot_task"].as_str().unwrap_or("auto");
            let prefix = match bot {
                "auto" => assistant.to_owned(),
                "image" => String::new(),
                "think" => format!("{assistant}<think>"),
                "recaption" => format!("{assistant}<recaption>"),
                _ => return Err(invalid("unsupported assistant task")),
            };
            self.text(&mut out, &prefix, false)?;
        }
        let pad = self.token("pad")?;
        for row in &mut out.rows {
            while row.last() == Some(&pad) {
                row.pop();
            }
        }
        Ok(json!({"rows":out.rows,"segments":out.segments}))
    }
}
impl Transform for Compiler {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        self.compile(v)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "hunyuan.compile_prompt",
        Arc::new(|assets| {
            let source = assets["tokenizer_json"].as_str().ok_or_else(|| {
                omni_flow_control::Error::Protocol("tokenizer JSON required".into())
            })?;
            let codec = RequestCodec::new(source, None, None)
                .map_err(omni_flow_control::Error::Protocol)?;
            Ok(Implementation::Transform(Arc::new(Compiler {
                codec,
                assets,
            })))
        }),
    )
}
