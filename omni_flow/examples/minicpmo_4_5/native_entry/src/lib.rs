//! MiniCPM prompt sentinels and Talker conditioning are example input semantics.
mod playback;
mod realtime;
mod realtime_request;
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
use omni_flow_compute_entry::{chat_request, sorted_identity_json, text_request, Error, Result};
use omni_flow_compute_entry_graph::{multimodal, request, RequestParser};
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    tokenizer: text_request::Config,
    unk_token_id: u32,
    tts_end_token_ids: Vec<u32>,
}
struct Parser {
    text: text_request::Parser,
    unk: u32,
    end: Vec<u32>,
    markers: regex::Regex,
}
#[derive(Clone)]
struct Media {
    kind: String,
    payload: Value,
    role: String,
}
fn object(v: Option<&Value>, label: &str) -> Result<Map<String, Value>> {
    match v {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(v) => v
            .as_object()
            .cloned()
            .ok_or_else(|| invalid(format!("{label} must be an object"))),
    }
}
fn hash(payload: &Value, kind: &str) -> Result<u64> {
    let value = multimodal::identity(payload)?;
    let raw = value
        .as_str()
        .map(str::to_owned)
        .unwrap_or_else(|| sorted_identity_json(&value));
    let mut h = Blake2bVar::new(8).unwrap();
    h.update(kind.as_bytes());
    h.update(&[0]);
    h.update(raw.as_bytes());
    let mut out = [0; 8];
    h.finalize_variable(&mut out).unwrap();
    Ok(u64::from_le_bytes(out) & 0x7fff_ffff_ffff_ffff)
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let mut r = request::raw_object(fields)?;
        let mods = match r.get("modalities") {
            None | Some(Value::Null) => vec![json!("text"), json!("audio")],
            Some(Value::String(s)) => vec![json!(s)],
            Some(Value::Array(a)) => a.clone(),
            _ => return Err(invalid("modalities must be a non-empty list")),
        };
        let mut modalities = Vec::new();
        for item in mods {
            let name = item
                .as_str()
                .ok_or_else(|| invalid("invalid output modality"))?
                .trim()
                .to_lowercase();
            if !["text", "audio"].contains(&name.as_str()) {
                return Err(invalid("unsupported output modality"));
            }
            if !modalities.contains(&name) {
                modalities.push(name);
            }
        }
        if modalities.is_empty() {
            return Err(invalid("modalities must be a non-empty list"));
        }
        let audio = modalities.iter().any(|s| s == "audio");
        let mut sampling = object(r.get("sampling_params"), "sampling_params")?;
        for (from, to) in [
            ("max_tokens", "max_new_tokens"),
            ("temperature", "temperature"),
            ("top_p", "top_p"),
            ("top_k", "top_k"),
            ("seed", "sampling_seed"),
            ("repetition_penalty", "repetition_penalty"),
        ] {
            if let Some(v) = r.get(from) {
                sampling.entry(to).or_insert(v.clone());
            }
        }
        for (k, v) in [
            ("max_new_tokens", json!(2048)),
            ("temperature", json!(0.)),
            ("top_p", json!(1.)),
            ("top_k", json!(-1)),
        ] {
            sampling.entry(k).or_insert(v);
        }
        if !sampling.contains_key("sampling_seed") {
            if let Some(v) = sampling.remove("seed") {
                sampling.insert("sampling_seed".into(), v);
            }
        }
        sampling.entry("sampling_seed").or_insert(json!(42));
        r.insert("sampling_params".into(), json!(sampling));
        let mut extra = object(r.get("input_extra_infos"), "input_extra_infos")?;
        extra.insert("output_modalities".into(), json!(modalities));
        extra.insert("audio_enabled".into(), json!(audio));
        let tts = object(
            r.get("tts_sampling_params")
                .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
                .or_else(|| extra.get("tts_sampling_params")),
            "tts_sampling_params",
        )?;
        for k in tts.keys() {
            if ![
                "temperature",
                "top_p",
                "top_k",
                "repetition_penalty",
                "win_size",
                "min_p",
                "tau_r",
                "seed",
            ]
            .contains(&k.as_str())
            {
                return Err(invalid(format!("unsupported tts_sampling_params: {k}")));
            }
        }
        extra.insert("tts_sampling_params".into(), json!(tts));
        if let Some(v) = r.get("codec_chunk_frames") {
            extra.insert("codec_chunk_frames".into(), v.clone());
        }
        r.insert("input_extra_infos".into(), json!(extra));
        r = chat_request::normalize(&r)?;
        let mut messages = chat_request::template_messages(&r)?
            .as_array()
            .cloned()
            .ok_or_else(|| invalid("messages must be a non-empty list"))?;
        if messages.is_empty() {
            return Err(invalid("messages must be a non-empty list"));
        }
        let mut media = HashMap::new();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for message in &mut messages {
            let m = message
                .as_object_mut()
                .ok_or_else(|| invalid("message must be an object"))?;
            let role = m
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned();
            if !["system", "user", "assistant", "tool"].contains(&role.as_str()) {
                return Err(invalid("unsupported message role"));
            }
            let content = m.get("content").cloned().unwrap_or(json!(""));
            let mut parts = String::new();
            match content {
                Value::String(s) => parts = s,
                Value::Null if m.contains_key("tool_calls") => (),
                Value::Array(chunks) => {
                    for c in chunks {
                        let kind = c["type"].as_str().unwrap_or("");
                        if kind == "text" {
                            parts.push_str(c["text"].as_str().unwrap_or(""));
                            continue;
                        }
                        let kind = kind.strip_suffix("_url").unwrap_or(kind);
                        if !["image", "video", "audio"].contains(&kind) {
                            return Err(invalid("unsupported content type"));
                        }
                        let payload = c
                            .get(format!("{kind}_url"))
                            .or_else(|| c.get(kind))
                            .filter(|v| !v.is_null())
                            .ok_or_else(|| invalid("media content is missing its payload"))?
                            .clone();
                        let index = counts.entry(kind.into()).or_default();
                        let marker = format!("__OMNI_MINICPMO_{}_{}__", kind.to_uppercase(), index);
                        *index += 1;
                        media.insert(
                            marker.clone(),
                            Media {
                                kind: kind.into(),
                                payload,
                                role: role.clone(),
                            },
                        );
                        parts.push_str(&marker);
                    }
                }
                _ => return Err(invalid("message content must be a string or list")),
            }
            m.insert("content".into(), json!(parts));
        }
        let mut kwargs = object(r.get("chat_template_kwargs"), "chat_template_kwargs")?;
        kwargs.insert("use_tts_template".into(), json!(audio));
        kwargs.insert("enable_thinking".into(), json!(false));
        let mut rendered = self.text.render_text(json!(messages), kwargs)?;
        if extra.get("history_continuation") == Some(&json!(true)) {
            rendered = format!("<|im_end|>\n{rendered}");
        }
        if audio && !rendered.contains("<|tts_bos|>") {
            return Err(invalid(
                "MiniCPM-o official chat template did not emit <|tts_bos|>",
            ));
        }
        let step = r
            .get("step")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or(json!(-1));
        let mut ids = Vec::new();
        let mut frames = Vec::new();
        let mut cursor = 0;
        let mut seen = HashSet::new();
        let mut reference = Value::Null;
        for found in self.markers.find_iter(&rendered) {
            let marker = found.as_str();
            let item = media
                .get(marker)
                .ok_or_else(|| invalid("chat template produced unknown marker"))?;
            if !seen.insert(marker) {
                return Err(invalid("chat template duplicated a media marker"));
            }
            ids.extend(self.text.encode(&rendered[cursor..found.start()])?);
            let mut frame=json!({"request_step":step,"pad_token_id":self.unk,"hash_id":hash(&item.payload,&item.kind)?,"modality_offset":ids.len(),"modality_source_length":1}).as_object().unwrap().clone();
            frame.insert(item.kind.clone(), item.payload.clone());
            frames.push(frame);
            if reference.is_null() && item.kind == "audio" && item.role == "system" {
                reference = item.payload.clone();
            }
            ids.push(json!(self.unk));
            cursor = found.end();
        }
        ids.extend(self.text.encode(&rendered[cursor..])?);
        if seen.len() != media.len() {
            return Err(invalid("chat template dropped multimodal markers"));
        }
        let mut sampling = object(r.get("sampling_params"), "sampling_params")?;
        sampling.insert("no_stop_trim".into(), json!(true));
        sampling.insert("skip_special_tokens".into(), json!(true));
        extra.insert(
            "talker_request_step".into(),
            r.get("talker_step")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or(json!(0)),
        );
        if reference.is_null() {
            reference = extra.get("reference_audio").cloned().unwrap_or(Value::Null)
        }
        extra.insert("reference_audio".into(), reference);
        extra.insert("prompt_token_count".into(), json!(ids.len()));
        extra.insert("tts_end_token_ids".into(), json!(self.end));
        let count = |k: &str| counts.get(k).copied().unwrap_or(0);
        frames.push(json!({"request_step":step,"full_text_ids":ids,"modality_count":media.len(),"image_count":count("image"),"video_count":count("video"),"visual_count":count("image")+count("video"),"audio_count":count("audio"),"max_new_tokens":sampling["max_new_tokens"],"sampling_params":json!(sampling).to_string(),"input_extra_infos":json!(extra).to_string()}).as_object().unwrap().clone());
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
        text: text_request::Parser::new(c.tokenizer)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?,
        unk: c.unk_token_id,
        end: c.tts_end_token_ids,
        markers: regex::Regex::new(r"__OMNI_MINICPMO_(IMAGE|VIDEO|AUDIO)_(\d+)__").unwrap(),
    })
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    playback::register(r)?;
    realtime::register(r)?;
    realtime_request::register(r)?;
    r.register(
        "minicpmo.prepare_request",
        Arc::new(|v| Ok(Implementation::Transform(Arc::new(parser(v)?)))),
    )?;
    r.register_with_context(
        "minicpmo.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v)?),
                c,
            )
        }),
    )
}
