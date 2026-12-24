//! Prompt size suffix and graph routing gates are model input semantics.
use super::replay_token::{PositionedReplaySegment, ReplaySegment};
use omni_flow_compute_entry::{text_request, Error, Result};
use omni_flow_compute_entry_graph::{
    multimodal::{self, Tokens},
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
    modality_tokens: Tokens,
}
struct Parser {
    text: text_request::Parser,
    tokens: Tokens,
}
fn truthy(v: Option<&Value>) -> bool {
    match v {
        None | Some(Value::Null) => false,
        Some(Value::Bool(v)) => *v,
        Some(Value::Number(v)) => v.as_f64() != Some(0.),
        Some(Value::String(v)) => !v.is_empty(),
        Some(Value::Array(v)) => !v.is_empty(),
        Some(Value::Object(v)) => !v.is_empty(),
    }
}
const REPLAY_SENTINEL_PREFIX: &str = "__OMNI_LONGCAT_REPLAY_";
const REPLAY_SENTINEL_SUFFIX: &str = "__";

fn extract_replay_token(part: &Value) -> Option<&str> {
    let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
    if kind == "replay_token" {
        return part.get("replay_token").and_then(Value::as_str);
    }
    if kind == "omni_event"
        && matches!(
            part.get("name").and_then(Value::as_str),
            Some("replay_token" | "replay_token_i" | "replay_token_a")
        )
    {
        return part.get("data").and_then(Value::as_str);
    }
    if matches!(kind, "image" | "image_url" | "audio" | "audio_url" | "input_audio") {
        return part.get("replay_token").and_then(Value::as_str);
    }
    None
}

/// Replace replay-token parts inside `messages` with unique ASCII sentinels
/// before invoking the shared text/multimodal template renderer.
fn extract_replay_segments_from_request(
    fields: &mut Map<String, Value>,
) -> Result<Vec<(String, ReplaySegment)>> {
    let Some(raw) = fields.get("input_request").cloned() else {
        return Ok(Vec::new());
    };
    let mut req_val = match raw {
        Value::String(s) => serde_json::from_str::<Value>(&s)
            .map_err(|e| invalid(format!("invalid request JSON: {e}")))?,
        other => other,
    };
    let Some(req_obj) = req_val.as_object_mut() else {
        return Ok(Vec::new());
    };
    let Some(messages) = req_obj.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(Vec::new());
    };
    let mut extracted: Vec<(String, ReplaySegment)> = Vec::new();
    for message in messages.iter_mut() {
        let Some(msg_obj) = message.as_object_mut() else {
            continue;
        };
        let is_assistant = msg_obj.get("role").and_then(Value::as_str) == Some("assistant");
        let mut msg_level_replay: Option<String> = None;
        if is_assistant {
            if let Some(rt) = msg_obj.remove("replay_token") {
                if let Some(s) = rt.as_str().filter(|s| !s.is_empty()) {
                    msg_level_replay = Some(s.to_owned());
                }
            }
        }
        if let Some(content) = msg_obj.get_mut("content") {
            if let Some(parts) = content.as_array_mut() {
                let mut new_parts = Vec::with_capacity(parts.len());
                for part in std::mem::take(parts) {
                    if let Some(raw_token) = extract_replay_token(&part) {
                        let segment = ReplaySegment::decode(raw_token).map_err(invalid)?;
                        let sentinel = format!(
                            "{REPLAY_SENTINEL_PREFIX}{}{REPLAY_SENTINEL_SUFFIX}",
                            extracted.len()
                        );
                        extracted.push((sentinel.clone(), segment));
                        new_parts.push(json!({"type": "text", "text": sentinel}));
                    } else if is_assistant
                        && matches!(
                            part.get("type").and_then(Value::as_str),
                            Some("image" | "image_url" | "audio" | "audio_url")
                        )
                        && msg_level_replay.is_some()
                    {
                        // Message-level replay_token supersedes lossy rendered media URL
                        // in the same assistant turn.
                        continue;
                    } else {
                        new_parts.push(part);
                    }
                }
                if let Some(raw_token) = msg_level_replay.take() {
                    let segment = ReplaySegment::decode(&raw_token).map_err(invalid)?;
                    let sentinel = format!(
                        "{REPLAY_SENTINEL_PREFIX}{}{REPLAY_SENTINEL_SUFFIX}",
                        extracted.len()
                    );
                    extracted.push((sentinel.clone(), segment));
                    new_parts.push(json!({"type": "text", "text": sentinel}));
                }
                // Collapse assistant message parts into one string so chat_tmp.jinja
                // renders `msg.content` verbatim (assistant branch expects a string).
                if is_assistant
                    && new_parts.iter().all(|p| {
                        matches!(p.get("type").and_then(Value::as_str), Some("text" | "input_text"))
                    })
                {
                    let mut joined = String::new();
                    for p in &new_parts {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            joined.push_str(t);
                        }
                    }
                    *content = Value::String(joined);
                } else {
                    *parts = new_parts;
                }
            } else if let Some(raw_token) = msg_level_replay.take() {
                let segment = ReplaySegment::decode(&raw_token).map_err(invalid)?;
                let sentinel = format!(
                    "{REPLAY_SENTINEL_PREFIX}{}{REPLAY_SENTINEL_SUFFIX}",
                    extracted.len()
                );
                extracted.push((sentinel.clone(), segment));
                let existing = content.as_str().unwrap_or("");
                *content = Value::String(format!("{existing}{sentinel}"));
            }
        }
    }
    if !extracted.is_empty() {
        fields.insert("input_request".into(), req_val);
    }
    Ok(extracted)
}

/// Build `multimodal::frames` while replay sentinels are still placeholders
/// (so generated `<longcat_img_pad>` / `<longcat_audio_pad>` inside replay
/// tokens are NOT treated as external encoder payloads!), then splice the exact
/// replay token sequences into `full_text_ids` and shift any subsequent encoder
/// `modality_offset`s by the exact token-length delta.
fn splice_replay_segments_into_frames(
    parser: &text_request::Parser,
    frames: &mut [Map<String, Value>],
    extracted: Vec<(String, ReplaySegment)>,
) -> Result<Vec<PositionedReplaySegment>> {
    if extracted.is_empty() {
        return Ok(Vec::new());
    }
    let last_frame = frames
        .last_mut()
        .ok_or_else(|| invalid("missing terminal prompt frame"))?;
    let full_text_ids = last_frame
        .get("full_text_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("missing full_text_ids in prompt frame"))?;
    let mut sentinel_tokens: HashMap<Vec<u32>, usize> = HashMap::new();
    let mut segments: Vec<Option<ReplaySegment>> = Vec::with_capacity(extracted.len());
    for (index, (sentinel, segment)) in extracted.into_iter().enumerate() {
        let encoded = parser.encode(&sentinel)?;
        let seq: Vec<u32> = encoded
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or_else(|| invalid("invalid replay sentinel token id"))
            })
            .collect::<Result<_>>()?;
        if seq.is_empty() {
            return Err(invalid("replay sentinel encoded to empty token sequence"));
        }
        sentinel_tokens.insert(seq, index);
        segments.push(Some(segment));
    }
    let original: Vec<u32> = full_text_ids
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| invalid("invalid prompt token id"))
        })
        .collect::<Result<_>>()?;
    let mut rewritten: Vec<Value> = Vec::with_capacity(original.len());
    let mut positioned: Vec<PositionedReplaySegment> = Vec::new();
    // Map each original token index `orig_idx` -> new index in `rewritten`.
    let mut index_map: Vec<usize> = vec![0; original.len() + 1];
    let mut cursor = 0usize;
    while cursor < original.len() {
        index_map[cursor] = rewritten.len();
        let mut matched: Option<(usize, usize)> = None;
        for (seq, &seg_idx) in &sentinel_tokens {
            if original[cursor..].starts_with(seq) {
                matched = Some((seq.len(), seg_idx));
                break;
            }
        }
        if let Some((seq_len, seg_idx)) = matched {
            let segment = segments[seg_idx]
                .take()
                .ok_or_else(|| invalid("duplicate replay sentinel in rendered prompt"))?;
            let offset = rewritten.len();
            let all_ids = segment.all_token_ids();
            let length = all_ids.len();
            for id in all_ids {
                rewritten.push(json!(id));
            }
            positioned.push(PositionedReplaySegment {
                offset,
                length,
                segment,
            });
            for step in 1..seq_len {
                index_map[cursor + step] = rewritten.len();
            }
            cursor += seq_len;
        } else {
            rewritten.push(json!(original[cursor]));
            cursor += 1;
        }
    }
    index_map[original.len()] = rewritten.len();
    if segments.iter().any(Option::is_some) {
        return Err(invalid("chat template dropped a replay_token sentinel"));
    }
    let frame_count = frames.len();
    for frame in &mut frames[..frame_count - 1] {
        if let Some(old_offset) = frame
            .get("modality_offset")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
        {
            let new_offset = *index_map
                .get(old_offset)
                .ok_or_else(|| invalid("modality_offset outside rendered prompt"))?;
            frame.insert("modality_offset".into(), json!(new_offset));
        }
    }
    frames[frame_count - 1].insert("full_text_ids".into(), Value::Array(rewritten));
    Ok(positioned)
}

impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let extracted = extract_replay_segments_from_request(&mut fields)?;
        let mut prepared = self.text.prepare(fields, true)?;
        let raw = prepared
            .request
            .get("input_extra_infos")
            .cloned()
            .unwrap_or(json!({}));
        let mut extra = match raw {
            Value::String(s) => serde_json::from_str(&s).unwrap_or(json!({})),
            v => v,
        };
        if !extra.is_object() {
            extra = json!({});
        }
        let image = truthy(extra.get("gen_image"));
        let audio = truthy(extra.get("gen_audio"));
        let mut replay_prefix_ids: Vec<i64> = Vec::new();
        if image
            && !truthy(prepared.request.get("raw_text"))
            && truthy(extra.get("token_w"))
            && truthy(extra.get("token_h"))
        {
            let integer = |k: &str| -> Result<i64> {
                extra[k]
                    .as_i64()
                    .or_else(|| extra[k].as_str().and_then(|s| s.parse().ok()))
                    .ok_or_else(|| invalid(format!("{k} must be an integer")))
            };
            let w = integer("token_w")?;
            let h = integer("token_h")?;
            let ids = prepared
                .fields
                .get_mut("full_text_ids")
                .unwrap()
                .as_array_mut()
                .unwrap();
            if let Some(last) = ids.pop() {
                let size_ids = self.text.encode(&format!(
                    "<longcat_img_token_size>{w} {h}</longcat_img_token_size>"
                ))?;
                for id in &size_ids {
                    if let Some(v) = id.as_i64() {
                        replay_prefix_ids.push(v);
                    }
                }
                if let Some(v) = last.as_i64() {
                    replay_prefix_ids.push(v);
                }
                ids.extend(size_ids);
                ids.push(last);
                let mut sampling: Value =
                    serde_json::from_str(prepared.fields["sampling_params"].as_str().unwrap())
                        .map_err(invalid)?;
                let old = sampling["max_new_tokens"]
                    .as_i64()
                    .ok_or_else(|| invalid("max_new_tokens exceeds signed integer range"))?;
                let max = old
                    .checked_add(w)
                    .filter(|v| *v >= 0)
                    .ok_or_else(|| invalid("image token budget overflow"))?;
                sampling["max_new_tokens"] = json!(max);
                prepared.fields.insert("max_new_tokens".into(), json!(max));
                prepared
                    .fields
                    .insert("sampling_params".into(), json!(sampling.to_string()));
            }
        } else if audio && !truthy(prepared.request.get("raw_text")) {
            if let Some(last) = prepared
                .fields
                .get("full_text_ids")
                .and_then(Value::as_array)
                .and_then(|ids| ids.last())
                .and_then(Value::as_i64)
            {
                replay_prefix_ids.push(last);
            }
        }
        let mut extra_modified = false;
        if !replay_prefix_ids.is_empty() {
            extra
                .as_object_mut()
                .unwrap()
                .insert("_longcat_replay_prefix_ids".into(), json!(replay_prefix_ids));
            extra_modified = true;
        }
        if extra_modified {
            prepared
                .fields
                .insert("input_extra_infos".into(), json!(extra.to_string()));
        }
        let mut frames = multimodal::frames(prepared, &self.tokens)?;
        let positioned = splice_replay_segments_into_frames(&self.text, &mut frames, extracted)?;
        if !positioned.is_empty() {
            let hash_overrides: Vec<Value> = positioned
                .iter()
                .map(|seg| {
                    json!({
                        "offset": seg.offset,
                        "hash_ids": seg.segment.content_hash_ids(),
                    })
                })
                .collect();
            let extra_map = extra.as_object_mut().unwrap();
            extra_map.insert("omni_input_hash_overrides".into(), json!(hash_overrides));
            extra_map.insert("longcat_replay_segments".into(), json!(positioned));
            frames
                .last_mut()
                .unwrap()
                .insert("input_extra_infos".into(), json!(extra.to_string()));
        }
        frames.last_mut().unwrap().insert(
            if image {
                "llm_img_gate"
            } else if audio {
                "llm_aud_gate"
            } else {
                "llm_text_gate"
            }
            .into(),
            json!(true),
        );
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
    c.modality_tokens
        .validate()
        .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
    Ok(Parser {
        text: text_request::Parser::new(c.tokenizer)
            .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?,
        tokens: c.modality_tokens,
    })
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "longcat_next.prepare_request",
        Arc::new(|v| Ok(Implementation::Transform(Arc::new(parser(v)?)))),
    )?;
    r.register_with_context(
        "longcat_next.parse_request",
        Arc::new(|v, c| {
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(parser(v)?),
                c,
            )
        }),
    )
}
