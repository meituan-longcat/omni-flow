//! Common wire adapters for policies which assemble their own token layout.
use omni_flow_compute_entry::{chat_request, Error, Result};
use serde_json::{json, Map, Value};
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
pub fn object(mut fields: Map<String, Value>) -> Result<Map<String, Value>> {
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
    chat_request::normalize(&request)
}
pub fn reject_tools(request: &Map<String, Value>) -> Result<()> {
    if request
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|v| !v.is_empty())
    {
        return Err(invalid("this output protocol does not support tools"));
    }
    Ok(())
}
pub fn controls(request: &Map<String, Value>, ids: Value) -> Result<Map<String, Value>> {
    controls_with_projection(request, ids, project_controls)
}
fn project_controls(ids: Value, step: i64, max: u64, sampling: &Value, extra: &Value) -> Map<String, Value> {
    let Value::Object(mut fields) = json!({"full_text_ids":null,"modality_count":0,"image_count":0,"video_count":0,"audio_count":0,
        "request_step":step,"max_new_tokens":max,"sampling_params":sampling.to_string(),"input_extra_infos":extra.to_string()})
    else { unreachable!("request controls are an object") };
    fields.insert("full_text_ids".into(), ids);
    fields
}
fn controls_with_projection(
    request: &Map<String, Value>,
    ids: Value,
    project: impl FnOnce(Value, i64, u64, &Value, &Value) -> Map<String, Value>,
) -> Result<Map<String, Value>> {
    let sampling = &request["sampling_params"];
    let max = sampling
        .get("max_new_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| invalid("max_new_tokens must be a nonnegative integer"))?;
    let step = request
        .get("step")
        .filter(|v| !v.is_null())
        .or_else(|| sampling.get("step"))
        .filter(|v| !v.is_null());
    let step = match step {
        None => -1,
        Some(v) => v
            .as_i64()
            .ok_or_else(|| invalid("step must be an integer"))?,
    };
    let extra = request
        .get("input_extra_infos")
        .cloned()
        .unwrap_or(json!({}));
    let mut result = project(ids, step, max, sampling, &extra);
    if let Some(d) = request
        .get("diffusion_params")
        .filter(|v| v.as_object().is_some_and(|m| !m.is_empty()))
    {
        result.insert("diffusion_params".into(), json!(d.to_string()));
    }
    Ok(result)
}
pub fn timestamp_flag(request: &Map<String, Value>) -> Result<bool> {
    match request
        .get("return_timestamps")
        .filter(|v| !v.is_null())
        .or_else(|| {
            request
                .get("input_extra_infos")
                .and_then(|v| v.get("return_timestamps"))
        })
        .filter(|v| !v.is_null())
    {
        None => Ok(false),
        Some(v) => v
            .as_bool()
            .ok_or_else(|| invalid("return_timestamps must be a JSON boolean")),
    }
}
pub fn audio_attachments(request: &Map<String, Value>) -> Result<Vec<Value>> {
    let mut audio = vec![];
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("messages must be a JSON array"))?;
    for message in messages {
        if let Some(parts) = message.get("content").and_then(Value::as_array) {
            for part in parts {
                match part.get("type").and_then(Value::as_str) {
                    Some("audio_url" | "input_audio" | "audio") => {
                        let v = part
                            .get("audio_url")
                            .or_else(|| part.get("input_audio"))
                            .or_else(|| part.get("audio"))
                            .filter(|v| !v.is_null())
                            .ok_or_else(|| invalid("audio content requires a payload"))?;
                        audio.push(v.clone());
                    }
                    Some("text" | "input_text") => {}
                    _ => return Err(invalid("audio request does not support this content type")),
                }
            }
        }
    }
    Ok(audio)
}
/// A single audio placeholder is expanded by the acoustic encoder, which owns
/// the actual text/acoustic embedding layout. No tokenizer is needed at Entry.
pub fn audio_placeholder(
    request: Map<String, Value>,
    token: u32,
) -> Result<Vec<Map<String, Value>>> {
    let audio = audio_attachments(&request)?;
    if audio.len() != 1 {
        return Err(invalid(
            "audio placeholder requires exactly one audio attachment",
        ));
    }
    let fields = controls(&request, json!([token]))?;
    let mut result = super::multimodal::frames(
        omni_flow_compute_entry::text_request::Prepared {
            fields,
            request: request.clone(),
            media: std::collections::HashMap::from([("audio".into(), audio)]),
        },
        &super::multimodal::Tokens {
            image: vec![],
            video: vec![],
            audio: vec![token],
        },
    )?;
    result
        .last_mut()
        .ok_or_else(|| invalid("audio placeholder produced no control frame"))?
        .insert("return_timestamps".into(), json!(timestamp_flag(&request)?));
    Ok(result)
}
/// An explicit encoder span supports multiple representations of one payload.
/// Token identity alone cannot distinguish VAE and ViT views of the same image.
pub struct Segment {
    pub kind: String,
    pub start: usize,
    pub end: usize,
    pub payload: Value,
    pub output_fields: Vec<String>,
}
pub fn segmented(
    mut control: Map<String, Value>,
    segments: Vec<Segment>,
) -> Result<Vec<Map<String, Value>>> {
    let ids = control
        .get("full_text_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("full_text_ids must be an array"))?;
    let extra: Value = serde_json::from_str(
        control
            .get("input_extra_infos")
            .and_then(Value::as_str)
            .unwrap_or("{}"),
    )
    .map_err(invalid)?;
    let diffusion: Value = serde_json::from_str(
        control
            .get("diffusion_params")
            .and_then(Value::as_str)
            .unwrap_or("{}"),
    )
    .map_err(invalid)?;
    let mut frames = vec![];
    let mut end = 0;
    for s in segments {
        if s.start < end || s.end <= s.start || s.end > ids.len() {
            return Err(invalid("invalid or overlapping encoder segment"));
        }
        let token = ids[s.start]
            .as_u64()
            .filter(|v| *v <= u32::MAX as u64)
            .ok_or_else(|| invalid("pad token must be uint32"))?;
        if ids[s.start..s.end]
            .iter()
            .any(|v| v.as_u64() != Some(token))
        {
            return Err(invalid("encoder segment contains mixed placeholder tokens"));
        }
        end = s.end;
        let hash = super::multimodal::content_hash(
            &json!({"version":"modality-content-v1","modality":s.kind,
            "pad_token_id":token,"payload":s.payload,"input_extra_infos":extra,"diffusion_params":diffusion}),
        )?;
        let mut frame=json!({"modality_offset":s.start,"modality_source_length":s.end-s.start,"pad_token_id":token,"hash_id":hash}).as_object().unwrap().clone();
        for key in s.output_fields {
            frame.insert(key, s.payload.clone());
        }
        frames.push(frame);
    }
    control.insert("modality_count".into(), json!(frames.len()));
    frames.push(control);
    Ok(frames)
}

/// Same encoder-span framing as `segmented`, but keeps `full_text_ids` as a
/// native `Vec<u32>` without boxing every token into `serde_json::Value`.
pub fn segmented_typed(
    mut control: Map<String, Value>,
    ids: Vec<u32>,
    segments: Vec<Segment>,
) -> Result<Vec<super::ParsedColumns>> {
    let extra: Value = serde_json::from_str(
        control
            .get("input_extra_infos")
            .and_then(Value::as_str)
            .unwrap_or("{}"),
    )
    .map_err(invalid)?;
    let diffusion: Value = serde_json::from_str(
        control
            .get("diffusion_params")
            .and_then(Value::as_str)
            .unwrap_or("{}"),
    )
    .map_err(invalid)?;
    let mut frames = Vec::with_capacity(segments.len() + 1);
    let mut end = 0;
    for s in segments {
        if s.start < end || s.end <= s.start || s.end > ids.len() {
            return Err(invalid("invalid or overlapping encoder segment"));
        }
        let token = ids[s.start];
        if ids[s.start..s.end].iter().any(|&v| v != token) {
            return Err(invalid("encoder segment contains mixed placeholder tokens"));
        }
        end = s.end;
        let hash = super::multimodal::content_hash(
            &json!({"version":"modality-content-v1","modality":s.kind,
            "pad_token_id":token,"payload":s.payload,"input_extra_infos":extra,"diffusion_params":diffusion}),
        )?;
        let mut frame = json!({"modality_offset":s.start,"modality_source_length":s.end-s.start,"pad_token_id":token,"hash_id":hash})
            .as_object()
            .unwrap()
            .clone();
        for key in s.output_fields {
            frame.insert(key, s.payload.clone());
        }
        frames.push(super::ParsedColumns {
            fields: frame,
            token_ids: None,
        });
    }
    control.insert("modality_count".into(), json!(frames.len()));
    control.shift_remove("full_text_ids");
    frames.push(super::ParsedColumns {
        fields: control,
        token_ids: Some(ids),
    });
    Ok(frames)
}
/// File-contract helpers run only on the native blocking IO lane.
pub fn local_path(value: &str, directory: bool) -> Result<String> {
    let path = if value == "~" || value.starts_with("~/") {
        std::path::PathBuf::from(
            std::env::var_os("HOME")
                .ok_or_else(|| invalid("HOME is unavailable for path expansion"))?,
        )
        .join(value.strip_prefix("~/").unwrap_or(""))
    } else {
        std::path::PathBuf::from(value)
    };
    if value.is_empty()
        || if directory {
            !path.is_dir()
        } else {
            !path.is_file()
        }
    {
        return Err(invalid(format!(
            "input {} does not exist: {value}",
            if directory { "directory" } else { "file" }
        )));
    }
    path.canonicalize()
        .map_err(invalid)?
        .into_os_string()
        .into_string()
        .map_err(|_| invalid("input path is not UTF-8"))
}
pub fn timed_video_frame(request: Value) -> Result<Vec<Map<String, Value>>> {
    let started = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(invalid)?
        .as_nanos();
    let started = u64::try_from(started).map_err(invalid)?;
    Ok(vec![
        json!({"normalized_request":json!({"request":request,"started_ns":started}).to_string(),
        "hash_id":super::multimodal::affinity_key(&request)?})
        .as_object()
        .unwrap()
        .clone(),
    ])
}
pub fn raw_object(mut fields: Map<String, Value>) -> Result<Map<String, Value>> {
    let raw = fields.remove("input_request").unwrap_or(json!(fields));
    let raw = match raw {
        Value::String(s) => serde_json::from_str(&s).map_err(invalid)?,
        v => v,
    };
    raw.as_object()
        .cloned()
        .ok_or_else(|| invalid("input_request must be a JSON object"))
}

/// Project a closed business schema from a raw graph or normalized Chat request.
/// Only transport metadata and empty Chat defaults may be discarded. Unknown
/// business fields and unsupported nonempty Chat controls remain errors.
pub fn strict_business_object(fields: Map<String, Value>, allowed: &[&str]) -> Result<Map<String, Value>> {
    let mut raw = raw_object(fields)?;
    let seed = raw.get("seed").cloned();
    let mut result = Map::new();
    for key in allowed {
        if let Some(value) = raw.remove(*key) { result.insert((*key).to_owned(), value); }
    }
    for (key, value) in raw {
        let transport_or_default = match key.as_str() {
            "model" | "graph_name" | "metadata" | "timeout" => true,
            "messages" => value.as_array().is_some_and(|rows| rows.is_empty()
                || (rows.len() == 1 && rows[0] == json!({"role":"user","content":""}))),
            "sampling_params" => value.as_object().is_some_and(|params| params.iter().all(|(key, value)|
                key == "sampling_seed" && allowed.contains(&"seed") && seed.as_ref() == Some(value))),
            "input_extra_infos" | "extra_body" => value.as_object().is_some_and(Map::is_empty),
            "chat_template_kwargs" => value.as_object().is_some_and(|params| params.iter().all(|(key,value)|
                (key == "tools" && (value.is_null() || value.as_array().is_some_and(Vec::is_empty)))
                    || (key == "tool_choice" && value == "none"))),
            "tools" => value.is_null() || value.as_array().is_some_and(Vec::is_empty),
            "tool_choice" => value.is_null() || value == "none",
            _ => false,
        };
        if !transport_or_default { return Err(invalid(format!("unsupported business field: {key}"))); }
    }
    Ok(result)
}

/// Shared schema constraints for streaming video generation requests.
#[derive(Clone, Copy, Debug)]
pub struct VideoCommonSpec {
    pub default_frames: u64,
    pub min_frames: u64,
    pub max_frames: u64,
    pub default_fps: f64,
    pub default_seed: u64,
    pub max_prompt_chars: usize,
}

/// Validated common fields shared by streaming video generation models.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoCommonFields {
    pub prompt: String,
    pub num_frames: u64,
    pub fps: f64,
    pub seed: u64,
    pub interactive: bool,
    pub generation_id: String,
}

pub fn optional_string(map: &Map<String, Value>, key: &str) -> Result<String> {
    match map.get(key) {
        None => Ok(String::new()),
        Some(value) => value
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| invalid("prompt and input paths must be strings")),
    }
}

pub fn parse_common_video_fields(
    fields: &Map<String, Value>,
    spec: VideoCommonSpec,
) -> Result<VideoCommonFields> {
    let num_frames = fields
        .get("num_frames")
        .cloned()
        .unwrap_or_else(|| json!(spec.default_frames))
        .as_u64()
        .filter(|v| *v >= spec.min_frames && *v <= spec.max_frames)
        .ok_or_else(|| invalid("num_frames must be an integer in range"))?;
    let seed = fields
        .get("seed")
        .cloned()
        .unwrap_or_else(|| json!(spec.default_seed))
        .as_u64()
        .filter(|v| *v <= i64::MAX as u64)
        .ok_or_else(|| invalid("seed must be an integer in [0, 2**63)"))?;
    let fps = fields
        .get("fps")
        .cloned()
        .unwrap_or_else(|| json!(spec.default_fps))
        .as_f64()
        .filter(|v| v.is_finite() && *v >= 1.0 && *v <= 60.0)
        .ok_or_else(|| invalid("fps must be finite and in [1, 60]"))?;
    let prompt = optional_string(fields, "prompt")?;
    let generation_id = optional_string(fields, "generation_id")?;
    if !(1..=128).contains(&generation_id.chars().count()) {
        return Err(invalid("generation_id must contain 1-128 characters"));
    }
    let interactive = fields
        .get("interactive")
        .cloned()
        .unwrap_or_else(|| json!(false))
        .as_bool()
        .ok_or_else(|| invalid("interactive must be a boolean"))?;
    Ok(VideoCommonFields {
        prompt,
        num_frames,
        fps,
        seed,
        interactive,
        generation_id,
    })
}

pub fn validate_nonempty_prompt(prompt: &str, max_chars: usize) -> Result<()> {
    if prompt.trim().is_empty() || prompt.chars().count() > max_chars {
        return Err(invalid(format!("prompt must contain 1-{max_chars} characters")));
    }
    Ok(())
}

#[cfg(test)]
mod strict_business_tests {
    use super::*;
    #[test]
    fn http_and_direct_closed_schema_match() {
        let business = json!({"prompt":"a scene", "seed":42, "num_frames":13});
        let payload = json!({"model":"declared", "messages":[{"role":"user","content":""}],
            "omni_input":business, "seed":42, "stream":true, "stream_options":{"include_usage":true},
            "graph_name":"generate", "metadata":{"session_id":"s"}, "timeout":60});
        let envelope = omni_flow_compute_entry::http_request::graph_request(
            payload.as_object().unwrap(), &json!([]), &[]).unwrap();
        let allowed = ["prompt", "seed", "num_frames"];
        let actual = strict_business_object(envelope["input_params"].as_object().unwrap().clone(), &allowed).unwrap();
        assert_eq!(Value::Object(actual), business);
        assert_eq!(Value::Object(strict_business_object(business.as_object().unwrap().clone(), &allowed).unwrap()), business);
    }
    #[test]
    fn explicit_empty_chat_controls_remain_empty_semantics() {
        for extra in [json!({"tools":[]}),json!({"tools":null}),json!({"tool_choice":"none"}),json!({"extra_body":{}})] {
            let mut payload = json!({"prompt":"scene","messages":[{"role":"user","content":""}]}).as_object().unwrap().clone();
            payload.extend(extra.as_object().unwrap().clone());
            let envelope = omni_flow_compute_entry::http_request::graph_request(&payload,&json!([]),&[]).unwrap();
            assert_eq!(Value::Object(strict_business_object(envelope["input_params"].as_object().unwrap().clone(),&["prompt"]).unwrap()),json!({"prompt":"scene"}));
        }
    }
    #[test]
    fn projection_rejects_unknown_fields_and_nonempty_chat_semantics() {
        for extra in [json!({"typo":1}), json!({"messages":[{"role":"user","content":"lost prompt"}]}),
            json!({"sampling_params":{"temperature":0.7}}), json!({"sampling_params":{"sampling_seed":43}}),
            json!({"tools":[{"type":"function"}]}), json!({"input_extra_infos":{"x":1}})] {
            let mut raw = json!({"prompt":"scene","seed":42}).as_object().unwrap().clone();
            raw.extend(extra.as_object().unwrap().clone());
            assert!(strict_business_object(raw, &["prompt", "seed"]).is_err(), "{extra}");
        }
    }
}

#[cfg(test)]
mod controls_projection_tests {
    use super::*;

    fn original_projection(ids: Value, step: i64, max: u64, sampling: &Value, extra: &Value) -> Map<String, Value> {
        json!({"full_text_ids":ids,"modality_count":0,"image_count":0,"video_count":0,"audio_count":0,
            "request_step":step,"max_new_tokens":max,"sampling_params":sampling.to_string(),"input_extra_infos":extra.to_string()})
            .as_object().unwrap().clone()
    }

    #[test]
    fn controls_match_original_order_precision_and_owned_storage() {
        let request = json!({"sampling_params":{"max_new_tokens":256,"step":7},"step":61440,
            "input_extra_infos":{"opaque":u128::MAX},"diffusion_params":{"seed":7}})
            .as_object().unwrap().clone();
        let mut state = 640u64;
        for repeated in [false, true] {
            let ids = Value::Array((0..65536).map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                Value::from(if repeated { 640 } else { (state >> 32) as u32 % 100_000 })
            }).collect());
            let array = ids.as_array().unwrap().as_ptr();
            let first = ids[0].as_number().unwrap().as_str().as_ptr();
            let last = ids[65535].as_number().unwrap().as_str().as_ptr();
            let original = controls_with_projection(&request, ids.clone(), original_projection).unwrap();
            let current = controls(&request, ids).unwrap();
            assert_eq!(serde_json::to_vec(&current).unwrap(), serde_json::to_vec(&original).unwrap());
            assert_eq!(current["full_text_ids"].as_array().unwrap().as_ptr(), array);
            assert_eq!(current["full_text_ids"][0].as_number().unwrap().as_str().as_ptr(), first);
            assert_eq!(current["full_text_ids"][65535].as_number().unwrap().as_str().as_ptr(), last);
        }
        // This helper does not validate token representation. Preserve that
        // contract and exact numeric text even for non-token business values.
        for ids in [json!(null), json!({"nested":[u128::MAX,i128::MIN]}),
            serde_json::from_str::<Value>("[1e+2,-0,1.0,1e400]").unwrap()] {
            let original = controls_with_projection(&request, ids.clone(), original_projection).unwrap();
            let current = controls(&request, ids).unwrap();
            assert_eq!(serde_json::to_vec(&current).unwrap(), serde_json::to_vec(&original).unwrap());
        }
    }

    #[test]
    fn controls_keep_selected_step_defaults_and_errors() {
        for request in [
            json!({"sampling_params":{"max_new_tokens":0}}),
            json!({"sampling_params":{"max_new_tokens":1,"step":7}}),
            json!({"sampling_params":{"max_new_tokens":1,"step":"ignored"},"step":0}),
            json!({"sampling_params":{"max_new_tokens":1,"step":null}}),
            json!({"sampling_params":{"max_new_tokens":1},"step":"7"}),
            json!({"sampling_params":{"max_new_tokens":-1}}),
            json!({"sampling_params":{"max_new_tokens":1.0}}),
            json!({"sampling_params":{}}),
        ] {
            let request = request.as_object().unwrap();
            let original = controls_with_projection(request, json!([1]), original_projection);
            let current = controls(request, json!([1]));
            match (original, current) {
                (Ok(original), Ok(current)) => assert_eq!(serde_json::to_vec(&current).unwrap(), serde_json::to_vec(&original).unwrap()),
                (Err(original), Err(current)) => assert_eq!(current.to_string(), original.to_string()),
                _ => panic!("projection changed controls success/error semantics"),
            }
        }
    }

    #[test]
    fn audio_attachments_rejects_missing_or_non_array_messages_without_panicking() {
        let empty = Map::new();
        assert!(audio_attachments(&empty).is_err());
        let bad = json!({"messages": "not-an-array"}).as_object().unwrap().clone();
        assert!(audio_attachments(&bad).is_err());
    }
}
