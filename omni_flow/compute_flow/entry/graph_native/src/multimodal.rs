//! Join-mode modality frames; graph scheduling and media leases stay in their owners.
use omni_flow_compute_entry::{cache_identity_json, text_request::Prepared, Error, Result};
use omni_flow_data_flow_v2::tmp_param::blob::BlobRef;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
fn invalid(s: impl Into<String>) -> Error {
    Error::Protocol(s.into())
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tokens {
    pub image: Vec<u32>,
    pub video: Vec<u32>,
    pub audio: Vec<u32>,
}
impl Tokens {
    pub fn validate(&self) -> Result<()> {
        let mut seen = HashSet::new();
        for token in self.image.iter().chain(&self.video).chain(&self.audio) {
            if !seen.insert(token) {
                return Err(invalid("modality token sets must be disjoint and unique"));
            }
        }
        Ok(())
    }
    fn classify(&self, id: u32) -> &'static str {
        if self.image.contains(&id) {
            "image"
        } else if self.video.contains(&id) {
            "video"
        } else if self.audio.contains(&id) {
            "audio"
        } else {
            "text"
        }
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub tokenizer: omni_flow_compute_entry::text_request::Config,
    pub modality_tokens: Tokens,
}
pub struct Parser {
    text: omni_flow_compute_entry::text_request::Parser,
    tokens: Tokens,
}
impl Parser {
    pub fn new(config: Config) -> Result<Self> {
        config.modality_tokens.validate()?;
        Ok(Self {
            text: omni_flow_compute_entry::text_request::Parser::new(config.tokenizer)?,
            tokens: config.modality_tokens,
        })
    }
}
impl super::RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(
        &self,
        fields: Map<String, Value>,
        _context: &super::RequestContext,
    ) -> Result<Vec<super::ParsedColumns>> {
        let (prepared, ids) = self.text.prepare_tokens_with_media(fields, true)?;
        frames_typed(prepared, ids, &self.tokens)
    }

    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        frames(self.text.prepare(fields, true)?, &self.tokens)
    }
}
/// Same immutable identity as encoder cache keys. No media IO or lease changes.
pub fn identity(value: &Value) -> Result<Value> {
    Ok(match value {
        Value::String(s) if s.starts_with("omniflow-media://v2/") => {
            let r = BlobRef::from_uri(s).map_err(|e| invalid(e.to_string()))?;
            json!({"__omni_media__":{"kind":r.kind,"mime_type":r.mime_type,"media_id":r.media_id}})
        }
        Value::Array(a) => Value::Array(a.iter().map(identity).collect::<Result<_>>()?),
        Value::Object(m) => {
            let drop_url = m
                .get("id")
                .and_then(Value::as_str)
                .is_some_and(|s| !s.is_empty())
                && m.contains_key("url");
            let mut result = Map::new();
            for (key, value) in m {
                if !(drop_url && key == "url") {
                    result.insert(key.clone(), identity(value)?);
                }
            }
            Value::Object(result)
        }
        value => value.clone(),
    })
}
/// Encoder-affinity wire compatibility for JSON media payloads. Reuse the same
/// content identity normalization as multimodal framing, never transport IDs.
pub fn affinity_key(payload: &Value) -> Result<String> {
    use sha2::{Digest, Sha256};
    Ok(format!(
        "{:x}",
        Sha256::digest(
            omni_flow_compute_entry::affinity_identity_json(&identity(payload)?).as_bytes()
        )
    ))
}
pub fn content_hash(payload: &Value) -> Result<u64> {
    let digest = md5::compute(cache_identity_json(&identity(payload)?));
    Ok(u64::from_be_bytes(digest.0[..8].try_into().unwrap()))
}
fn media_url_key(payload: &Value) -> String {
    if let Some(url) = payload.as_str() {
        return url.to_owned();
    }
    if let Some(url) = payload.get("url").and_then(Value::as_str) {
        return url.to_owned();
    }
    if let Some(url) = payload
        .get("image_url")
        .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
    {
        return url.to_owned();
    }
    payload.to_string()
}

fn parse_json_field_or_empty(fields: &Map<String, Value>, key: &str) -> Result<Value> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(json!({})),
        Some(Value::String(raw)) => serde_json::from_str(raw)
            .map_err(|e| invalid(format!("invalid {key} JSON: {e}"))),
        Some(Value::Object(obj)) => Ok(Value::Object(obj.clone())),
        Some(_) => Err(invalid(format!("{key} must be a JSON string or object"))),
    }
}

pub fn frames_typed(
    mut prepared: Prepared,
    ids: Vec<u32>,
    tokens: &Tokens,
) -> Result<Vec<super::ParsedColumns>> {
    tokens.validate()?;
    let extra = parse_json_field_or_empty(&prepared.fields, "input_extra_infos")?;
    let diffusion = parse_json_field_or_empty(&prepared.fields, "diffusion_params")?;
    let mut consumed: HashMap<&str, usize> = HashMap::new();
    let mut result: Vec<super::ParsedColumns> = vec![];
    let has_media = !prepared.media.is_empty();
    // Fast path: when no modality token sets are configured, skip scanning ids.
    let any_modality_tokens =
        !tokens.image.is_empty() || !tokens.video.is_empty() || !tokens.audio.is_empty();
    if any_modality_tokens {
        let mut start = 0;
        while start < ids.len() {
            let modality = tokens.classify(ids[start]);
            let mut end = start + 1;
            while end < ids.len() && tokens.classify(ids[end]) == modality {
                end += 1;
            }
            if modality != "text" {
                if ids[start..end].iter().any(|id| *id != ids[start]) {
                    return Err(invalid("non-text run contains mixed placeholder token ids"));
                }
                let index = consumed.entry(modality).or_default();
                let payload = prepared
                    .media
                    .get(modality)
                    .and_then(|v| v.get(*index))
                    .ok_or_else(|| {
                        invalid(format!("{modality} placeholder run but payload exhausted"))
                    })?
                    .clone();
                *index += 1;
                let material = identity(&json!({"version":"modality-content-v1","modality":modality,
                    "pad_token_id":ids[start],"payload":payload,"input_extra_infos":extra,"diffusion_params":diffusion}))?;
                let digest = md5::compute(cache_identity_json(&material));
                let hash = u64::from_be_bytes(digest.0[..8].try_into().unwrap());
                let mut frame = json!({"pad_token_id":ids[start],"hash_id":hash,"modality_offset":start,"modality_source_length":end-start})
                    .as_object()
                    .unwrap()
                    .clone();
                frame.insert(modality.into(), payload.clone());
                if modality == "image" {
                    frame.insert("image_url".into(), json!(media_url_key(&payload)));
                    frame.insert("vit_image".into(), payload);
                }
                result.push(super::ParsedColumns {
                    fields: frame,
                    token_ids: None,
                });
            }
            start = end;
        }
    } else if has_media {
        // Preserve exact error check when media exists without placeholder runs.
    }
    for modality in ["image", "video", "audio"] {
        let count = *consumed.get(modality).unwrap_or(&0);
        if count != prepared.media.get(modality).map_or(0, Vec::len) {
            return Err(invalid(format!(
                "{modality} payload count does not match placeholder runs"
            )));
        }
        prepared
            .fields
            .insert(format!("{modality}_count"), json!(count));
    }
    prepared
        .fields
        .insert("modality_count".into(), json!(result.len()));
    prepared.fields.shift_remove("full_text_ids");
    result.push(super::ParsedColumns {
        fields: prepared.fields,
        token_ids: Some(ids),
    });
    Ok(result)
}

pub fn frames(mut prepared: Prepared, tokens: &Tokens) -> Result<Vec<Map<String, Value>>> {
    tokens.validate()?;
    let ids = prepared.fields["full_text_ids"]
        .as_array()
        .ok_or_else(|| invalid("full_text_ids must be an array"))?
        .iter()
        .map(|id| {
            id.as_u64()
                .filter(|id| *id <= u32::MAX as u64)
                .map(|id| id as u32)
                .ok_or_else(|| invalid("token ID must be uint32"))
        })
        .collect::<Result<Vec<_>>>()?;
    let extra = parse_json_field_or_empty(&prepared.fields, "input_extra_infos")?;
    let diffusion = parse_json_field_or_empty(&prepared.fields, "diffusion_params")?;
    let mut consumed: HashMap<&str, usize> = HashMap::new();
    let mut result = vec![];
    let mut start = 0;
    while start < ids.len() {
        let modality = tokens.classify(ids[start]);
        let mut end = start + 1;
        while end < ids.len() && tokens.classify(ids[end]) == modality {
            end += 1;
        }
        if modality != "text" {
            if ids[start..end].iter().any(|id| *id != ids[start]) {
                return Err(invalid("non-text run contains mixed placeholder token ids"));
            }
            let index = consumed.entry(modality).or_default();
            let payload = prepared
                .media
                .get(modality)
                .and_then(|v| v.get(*index))
                .ok_or_else(|| {
                    invalid(format!("{modality} placeholder run but payload exhausted"))
                })?
                .clone();
            *index += 1;
            let material = identity(&json!({"version":"modality-content-v1","modality":modality,
                "pad_token_id":ids[start],"payload":payload,"input_extra_infos":extra,"diffusion_params":diffusion}))?;
            let digest = md5::compute(cache_identity_json(&material));
            let hash = u64::from_be_bytes(digest.0[..8].try_into().unwrap());
            let mut frame=json!({"pad_token_id":ids[start],"hash_id":hash,"modality_offset":start,"modality_source_length":end-start}).as_object().unwrap().clone();
            frame.insert(modality.into(), payload.clone());
            if modality == "image" {
                frame.insert("image_url".into(), json!(media_url_key(&payload)));
                frame.insert("vit_image".into(), payload);
            }
            result.push(frame);
        }
        start = end;
    }
    for modality in ["image", "video", "audio"] {
        let count = *consumed.get(modality).unwrap_or(&0);
        if count != prepared.media.get(modality).map_or(0, Vec::len) {
            return Err(invalid(format!(
                "{modality} payload count does not match placeholder runs"
            )));
        }
        prepared
            .fields
            .insert(format!("{modality}_count"), json!(count));
    }
    prepared
        .fields
        .insert("modality_count".into(), json!(result.len()));
    result.push(prepared.fields);
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn reference(request: u64) -> BlobRef {
        serde_json::from_value(json!({"source":{"owner":{"epoch":1,"id":1},"request":request,"name":format!("media-{request}"),
            "binding":{"owner":{"epoch":1,"id":1},"name":format!("media-{request}"),"generation":1},
            "allocation":{"location":{"endpoint":"host","epoch":1,"pool":"tmp","storage":{"medium":"host","numa":null,"pinned":false}},"slot":0,"generation":1,"bytes":8},
            "spec":{"dtype":"u8","shape":[8],"strides":[]},"endpoint":"host","remote_address":null},
            "kind":"image","mime_type":"image/png","byte_length":8,"media_id":"same-content"})).unwrap()
    }
    fn prepared(ids: Vec<u32>, payload: Value) -> Prepared {
        Prepared {fields:json!({"full_text_ids":ids,"input_extra_infos":"{\"note\":\"中文🙂\"}","diffusion_params":"{}"}).as_object().unwrap().clone(),request:Map::new(),media:HashMap::from([("image".into(),vec![payload])])}
    }
    #[test]
    fn transport_changes_do_not_change_media_content_hash() {
        let first = reference(1).to_uri().unwrap();
        let second = reference(2).to_uri().unwrap();
        assert_ne!(first, second);
        let tokens = Tokens {
            image: vec![7],
            video: vec![],
            audio: vec![],
        };
        let a = frames(prepared(vec![1, 7, 7, 2], json!(first)), &tokens).unwrap();
        let b = frames(prepared(vec![1, 7, 7, 2], json!(second)), &tokens).unwrap();
        assert_eq!(a[0]["hash_id"], b[0]["hash_id"]);
        assert_eq!(a[0]["image"], first);
        assert_eq!(b[0]["image"], second);
        assert_eq!(a[0]["modality_offset"], 1);
        assert_eq!(a[0]["modality_source_length"], 2);
        let mut changed = reference(2);
        changed.media_id = "other-content".into();
        let c = frames(
            prepared(vec![1, 7, 7, 2], json!(changed.to_uri().unwrap())),
            &tokens,
        )
        .unwrap();
        assert_ne!(a[0]["hash_id"], c[0]["hash_id"]);
    }
    #[test]
    fn invalid_layout_and_invalid_media_are_rejected() {
        let tokens = Tokens {
            image: vec![7, 8],
            video: vec![],
            audio: vec![],
        };
        assert!(frames(prepared(vec![7, 8], json!("uri")), &tokens).is_err());
        assert!(frames(prepared(vec![1], json!("uri")), &tokens).is_err());
        assert!(frames(prepared(vec![7, 1, 7], json!("uri")), &tokens).is_err());
        assert!(frames(
            prepared(vec![7], json!("omniflow-media://v2/invalid")),
            &tokens
        )
        .is_err());
        assert!(Tokens {
            image: vec![7],
            video: vec![7],
            audio: vec![]
        }
        .validate()
        .is_err());
    }

    #[test]
    fn frames_typed_matches_frames_and_retains_u32_column() {
        let first = reference(1).to_uri().unwrap();
        let tokens = Tokens {
            image: vec![7],
            video: vec![8],
            audio: vec![9],
        };
        let ids = vec![1, 2, 7, 7, 3, 4];
        let legacy = frames(prepared(ids.clone(), json!(first)), &tokens).unwrap();
        let mut prep_typed = prepared(ids.clone(), json!(first));
        prep_typed.fields.shift_remove("full_text_ids");
        let typed = frames_typed(prep_typed, ids.clone(), &tokens).unwrap();
        assert_eq!(typed.len(), legacy.len());
        assert_eq!(typed[0].fields, legacy[0]);
        assert!(typed[0].token_ids.is_none());
        assert_eq!(typed[1].token_ids.as_deref(), Some(ids.as_slice()));
        let mut expected_control = legacy[1].clone();
        expected_control.shift_remove("full_text_ids");
        assert_eq!(typed[1].fields, expected_control);
    }

    #[test]
    #[ignore = "128k multimodal frames vs frames_typed local A/B"]
    fn bench_128k_multimodal_frames_vs_typed() {
        let uri = reference(1).to_uri().unwrap();
        let tokens = Tokens {
            image: vec![151655],
            video: vec![151656],
            audio: vec![151646],
        };
        let mut ids = vec![100u32; 131072];
        for offset in [1000usize, 30000, 60000, 90000] {
            for j in 0..256 {
                ids[offset + j] = 151655;
            }
        }
        let media = HashMap::from([("image".into(), vec![json!(uri); 4])]);
        let base_fields = json!({"input_extra_infos":"{}","diffusion_params":"{}"})
            .as_object()
            .unwrap()
            .clone();

        let t0 = std::time::Instant::now();
        let mut legacy_fields = base_fields.clone();
        legacy_fields.insert("full_text_ids".into(), json!(ids));
        let legacy = frames(
            Prepared {
                fields: legacy_fields,
                request: Map::new(),
                media: media.clone(),
            },
            &tokens,
        )
        .unwrap();
        let legacy_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = std::time::Instant::now();
        let typed = frames_typed(
            Prepared {
                fields: base_fields,
                request: Map::new(),
                media,
            },
            ids,
            &tokens,
        )
        .unwrap();
        let typed_ms = t1.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(legacy.len(), typed.len());
        println!(
            "MULTIMODAL_128K_AB legacy_json_roundtrip={legacy_ms:.2}ms typed_u32={typed_ms:.2}ms speedup={:.1}x",
            legacy_ms / typed_ms.max(0.001)
        );
    }
}
