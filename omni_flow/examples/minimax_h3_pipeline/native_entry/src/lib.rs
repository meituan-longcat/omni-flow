//! H3 public request and target-row admission contract.
use omni_flow_compute_entry::{Error, Result};
use omni_flow_compute_entry_graph::{multimodal::affinity_key, request, RequestParser};
use omni_flow_control::extensions::Registry;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::{path::Path, sync::Arc};
fn invalid(s: impl ToString) -> Error {
    Error::Protocol(s.to_string())
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    max_total_tokens: u64,
}
struct Parser(Config);
fn numeric(v: &Value) -> Result<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .filter(|v| v.is_finite())
        .ok_or_else(|| invalid("expected finite numeric value"))
}
fn integer(v: &Value) -> Result<u64> {
    v.as_u64()
        .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
        .ok_or_else(|| invalid("expected nonnegative integer"))
}
fn media(uri: &str, kind: &str) -> Result<()> {
    let (limit, suffixes): (u64, &[&str]) = match kind {
        "image" => (30, &["jpg", "jpeg", "png", "webp", "heic", "heif"]),
        "video" => (50, &["mp4", "mov"]),
        "audio" => (15, &["wav", "mp3"]),
        _ => return Err(invalid("invalid reference type")),
    };
    let parsed = url::Url::parse(uri).ok();
    let path = parsed.as_ref().map(|u| u.path()).unwrap_or(uri);
    let decoded = percent_encoding::percent_decode_str(path)
        .decode_utf8()
        .map_err(invalid)?;
    let suffix = Path::new(decoded.as_ref())
        .extension()
        .and_then(|v| v.to_str())
        .unwrap_or("")
        .to_lowercase();
    if !suffixes.contains(&suffix.as_str()) {
        return Err(invalid(format!("unsupported {kind} reference format")));
    }
    match parsed.as_ref().map(|u| u.scheme()) {
        Some("http" | "https") => return Ok(()),
        Some("file") | None => {}
        Some(_) => return Err(invalid("unsupported media URI scheme")),
    }
    let path = request::local_path(
        if parsed.is_some() {
            decoded.as_ref()
        } else {
            uri
        },
        false,
    )?;
    if std::fs::metadata(path).map_err(invalid)?.len() > limit * 1024 * 1024 {
        return Err(invalid(format!("{kind} reference exceeds input limit")));
    }
    Ok(())
}
impl RequestParser for Parser {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn blocking_io(&self) -> bool {
        true
    }
    fn parse(&self, fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let r = request::raw_object(fields)?;
        request::reject_tools(&r)?;
        let task = r
            .get("task")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("t2va")
            .to_lowercase();
        if !["t2va", "fl2va", "ref2va"].contains(&task.as_str()) {
            return Err(invalid("task must be t2va, fl2va, or ref2va"));
        }
        let prompt = r
            .get("prompt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("H3 prompt must be non-empty"))?;
        let conditions = r
            .get("conditions")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or(json!([]));
        let refs = conditions
            .as_array()
            .ok_or_else(|| invalid("conditions must be an array"))?;
        let mut counts = [0usize; 3];
        for item in refs {
            let kind = item
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("condition needs type"))?;
            let uri = item
                .get("uri")
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("condition needs URI"))?;
            media(uri, kind)?;
            counts[match kind {
                "image" => 0,
                "video" => 1,
                _ => 2,
            }] += 1;
        }
        if task == "t2va" && !refs.is_empty() {
            return Err(invalid("t2va does not accept conditions"));
        }
        if task == "fl2va" && (!(1..=2).contains(&counts[0]) || counts[1] + counts[2] > 0) {
            return Err(invalid("fl2va requires one or two image keyframes only"));
        }
        if task == "ref2va"
            && (counts[0] + counts[1] == 0
                || counts[0] > 9
                || counts[1] > 3
                || counts[2] > 3
                || refs.len() > 12)
        {
            return Err(invalid(
                "ref2va requires visual references within per-modality limits",
            ));
        }
        let empty = Map::new();
        let target = match r.get("target").filter(|v| !v.is_null()) {
            None => &empty,
            Some(v) => v
                .as_object()
                .ok_or_else(|| invalid("target must be an object"))?,
        };
        if task == "fl2va" && (!target.contains_key("height") || !target.contains_key("width")) {
            return Err(invalid(
                "fl2va requires explicit target.height and target.width",
            ));
        }
        let duration = numeric(target.get("duration_seconds").unwrap_or(&json!(4.)))?;
        let height = integer(
            target
                .get("height")
                .or_else(|| r.get("height"))
                .unwrap_or(&json!(768)),
        )?;
        let width = integer(
            target
                .get("width")
                .or_else(|| r.get("width"))
                .unwrap_or(&json!(1344)),
        )?;
        let steps = r
            .get("num_inference_steps")
            .unwrap_or(&json!(50))
            .as_u64()
            .filter(|v| (2..=100).contains(v))
            .ok_or_else(|| invalid("num_inference_steps must be an integer in [2,100]"))?;
        let seed = r
            .get("seed")
            .unwrap_or(&json!(0))
            .as_u64()
            .ok_or_else(|| invalid("seed must be a non-negative integer"))?;
        let stream = r
            .get("stream")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or(json!({"mode":"final"}));
        let stream = stream
            .as_object()
            .ok_or_else(|| invalid("stream must be an object"))?;
        let mode = stream
            .get("mode")
            .and_then(Value::as_str)
            .unwrap_or("final")
            .trim()
            .to_lowercase();
        let (stream, part_duration) = match mode.as_str() {
            "chunk" => {
                let chunks = stream
                    .get("max_chunks")
                    .and_then(Value::as_u64)
                    .filter(|v| *v > 0)
                    .ok_or_else(|| invalid("chunk stream requires a positive max_chunks"))?;
                if stream.get("semantic_chunk_profile_ref")
                    != Some(&json!("minimax_h3.causal_latent.v1"))
                {
                    return Err(invalid(
                        "H3 chunk stream requires profile minimax_h3.causal_latent.v1",
                    ));
                }
                if chunks as f64 > (duration / 4.).floor().max(1.) {
                    return Err(invalid(
                        "H3 semantic chunks must each cover at least four seconds",
                    ));
                }
                (
                    json!({"mode":"chunk","max_chunks":chunks,"semantic_chunk_profile_ref":"minimax_h3.causal_latent.v1"}),
                    duration / chunks as f64,
                )
            }
            "final" => {
                if stream.contains_key("max_chunks")
                    || stream.contains_key("semantic_chunk_profile_ref")
                {
                    return Err(invalid("chunk fields require stream.mode=chunk"));
                }
                (json!({"mode":"final"}), duration)
            }
            _ => return Err(invalid("H3 stream.mode must be final or chunk")),
        };
        if !(4. ..=15.).contains(&part_duration) {
            return Err(invalid(
                "H3 duration_seconds must be finite and between 4 and 15",
            ));
        }
        if height == 0 || width == 0 || height % 32 != 0 || width % 32 != 0 {
            return Err(invalid("height and width must be positive multiples of 32"));
        }
        if !(0.25..=4.).contains(&(width as f64 / height as f64)) {
            return Err(invalid("aspect ratio must be between 1:4 and 4:1"));
        }
        let mut frames = (part_duration * 24.).round_ties_even() as u64;
        while frames % 17 != 5 {
            frames += 1;
        }
        let vt = (frames - 5) / 17 * 5 + 2;
        let at = (frames as f64 / 24. * 40.).round_ties_even() as u64;
        let rows = vt
            .checked_mul(height / 32)
            .and_then(|v| v.checked_mul(width / 32))
            .and_then(|v| v.checked_add(2 * at))
            .ok_or_else(|| invalid("target layout overflow"))?;
        if rows > self.0.max_total_tokens {
            return Err(invalid(format!(
                "H3 target rows {rows} exceed max_total_tokens={} before conditioning",
                self.0.max_total_tokens
            )));
        }
        let generation = json!({"duration_seconds":duration,"height":height,"width":width,"num_steps":steps,"seed":seed,"stream":stream});
        let contract = json!({"fps":24,"sample_rate":32000,"output_path":r.get("output_path").unwrap_or(&Value::Null)});
        Ok(vec![json!({"hash_id":affinity_key(&json!({"task":task,"prompt":prompt,"conditions":conditions,"generation":generation}))?,"task_route":task,"prompt":prompt,
        "reference_plan":json!({"items":conditions}).to_string(),"generation_params":generation.to_string(),"output_contract":contract.to_string()}).as_object().unwrap().clone()])
    }
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register_with_context(
        "minimax_h3.parse_request",
        Arc::new(|v, c| {
            let config: Config = serde_json::from_value(v)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            if config.max_total_tokens == 0 {
                return Err(omni_flow_control::Error::Protocol(
                    "max_total_tokens must be positive".into(),
                ));
            }
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(Parser(config)),
                c,
            )
        }),
    )
}
