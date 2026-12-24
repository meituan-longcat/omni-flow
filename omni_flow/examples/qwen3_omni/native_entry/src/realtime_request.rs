//! Realtime request semantics. Graph admission and lifetime belong to GraphClient.
use omni_flow_control::extensions::{Implementation, Registry, Transform};
use serde_json::{json, Value};
use std::sync::Arc;
struct Request;
impl Transform for Request {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> omni_flow_control::Result<Value> {
        let run = || -> super::Result<Value> {
            let base = v["base_step"]
                .as_i64()
                .ok_or_else(|| super::invalid("invalid realtime base step"))?;
            let prefill = v["prefill_only"]
                .as_bool()
                .ok_or_else(|| super::invalid("invalid prefill flag"))?;
            let content = v["content"]
                .as_array()
                .ok_or_else(|| super::invalid("realtime content must be an array"))?;
            let mut messages = vec![];
            if base == 0 {
                if let Some(instructions) = v["instructions"].as_str().filter(|s| !s.is_empty()) {
                    messages.push(json!({"role":"system","content":instructions}));
                }
            }
            if let Some(history) = v.get("history_messages").and_then(Value::as_array) {
                messages.extend(history.iter().cloned());
            }
            messages.push(json!({"role":"user","content":content}));
            let mut sampling = v["sampling"]
                .as_object()
                .cloned()
                .ok_or_else(|| super::invalid("sampling must be an object"))?;
            let max = if prefill {
                0
            } else {
                sampling
                    .get("max_new_tokens")
                    .map(|v| {
                        v.as_i64()
                            .ok_or_else(|| super::invalid("invalid max_new_tokens"))
                    })
                    .transpose()?
                    .unwrap_or(2048)
            };
            sampling.insert("max_new_tokens".into(), json!(max));
            let mut extra = json!({"realtime":true,"realtime_prefill":prefill,
                "realtime_previous_token_id":if v["committed_step"].as_i64()==Some(base){v["committed_token_id"].clone()}else{Value::Null},
                "codec_chunk_frames":v["codec_chunk_frames"]});
            if v["talker_sampling"]
                .as_object()
                .is_some_and(|m| !m.is_empty())
            {
                extra["talker_sampling_params"] = v["talker_sampling"].clone();
            }
            let request = json!({"model":v["model"],"messages":messages,"voice":v["voice"],"stream":true,
                "step":base,"modalities":if prefill{json!(["text"])}else{json!(["text","audio"])},
                "sampling_params":sampling,"input_extra_infos":extra});
            Ok(json!(super::normalize(
                request.as_object().unwrap().clone()
            )?))
        };
        run().map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))
    }
}
pub fn register(r: &Registry) -> omni_flow_control::Result<()> {
    r.register(
        "qwen3_omni.realtime_request",
        Arc::new(|_| Ok(Implementation::Transform(Arc::new(Request)))),
    )
}
