//! Realtime request semantics; preserves vision-before-audio and independent Talker reset.
use omni_flow_control::{
    extensions::{Implementation, Registry, Transform},
    Error, Result,
};
use serde_json::{json, Value};
use std::sync::Arc;
struct Request;
impl Transform for Request {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> Result<Value> {
        let invalid = |s: &str| Error::Protocol(s.into());
        let base = v["base_step"]
            .as_i64()
            .ok_or_else(|| invalid("invalid realtime base step"))?;
        let prefill = v["prefill_only"]
            .as_bool()
            .ok_or_else(|| invalid("invalid prefill flag"))?;
        let include = v["include_system"]
            .as_bool()
            .ok_or_else(|| invalid("invalid system flag"))?;
        let images = v["images"]
            .as_array()
            .ok_or_else(|| invalid("images must be an array"))?;
        let mut content = images.clone();
        content.push(v["audio"].clone());
        let mut messages = vec![];
        if include {
            if !v["system_message"].is_null() {
                messages.push(v["system_message"].clone());
            } else if let Some(s) = v["instructions"].as_str().filter(|s| !s.is_empty()) {
                messages.push(json!({"role":"system","content":s}));
            }
        }
        if let Some(history) = v.get("history_messages").and_then(Value::as_array) {
            messages.extend(history.iter().cloned());
        }
        messages.push(json!({"role":"user","content":content}));
        let mut sampling = v["sampling"]
            .as_object()
            .cloned()
            .ok_or_else(|| invalid("sampling must be an object"))?;
        let max = if prefill {
            0
        } else {
            sampling
                .get("max_new_tokens")
                .map(|v| v.as_i64().ok_or_else(|| invalid("invalid max_new_tokens")))
                .transpose()?
                .unwrap_or(512)
        };
        sampling.insert("max_new_tokens".into(), json!(max));
        Ok(
            json!({"model":v["model"],"messages":messages,"stream":true,"step":base,"talker_step":0,
            "modalities":if prefill{json!(["text"])}else{json!(["text","audio"])},"sampling_params":sampling,
            "input_extra_infos":{"realtime":true,"realtime_prefill":prefill,"history_continuation":!include,
                "video_frames":images.len(),"reference_audio":v["reference_audio"]}}),
        )
    }
}
pub fn register(r: &Registry) -> Result<()> {
    r.register(
        "minicpmo.system_prompt",
        Arc::new(|_| Ok(Implementation::Transform(Arc::new(SystemPrompt)))),
    )?;
    r.register(
        "minicpmo.realtime_request",
        Arc::new(|_| Ok(Implementation::Transform(Arc::new(Request)))),
    )
}

struct SystemPrompt;
impl Transform for SystemPrompt {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn transform(&self, v: Value) -> Result<Value> {
        let Some(prompt) = v["prompt"].as_object().filter(|p| !p.is_empty()) else {
            return Ok(Value::Null);
        };
        let prefix = prompt
            .get("prefix")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("模仿输入音频中的声音特征。");
        let suffix=prompt.get("suffix").and_then(Value::as_str).filter(|s|!s.is_empty())
            .unwrap_or("你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。请用高自然度的方式和用户聊天。你是由面壁智能开发的人工智能助手：面壁小钢炮。");
        let reference = prompt
            .get("reference_audio")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if reference.is_empty() {
            return Ok(
                json!({"role":"system","content":format!("Use the <reserved_53> voice.{suffix}")}),
            );
        }
        let media = &v["media"];
        if media["type"] != "audio_url" || media["audio_url"]["url"].as_str().is_none() {
            return Err(Error::Protocol(
                "reference audio must be loaded before system prompt construction".into(),
            ));
        }
        Ok(
            json!({"role":"system","content":[{"type":"text","text":prefix},media,{"type":"text","text":suffix}]}),
        )
    }
}
