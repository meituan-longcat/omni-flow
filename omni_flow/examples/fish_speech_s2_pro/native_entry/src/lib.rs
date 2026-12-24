//! Fish Speech request policy and native prompt tokenization; graph execution
//! runs directly into SGLang prefill with zero worker embedding_lookup RPCs.
use omni_flow_compute_entry::{
    tokenizer::RequestCodec,
    tts_request::{invalid, Parser, Policy, Request, TTS_CONDITION_TOKEN_ID},
    Result,
};
use omni_flow_compute_entry_graph::{ParsedColumns, RequestContext, RequestParser};
use omni_flow_control::extensions::Registry;
use omni_flow_control::runtime::models::Fields;
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::sync::Arc;

const IM_START_TOKEN: &str = "<|im_start|>";
const IM_END_TOKEN: &str = "<|im_end|>";
const MODALITY_VOICE_TOKEN: &str = "<|voice|>";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    default_max_new_tokens: u64,
    eos_token_id: u32,
    #[serde(default)]
    tokenizer_json: Option<String>,
}

struct PromptAssets {
    codec: RequestCodec,
}

impl PromptAssets {
    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.codec
            .token_ids_typed(json!({"text": text, "add_special_tokens": false}))
            .map_err(invalid)
    }

    fn build_prompt_ids(&self, request: &Request) -> Result<Vec<u32>> {
        let raw = Value::Object(request.payload.clone());
        let text = raw
            .get("input")
            .and_then(Value::as_str)
            .or_else(|| raw.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("input is required"))?;

        let mut ids = Vec::new();
        if !request.references.is_empty() {
            ids.extend(self.tokenize(&format!("{IM_START_TOKEN}system\n"))?);
            ids.extend(self.tokenize(
                "convert the provided text to speech reference to the following:\n\nText:\n",
            )?);
            let mut total_vq_frames = 0usize;
            for reference in &request.references {
                if let Some(ref_text) = &reference.text {
                    if !ref_text.is_empty() {
                        ids.extend(self.tokenize(&format!("<|speaker:0|>{ref_text}"))?);
                    }
                }
                let vq_codes = reference
                    .audio
                    .as_object()
                    .and_then(|obj| obj.get("vq_codes"))
                    .and_then(Value::as_array)
                    .ok_or_else(|| {
                        invalid(
                            "Fish native SGLang path requires references encoded by the audio_encoder (missing vq_codes)",
                        )
                    })?;
                if vq_codes.len() != 10 {
                    return Err(invalid(format!(
                        "Reference VQ codes must have 10 codebooks; got {}",
                        vq_codes.len()
                    )));
                }
                let frames = vq_codes[0]
                    .as_array()
                    .ok_or_else(|| invalid("Reference VQ codes must be a 2D array (10, T)"))?
                    .len();
                if vq_codes
                    .iter()
                    .any(|row| row.as_array().is_none_or(|arr| arr.len() != frames))
                {
                    return Err(invalid("Reference VQ codes rows must have equal length"));
                }
                total_vq_frames += frames;
            }
            ids.extend(self.tokenize("\n\nSpeech:\n")?);
            ids.resize(ids.len() + total_vq_frames, TTS_CONDITION_TOKEN_ID);
            ids.extend(self.tokenize(&format!("{IM_END_TOKEN}\n"))?);
        }

        ids.extend(self.tokenize(&format!("{IM_START_TOKEN}user\n"))?);
        ids.extend(self.tokenize(&format!("<|speaker:0|>{text}"))?);
        ids.extend(self.tokenize(&format!("{IM_END_TOKEN}\n"))?);
        ids.extend(self.tokenize(&format!("{IM_START_TOKEN}assistant\n{MODALITY_VOICE_TOKEN}"))?);
        Ok(ids)
    }
}

struct FishSpeech {
    eos_token_id: u32,
}
impl Policy for FishSpeech {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn model_family(&self) -> &str {
        "fish_speech"
    }
    fn validate(&self, request: &Request) -> Result<()> {
        if request
            .payload
            .get("task_type")
            .is_some_and(|v| !v.is_null())
        {
            return Err(invalid("task_type is only valid for Qwen3-TTS"));
        }
        if request
            .payload
            .get("x_vector_only_mode")
            .is_some_and(|v| !v.is_null() && v != &json!(false) && v != &json!(0))
        {
            return Err(invalid(
                "x_vector_only_mode is only valid for Qwen3-TTS Base",
            ));
        }
        if request
            .references
            .iter()
            .any(|r| r.audio.is_null() || r.text.is_none())
        {
            return Err(invalid(
                "Fish Speech voice cloning requires audio and text for every reference",
            ));
        }
        Ok(())
    }
    fn sampling_overrides(&self, _request: &Request) -> Result<Map<String, Value>> {
        Ok(json!({"stop_token_ids":[self.eos_token_id]})
            .as_object()
            .unwrap()
            .clone())
    }
}

struct FishSpeechGraphParser {
    inner: Parser<FishSpeech>,
    prompt: Option<PromptAssets>,
}

impl RequestParser for FishSpeechGraphParser {
    fn nonblocking_prepare(&self) -> bool {
        true
    }

    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn parse_columns_with_context(
        &self,
        fields: Fields,
        _context: &RequestContext,
    ) -> Result<Vec<ParsedColumns>> {
        let raw = fields
            .get("tts_request")
            .or_else(|| fields.get("input_request"))
            .or_else(|| fields.get("request_spec"))
            .ok_or_else(|| invalid("parse_request requires tts_request"))?;
        let request = Request::parse(raw.clone())?;
        self.inner.policy.validate(&request)?;
        let token_ids = self
            .prompt
            .as_ref()
            .map(|assets| assets.build_prompt_ids(&request))
            .transpose()?;
        let overrides = self.inner.policy.sampling_overrides(&request)?;
        let out = request.graph_fields(
            self.inner.policy.model_family(),
            self.inner.default_max_new_tokens,
            overrides,
        )?;
        Ok(vec![ParsedColumns {
            fields: out,
            token_ids,
        }])
    }

    fn parse(&self, fields: Fields) -> Result<Vec<Fields>> {
        let mut parsed = self.parse_columns_with_context(fields, &RequestContext::default())?;
        for frame in &mut parsed {
            if let Some(ids) = frame.token_ids.take() {
                frame.fields.insert(
                    "full_text_ids".into(),
                    Value::Array(ids.into_iter().map(Value::from).collect()),
                );
            }
        }
        Ok(parsed.into_iter().map(|frame| frame.fields).collect())
    }
}

pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register_with_context(
        "fish_speech.parse_request",
        Arc::new(|config, context| {
            let config: Config = serde_json::from_value(config)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            if config.default_max_new_tokens == 0 {
                return Err(omni_flow_control::Error::Protocol(
                    "default_max_new_tokens must be positive".into(),
                ));
            }
            let prompt = config
                .tokenizer_json
                .as_deref()
                .map(|json| {
                    RequestCodec::new(json, None, None)
                        .map(|codec| PromptAssets { codec })
                        .map_err(omni_flow_control::Error::Protocol)
                })
                .transpose()?;
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(FishSpeechGraphParser {
                    inner: Parser {
                        policy: FishSpeech {
                            eos_token_id: config.eos_token_id,
                        },
                        default_max_new_tokens: config.default_max_new_tokens,
                    },
                    prompt,
                }),
                context,
            )
        }),
    )
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validates_model_policy_and_preserves_opaque_references() {
        let parser = Parser {
            policy: FishSpeech { eos_token_id: 99 },
            default_max_new_tokens: 2048,
        };
        let request = json!({"input":"你好","references":[{"audio":{"uri":"opaque://audio"},"text":"reference"}],"seed":7});
        let fields = parser
            .parse(json!({"tts_request":request}).as_object().unwrap().clone())
            .unwrap();
        assert_eq!(fields["max_new_tokens"], 2048);
        let sampling: Value =
            serde_json::from_str(fields["sampling_params"].as_str().unwrap()).unwrap();
        assert_eq!(sampling["sampling_seed"], 7);
        assert_eq!(sampling["stop_token_ids"], json!([99]));
        let raw: Value = serde_json::from_str(fields["parsed_request"].as_str().unwrap()).unwrap();
        assert_eq!(raw, request);
        for bad in [
            json!({"input":"hi","task_type":"Base"}),
            json!({"input":"hi","references":[{"audio":"path"}]}),
            json!({"input":"hi","x_vector_only_mode":true}),
        ] {
            assert!(parser
                .parse(json!({"tts_request":bad}).as_object().unwrap().clone())
                .is_err());
        }
    }
}
