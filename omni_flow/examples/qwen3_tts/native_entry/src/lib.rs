//! Qwen3-TTS request semantics and native prompt tokenization; graph execution
//! uses the shared Entry adapter with zero worker embedding_lookup RPCs.
use blake2::{
    digest::{Update, VariableOutput},
    Blake2bVar,
};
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
use std::collections::HashMap;
use std::sync::Arc;


#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    default_max_new_tokens: u64,
    eos_token_id: u32,
    #[serde(default)]
    tokenizer_json: Option<String>,
    #[serde(default = "default_voice")]
    default_voice: String,
    #[serde(default = "default_model_type")]
    tts_model_type: String,
    #[serde(default)]
    vocab_size: Option<u32>,
    #[serde(default)]
    text_vocab_size: Option<u32>,
    #[serde(default)]
    tts_bos_token_id: Option<u32>,
    #[serde(default)]
    tts_eos_token_id: Option<u32>,
    #[serde(default)]
    tts_pad_token_id: Option<u32>,
    #[serde(default)]
    codec_pad_id: Option<u32>,
    #[serde(default)]
    codec_bos_id: Option<u32>,
    #[serde(default)]
    codec_think_id: Option<u32>,
    #[serde(default)]
    codec_nothink_id: Option<u32>,
    #[serde(default)]
    codec_think_bos_id: Option<u32>,
    #[serde(default)]
    codec_think_eos_id: Option<u32>,
    #[serde(default)]
    spk_id: HashMap<String, u32>,
    #[serde(default)]
    codec_language_id: HashMap<String, u32>,
    #[serde(default)]
    spk_is_dialect: HashMap<String, String>,
}

fn default_voice() -> String {
    "Vivian".to_owned()
}

fn default_model_type() -> String {
    "custom_voice".to_owned()
}

struct PromptAssets {
    codec: RequestCodec,
    default_voice: String,
    tts_model_type: String,
    vocab_size: u32,
    text_vocab_size: u32,
    tts_bos_token_id: u32,
    tts_eos_token_id: u32,
    tts_pad_token_id: u32,
    codec_pad_id: u32,
    codec_bos_id: u32,
    codec_think_id: u32,
    codec_nothink_id: u32,
    codec_think_bos_id: u32,
    codec_think_eos_id: u32,
    spk_id: HashMap<String, u32>,
    codec_language_id: HashMap<String, u32>,
    spk_is_dialect: HashMap<String, String>,
}

impl PromptAssets {
    fn encode_prompt_token(&self, text_id: Option<u32>, codec_id: Option<u32>) -> Result<u32> {
        if let Some(tid) = text_id {
            if tid >= self.text_vocab_size {
                return Err(invalid("text token outside text embedding vocabulary"));
            }
        }
        if let Some(cid) = codec_id {
            if cid >= self.vocab_size {
                return Err(invalid("codec token outside codec embedding vocabulary"));
            }
        }
        match (text_id, codec_id) {
            (None, None) => Err(invalid("Qwen3-TTS prompt token has no component")),
            (None, Some(cid)) => Ok(cid),
            (Some(tid), cid) => {
                let width = u64::from(self.vocab_size) + 1;
                let codec_component = u64::from(cid.unwrap_or(self.vocab_size));
                let token = (u64::from(tid) + 1) * width + codec_component;
                if token >= u64::from(TTS_CONDITION_TOKEN_ID) {
                    return Err(invalid("Qwen3-TTS virtual prompt token exceeds int32 range"));
                }
                Ok(token as u32)
            }
        }
    }

    fn tokenize(&self, text: &str) -> Result<Vec<u32>> {
        self.codec
            .token_ids_typed(json!({"text": text, "add_special_tokens": false}))
            .map_err(invalid)
    }

    fn resolve_language_id(&self, language: &str, voice: Option<&str>) -> Result<Option<u32>> {
        let lang_lower = language.to_lowercase();
        if lang_lower != "auto" {
            let id = self
                .codec_language_id
                .get(&lang_lower)
                .copied()
                .ok_or_else(|| invalid(format!("Unsupported Qwen3-TTS language {language:?}")))?;
            return Ok(Some(id));
        }
        if let Some(voice_name) = voice {
            if let Some(dialect) = self.spk_is_dialect.get(&voice_name.to_lowercase()) {
                if !dialect.is_empty() {
                    return Ok(self.codec_language_id.get(&dialect.to_lowercase()).copied());
                }
            }
        }
        Ok(None)
    }

    fn build_prompt_ids(&self, request: &Request) -> Result<Vec<u32>> {
        let raw = Value::Object(request.payload.clone());
        let task = if raw["task_type"].is_null() {
            if request.references.is_empty() {
                "custom_voice".to_owned()
            } else {
                "base".to_owned()
            }
        } else {
            match raw["task_type"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_lowercase()
                .replace(['-', '_', ' '], "")
                .as_str()
            {
                "base" => "base".to_owned(),
                "customvoice" => "custom_voice".to_owned(),
                "voicedesign" => "voice_design".to_owned(),
                _ => {
                    return Err(invalid(
                        "task_type must be Base, CustomVoice, or VoiceDesign",
                    ))
                }
            }
        };

        let normalized_model_type = self
            .tts_model_type
            .replace('-', "_")
            .trim()
            .to_lowercase();
        let model_type = match normalized_model_type.as_str() {
            "customvoice" => "custom_voice",
            "voicedesign" => "voice_design",
            other => other,
        };
        if model_type != task {
            return Err(invalid(format!(
                "Qwen3-TTS {model_type} checkpoint does not support {task}"
            )));
        }
        if task == "base" {
            return Err(invalid(
                "Qwen3-TTS Base voice-cloning requires reference audio encoder support",
            ));
        }

        let text = raw
            .get("input")
            .and_then(Value::as_str)
            .or_else(|| raw.get("text").and_then(Value::as_str))
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| invalid("input is required"))?;
        let language = raw
            .get("language")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("Auto");
        let instructions = raw
            .get("instructions")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let non_streaming_mode = raw
            .get("non_streaming_mode")
            .and_then(Value::as_bool)
            .unwrap_or(true);

        let voice = if task == "custom_voice" {
            let requested = raw
                .get("voice")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let resolved = match requested {
                Some(v) if !v.eq_ignore_ascii_case("default") => v,
                _ => self.default_voice.as_str(),
            };
            Some(resolved)
        } else {
            None
        };

        let assistant_text = format!("<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n");
        let input_ids = self.tokenize(&assistant_text)?;
        if input_ids.len() < 8 {
            return Err(invalid("Qwen3-TTS tokenized assistant prompt is too short"));
        }
        let instruct_ids = if let Some(inst) = instructions {
            let inst_text = format!("<|im_start|>user\n{inst}<|im_end|>\n");
            self.tokenize(&inst_text)?
        } else {
            Vec::new()
        };

        let mut plan = Vec::with_capacity(instruct_ids.len() + input_ids.len() + 16);
        for token in instruct_ids {
            plan.push(self.encode_prompt_token(Some(token), None)?);
        }
        for &token in &input_ids[..3] {
            plan.push(self.encode_prompt_token(Some(token), None)?);
        }

        let language_id = self.resolve_language_id(language, voice)?;
        let mut codec_rows: Vec<u32> = if let Some(lang_id) = language_id {
            vec![
                self.codec_think_id,
                self.codec_think_bos_id,
                lang_id,
                self.codec_think_eos_id,
            ]
        } else {
            vec![
                self.codec_nothink_id,
                self.codec_think_bos_id,
                self.codec_think_eos_id,
            ]
        };
        if let Some(voice_name) = voice {
            let speaker_key = voice_name.to_lowercase();
            let speaker_token = self.spk_id.get(&speaker_key).copied().ok_or_else(|| {
                let mut supported: Vec<&str> = self.spk_id.keys().map(String::as_str).collect();
                supported.sort_unstable();
                invalid(format!(
                    "Unsupported Qwen3-TTS speaker {voice_name:?}; supported speakers: {}",
                    supported.join(", ")
                ))
            })?;
            codec_rows.push(speaker_token);
        }
        codec_rows.push(self.codec_pad_id);
        codec_rows.push(self.codec_bos_id);

        let prefix_len = codec_rows.len() - 1;
        for (row, &codec_id) in codec_rows[..prefix_len].iter().enumerate() {
            let text_id = if row == codec_rows.len() - 2 {
                self.tts_bos_token_id
            } else {
                self.tts_pad_token_id
            };
            plan.push(self.encode_prompt_token(Some(text_id), Some(codec_id))?);
        }

        let body_text = &input_ids[3..input_ids.len() - 5];
        if non_streaming_mode {
            for &token in body_text {
                plan.push(self.encode_prompt_token(Some(token), Some(self.codec_pad_id))?);
            }
            plan.push(self.encode_prompt_token(Some(self.tts_eos_token_id), Some(self.codec_pad_id))?);
            plan.push(self.encode_prompt_token(Some(self.tts_pad_token_id), Some(self.codec_bos_id))?);
        } else {
            let &first = body_text
                .first()
                .ok_or_else(|| invalid("Qwen3-TTS streaming prompt has no text tokens"))?;
            plan.push(self.encode_prompt_token(Some(first), Some(self.codec_bos_id))?);
        }

        Ok(plan)
    }
}

struct QwenTts {
    eos_token_id: u32,
}
impl Policy for QwenTts {
    fn execution_contract(&self) -> omni_flow_control::extensions::ExecutionContract {
        omni_flow_control::extensions::ExecutionContract::NATIVE
    }

    fn model_family(&self) -> &str {
        "qwen3_tts"
    }
    fn validate(&self, request: &Request) -> Result<()> {
        let raw = Value::Object(request.payload.clone());
        let task = if raw["task_type"].is_null() {
            if request.references.is_empty() {
                "customvoice".to_owned()
            } else {
                "base".to_owned()
            }
        } else {
            raw["task_type"]
                .as_str()
                .unwrap_or("")
                .trim()
                .to_lowercase()
                .replace(['-', '_', ' '], "")
        };
        match task.as_str() {
            "base" => {
                if request.references.len() != 1 || request.references[0].audio.is_null() {
                    return Err(invalid(
                        "Qwen3-TTS Base requires exactly one reference audio",
                    ));
                }
            }
            "customvoice" | "voicedesign" => {
                if !request.references.is_empty() {
                    return Err(invalid(
                        "Qwen3-TTS CustomVoice/VoiceDesign does not accept reference audio",
                    ));
                }
                if task == "voicedesign"
                    && raw["instructions"]
                        .as_str()
                        .is_none_or(|s| s.trim().is_empty())
                {
                    return Err(invalid("Qwen3-TTS VoiceDesign requires instructions"));
                }
            }
            _ => {
                return Err(invalid(
                    "task_type must be Base, CustomVoice, or VoiceDesign",
                ))
            }
        }
        let x = raw
            .get("x_vector_only_mode")
            .map(|v| {
                v.as_bool()
                    .ok_or_else(|| invalid("x_vector_only_mode must be a boolean"))
            })
            .transpose()?
            .unwrap_or(false);
        if x && task != "base" {
            return Err(invalid(
                "x_vector_only_mode is only valid for Qwen3-TTS Base",
            ));
        }
        Ok(())
    }
    fn sampling_overrides(&self, request: &Request) -> Result<Map<String, Value>> {
        let mut overrides = json!({"stop_token_ids":[self.eos_token_id],"repetition_penalty":1.0})
            .as_object()
            .unwrap()
            .clone();
        for (name, value) in [
            ("temperature", json!(0.9)),
            ("top_p", json!(1.0)),
            ("top_k", json!(50)),
        ] {
            if !request.sampling.contains_key(name) {
                overrides.insert(name.into(), value);
            }
        }
        if let Some(seed) = request.sampling.get("seed") {
            let seed = seed
                .as_u64()
                .ok_or_else(|| invalid("seed must be nonnegative integer"))?
                & 0x7fffffff;
            let mut hash = Blake2bVar::new(8).map_err(|e| invalid(e.to_string()))?;
            hash.update(format!("qwen3-tts:{seed}:semantic").as_bytes());
            let mut digest = [0; 8];
            hash.finalize_variable(&mut digest)
                .map_err(|e| invalid(e.to_string()))?;
            overrides.insert(
                "sampling_seed".into(),
                json!(u64::from_le_bytes(digest) & 0x7fffffff),
            );
        }
        Ok(overrides)
    }
}

struct QwenTtsGraphParser {
    inner: Parser<QwenTts>,
    prompt: Option<PromptAssets>,
}

impl RequestParser for QwenTtsGraphParser {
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
                frame
                    .fields
                    .insert("full_text_ids".into(), Value::Array(ids.into_iter().map(Value::from).collect()));
            }
        }
        Ok(parsed.into_iter().map(|frame| frame.fields).collect())
    }
}

pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register_with_context(
        "qwen3_tts.parse_request",
        Arc::new(|config, context| {
            let config: Config = serde_json::from_value(config)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            if config.default_max_new_tokens == 0 {
                return Err(omni_flow_control::Error::Protocol(
                    "default_max_new_tokens must be positive".into(),
                ));
            }
            let prompt = if let Some(tokenizer_json) = config.tokenizer_json {
                let codec = RequestCodec::new(&tokenizer_json, None, None)
                    .map_err(omni_flow_control::Error::Protocol)?;
                let req = |value: Option<u32>, name: &str| {
                    value.ok_or_else(|| {
                        omni_flow_control::Error::Protocol(format!(
                            "qwen3_tts.parse_request missing {name}"
                        ))
                    })
                };
                Some(PromptAssets {
                    codec,
                    default_voice: config.default_voice,
                    tts_model_type: config.tts_model_type,
                    vocab_size: req(config.vocab_size, "vocab_size")?,
                    text_vocab_size: req(config.text_vocab_size, "text_vocab_size")?,
                    tts_bos_token_id: req(config.tts_bos_token_id, "tts_bos_token_id")?,
                    tts_eos_token_id: req(config.tts_eos_token_id, "tts_eos_token_id")?,
                    tts_pad_token_id: req(config.tts_pad_token_id, "tts_pad_token_id")?,
                    codec_pad_id: req(config.codec_pad_id, "codec_pad_id")?,
                    codec_bos_id: req(config.codec_bos_id, "codec_bos_id")?,
                    codec_think_id: req(config.codec_think_id, "codec_think_id")?,
                    codec_nothink_id: req(config.codec_nothink_id, "codec_nothink_id")?,
                    codec_think_bos_id: req(config.codec_think_bos_id, "codec_think_bos_id")?,
                    codec_think_eos_id: req(config.codec_think_eos_id, "codec_think_eos_id")?,
                    spk_id: config.spk_id,
                    codec_language_id: config.codec_language_id,
                    spk_is_dialect: config.spk_is_dialect,
                })
            } else {
                None
            };
            omni_flow_compute_entry_graph::implementation_with_context(
                Arc::new(QwenTtsGraphParser {
                    inner: Parser {
                        policy: QwenTts {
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
