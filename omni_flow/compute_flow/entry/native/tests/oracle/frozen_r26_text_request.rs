//! Text-only request adapter. Media adapters must supply their own prompt layout.
use crate::{chat_request, tokenizer::RequestCodec, Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub tokenizer_json: String,
    pub chat_template: Option<String>,
    #[serde(default)]
    pub chat_templates: HashMap<String, String>,
    #[serde(default)]
    pub special_tokens: Map<String, Value>,
    /// Template content convention, detected from the actual template at startup.
    pub content_formats: HashMap<String, String>,
}
pub struct Parser {
    codec: RequestCodec,
    config: Config,
}
pub struct Prepared {
    pub fields: Map<String, Value>,
    pub request: Map<String, Value>,
    pub media: HashMap<String, Vec<Value>>,
}
fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(message.into())
}
fn project_controls(ids: Value, step: i64, max: u64, sampling: &Value, extra: &Value) -> Map<String, Value> {
    // Build only the small controls through serde. The owned token vector must
    // retain its storage, including arbitrary-precision Number strings.
    let Value::Object(mut fields) = json!({"full_text_ids":null,"modality_count":0,"image_count":0,
        "video_count":0,"audio_count":0,"request_step":step,"max_new_tokens":max,
        "sampling_params":sampling.to_string(),"input_extra_infos":extra.to_string()})
    else { unreachable!("request projection is an object") };
    fields.insert("full_text_ids".into(), ids);
    fields
}
impl Parser {
    pub fn new(config: Config) -> Result<Self> {
        if config
            .content_formats
            .values()
            .any(|v| v != "string" && v != "openai")
        {
            return Err(invalid("template content format must be string or openai"));
        }
        let codec = RequestCodec::new(
            &config.tokenizer_json,
            config.chat_template.clone(),
            Some(
                serde_json::to_string(&config.chat_templates)
                    .map_err(|e| invalid(e.to_string()))?,
            ),
        )
        .map_err(invalid)?;
        Ok(Self { codec, config })
    }
    pub fn parse(&self, input: Map<String, Value>) -> Result<Map<String, Value>> {
        Ok(self.prepare(input, false)?.fields)
    }
    pub fn encode(&self, text: &str) -> Result<Vec<Value>> {
        Ok(self
            .codec
            .process(&json!({"text":text,"add_special_tokens":false}))
            .map_err(invalid)?["input_ids"]
            .as_array()
            .unwrap()
            .clone())
    }
    pub fn render(&self, messages: Value, generation: bool) -> Result<Vec<Value>> {
        let mut context = self.config.special_tokens.clone();
        context.insert("messages".into(), messages);
        context.insert("add_generation_prompt".into(), json!(generation));
        let name = if self.config.chat_template.is_some() {
            "chat"
        } else {
            "default"
        };
        Ok(self
            .codec
            .process(&json!({"context":context,"template_name":name}))
            .map_err(invalid)?["input_ids"]
            .as_array()
            .unwrap()
            .clone())
    }
    /// Render without encoding so example policies can replace media sentinels.
    pub fn render_text(&self, messages: Value, kwargs: Map<String, Value>) -> Result<String> {
        let mut context = self.config.special_tokens.clone();
        context.extend(kwargs);
        context.insert("messages".into(), messages);
        context.insert("add_generation_prompt".into(), json!(true));
        let name = if self.config.chat_template.is_some() {
            "chat"
        } else if context.get("tools").is_some_and(|v| !v.is_null())
            && self.config.chat_templates.contains_key("tool_use")
        {
            "tool_use"
        } else {
            "default"
        };
        Ok(self
            .codec
            .process(&json!({"context":context,"template_name":name,"render_only":true}))
            .map_err(invalid)?["text"]
            .as_str()
            .unwrap()
            .into())
    }
    pub fn prepare(&self, input: Map<String, Value>, allow_media: bool) -> Result<Prepared> {
        self.prepare_with_projection(input, allow_media, project_controls)
    }
    fn prepare_with_projection(
        &self,
        mut input: Map<String, Value>,
        allow_media: bool,
        project: impl FnOnce(Value, i64, u64, &Value, &Value) -> Map<String, Value>,
    ) -> Result<Prepared> {
        let request = input
            .remove("input_request")
            .ok_or_else(|| invalid("missing input_request"))?;
        let request = match request {
            Value::String(text) => serde_json::from_str(&text)
                .map_err(|e| invalid(format!("invalid request JSON: {e}")))?,
            value => value,
        };
        let Value::Object(mut request) = request else {
            return Err(invalid("input_request must be an object"));
        };
        // Pretokenized text uses the same normalization, output publication and
        // native generation owner. It never renders or re-encodes token IDs.
        if request
            .get("input_ids")
            .or_else(|| request.get("extra_body").and_then(|v| v.get("input_ids")))
            .is_some_and(|v| !v.is_null())
        {
            request.entry("messages").or_insert(json!([]));
        }
        let mut request = chat_request::normalize_owned(request)?;
        // The typed full_text_ids output owns these IDs; normalized controls do
        // not need another retained copy of a pretokenized prompt.
        let (ids, media) = if let Some(ids) = request.remove("input_ids").filter(|v| !v.is_null()) {
            if allow_media {
                return Err(invalid("input_ids requires the text-only request adapter"));
            }
            chat_request::validate_input_ids(&request, &ids)?;
            // The agreed serving vocabulary/domain remains checked by the
            // native generation wire; this parser owns only input representation.
            (ids, HashMap::new())
        } else {
            let mut messages = chat_request::template_messages(&request)?;
            if request.get("raw_text").and_then(Value::as_bool) != Some(true)
                && messages.as_array().is_some_and(Vec::is_empty)
            {
                return Err(invalid(
                    "chat template rendering requires non-empty messages",
                ));
            }
            let empty_kwargs = Map::new();
            let kwargs = request
                .get("chat_template_kwargs")
                .and_then(Value::as_object)
                .unwrap_or(&empty_kwargs);
            let name = if self.config.chat_template.is_some() {
                "chat"
            } else if kwargs.get("tools").is_some_and(|v| !v.is_null())
                && self.config.chat_templates.contains_key("tool_use")
            {
                "tool_use"
            } else {
                "default"
            };
            let format = self
                .config
                .content_formats
                .get(name)
                .ok_or_else(|| invalid("template has no declared content format"))?;
            let mut media: HashMap<String, Vec<Value>> = HashMap::new();
            for message in messages
                .as_array_mut()
                .ok_or_else(|| invalid("messages must be an array"))?
            {
                let fields = message.as_object_mut().unwrap();
                fields.retain(|_, v| !v.is_null());
                let content = fields.remove("content").unwrap_or_else(|| json!(""));
                let content = if let Value::Array(chunks) = content {
                    let mut text = Vec::new();
                    let mut parts = Vec::new();
                    for chunk in chunks {
                        match chunk.get("type").and_then(Value::as_str) {
                        Some("text" | "input_text") => {
                            let value = chunk.get("text").and_then(Value::as_str).ok_or_else(||invalid("text chunk requires text"))?;
                            text.push(value.to_owned()); parts.push(json!({"type":"text","text":value}));
                        },
                        Some(kind @ ("image_url"|"input_image"|"video_url"|"audio_url")) if allow_media && format == "openai" => {
                            let (modality,field)=match kind {"image_url"|"input_image"=>("image","image_url"),"video_url"=>("video","video_url"),_=>("audio","audio_url")};
                            let descriptor=chunk.get(field).ok_or_else(||invalid("media content requires a descriptor"))?;
                            let url=descriptor.as_str().or_else(||descriptor.get("url").and_then(Value::as_str));
                            if url.is_none_or(str::is_empty){return Err(invalid("media descriptor requires a nonempty url"))}
                            media.entry(modality.into()).or_default().push(descriptor.clone());
                            parts.push(json!({"type":modality}));
                        },
                        Some("tool_reference") if format == "openai" => parts.push(chunk),
                        _ => return Err(invalid("text request adapter requires an explicit adapter for non-text content")),
                    }
                    }
                    if format == "string" {
                        json!(text.join(" "))
                    } else {
                        json!(parts)
                    }
                } else {
                    content
                };
                fields.insert("content".into(), content);
            }
            let raw = match request.get("raw_text") {
                None => false,
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| invalid("raw_text must be boolean"))?,
            };
            let job = if raw {
                let mut text = String::new();
                for message in messages.as_array().unwrap() {
                    match &message["content"] {
                        Value::String(part) => text.push_str(part),
                        Value::Array(parts) => {
                            for part in parts {
                                if part["type"] == "text" {
                                    text.push_str(part["text"].as_str().unwrap());
                                }
                            }
                        }
                        _ => (),
                    }
                }
                json!({"text":text,"add_special_tokens":true})
            } else {
                let mut context = self.config.special_tokens.clone();
                context.extend(kwargs.clone());
                context.insert("messages".into(), messages);
                context.insert("add_generation_prompt".into(), json!(true));
                json!({"context":context,"template_name":name})
            };
            let encoded = self.codec.process(&job).map_err(invalid)?;
            (encoded["input_ids"].clone(), media)
        };
        // Graph history position is a request control, not an engine sampling
        // parameter. Keep it out of the strict SGLang SamplingParams schema.
        let sampling_step = request
            .get_mut("sampling_params")
            .and_then(Value::as_object_mut)
            .and_then(|sampling| sampling.remove("step"));
        let sampling = request
            .get("sampling_params")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let max = input
            .get("max_new_tokens")
            .filter(|v| !v.is_null())
            .or_else(|| sampling.get("max_new_tokens"))
            .and_then(Value::as_u64)
            .ok_or_else(|| invalid("max_new_tokens must be a nonnegative integer"))?;
        let step = request
            .get("step")
            .filter(|v| !v.is_null())
            .or(sampling_step.as_ref())
            .filter(|v| !v.is_null());
        let step = match step {
            None => -1,
            Some(v) => v
                .as_i64()
                .ok_or_else(|| invalid("step must be an integer"))?,
        };
        if sampling_step.is_some_and(|value| !value.is_null())
            && request.get("step").is_none_or(Value::is_null)
        {
            request.insert("step".into(), json!(step));
        }
        let extra = request
            .get("input_extra_infos")
            .or_else(|| input.get("input_extra_infos"))
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mut result = project(ids, step, max, &sampling, &extra);
        if let Some(diffusion) = request
            .get("diffusion_params")
            .or_else(|| input.get("diffusion_params"))
        {
            if diffusion.as_object().is_some_and(|v| !v.is_empty()) {
                result.insert("diffusion_params".into(), json!(diffusion.to_string()));
            }
        }
        Ok(Prepared {
            fields: result,
            request,
            media,
        })
    }
}
