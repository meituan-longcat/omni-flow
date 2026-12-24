//! Text-only request adapter. Media adapters must supply their own prompt layout.
use crate::{
    chat_request,
    tokenizer::{PromptSegment, RequestCodec},
    Error, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashMap;

fn default_part_separator() -> String {
    " ".into()
}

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
    /// Separator used when flattening multi-part text content for string templates.
    #[serde(default = "default_part_separator", skip_serializing_if = "is_default_part_separator")]
    pub text_part_separator: String,
    /// Reserved modality placeholder tokens forbidden in user-supplied text.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protected_placeholder_tokens: Vec<String>,
}

fn is_default_part_separator(value: &String) -> bool {
    value == " "
}

/// Validate that no user-authored text or reasoning field smuggles a reserved
/// modality placeholder token.
pub fn validate_no_protected_placeholders(
    messages: &[Value],
    protected_tokens: &[String],
) -> Result<()> {
    if protected_tokens.is_empty() {
        return Ok(());
    }
    let check_str = |text: &str| -> Result<()> {
        for token in protected_tokens {
            if !token.is_empty() && text.contains(token.as_str()) {
                return Err(invalid(format!(
                    "user text cannot contain reserved placeholder token {token}"
                )));
            }
        }
        Ok(())
    };
    fn check_value(value: &Value, check_str: &impl Fn(&str) -> Result<()>) -> Result<()> {
        match value {
            Value::String(text) => check_str(text),
            Value::Array(items) => {
                for item in items {
                    match item.get("type").and_then(Value::as_str) {
                        Some("text" | "input_text" | "output_text") => {
                            if let Some(text) = item.get("text").and_then(Value::as_str) {
                                check_str(text)?;
                            }
                        }
                        Some("tool_result") => {
                            if let Some(content) = item.get("content") {
                                check_value(content, check_str)?;
                            }
                        }
                        _ => {}
                    }
                }
                Ok(())
            }
            _ => Ok(()),
        }
    }
    for message in messages {
        for field in ["content", "reasoning_content", "content_blocks"] {
            if let Some(value) = message.get(field) {
                check_value(value, &check_str)?;
            }
        }
    }
    Ok(())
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
fn project_request_controls(input:&Map<String,Value>,request:&mut Map<String,Value>,ids:Value,
    project:impl FnOnce(Value,i64,u64,&Value,&Value)->Map<String,Value>)->Result<Map<String,Value>> {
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
    Ok(result)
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
        self.codec.token_ids(json!({"text":text,"add_special_tokens":false})).map_err(invalid)
    }
    pub fn encode_segments(&self, segments: &[PromptSegment]) -> Result<Vec<u32>> {
        self.codec.encode_segments(segments).map_err(invalid)
    }
    pub fn codec(&self) -> &RequestCodec {
        &self.codec
    }
    pub fn render(&self, messages: Value, generation: bool) -> Result<Vec<Value>> {
        let mut context = self.config.special_tokens.clone();
        context.insert("messages".into(), messages);
        context.insert("add_generation_prompt".into(), json!(generation));
        let name = if self.config.chat_template.is_some() { "chat" } else { "default" };
        self.codec.token_ids(json!({"context":context,"template_name":name})).map_err(invalid)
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
        self.prepare_with_projection(input, allow_media, project_controls,None)
    }

    /// Same normalization and controls, with the token column kept typed.
    pub fn prepare_tokens(&self,input:Map<String,Value>)->Result<(Prepared,Vec<u32>)> {
        self.prepare_tokens_with_media(input, false)
    }

    /// Same normalization and controls with optional media extraction, keeping
    /// `full_text_ids` as a native `Vec<u32>` instead of `Vec<serde_json::Value>`.
    pub fn prepare_tokens_with_media(
        &self,
        input: Map<String, Value>,
        allow_media: bool,
    ) -> Result<(Prepared, Vec<u32>)> {
        let mut ids = Vec::new();
        let mut prepared =
            self.prepare_with_projection(input, allow_media, project_controls, Some(&mut ids))?;
        prepared.fields.shift_remove("full_text_ids");
        Ok((prepared,ids))
    }

    /// Observe the same top-level/extra_body precedence as prepare(). Null at
    /// the top level intentionally blocks extra_body and uses the owned path.
    pub fn borrowed_token_ids(request:&Value)->Option<&Value> {
        request.as_object()?.get("input_ids")
            .or_else(||request.get("extra_body").and_then(|v|v.get("input_ids")))
            .filter(|value|!value.is_null())
    }
    /// Separate only the semantic token column. Media staging and the parser's
    /// original prepare hook still receive every other control unchanged.
    pub fn pretokenized_controls<'a>(fields:impl IntoIterator<Item=(&'a str,&'a Value)>)->Option<Map<String,Value>> {
        let fields=fields.into_iter().collect::<Vec<_>>();
        let request=fields.iter().find(|(name,_)|*name=="input_request")?.1;
        Self::borrowed_token_ids(request)?;
        let object=request.as_object()?;
        let request:Map<String,Value>=object.iter().filter(|(name,_)|name.as_str()!="input_ids").map(|(name,value)| {
            let value=if name=="extra_body" {
                match value {
                    Value::Object(extra)=>Value::Object(extra.iter().filter(|(name,_)|name.as_str()!="input_ids")
                        .map(|(name,value)|(name.clone(),value.clone())).collect()),
                    value=>value.clone(),
                }
            }else{value.clone()};(name.clone(),value)
        }).collect();
        let mut fields:Map<String,Value>=fields.into_iter().map(|(name,value)|(name.to_owned(),
            if name=="input_request" {Value::Null}else{value.clone()})).collect();
        fields.insert("input_request".into(),Value::Object(request));Some(fields)
    }
    /// Pure pretokenized semantics, with the large selected column borrowed.
    /// The default parser's owned prepare() remains the independent oracle.
    pub fn parse_borrowed_tokens(&self,mut input:Map<String,Value>,ids:&Value)->Result<Map<String,Value>> {
        let request=input.remove("input_request").ok_or_else(||invalid("missing input_request"))?;
        let Value::Object(mut request)=request else {return Err(invalid("input_request must be an object"));};
        request.entry("messages").or_insert(json!([]));
        let mut request=chat_request::normalize_owned(request)?;
        chat_request::validate_input_ids(&request,ids)?;
        let mut result=project_request_controls(&input,&mut request,Value::Null,project_controls)?;
        result.shift_remove("full_text_ids");
        Ok(result)
    }
    fn prepare_with_projection(
        &self,
        mut input: Map<String, Value>,
        allow_media: bool,
        project: impl FnOnce(Value, i64, u64, &Value, &Value) -> Map<String, Value>,
        typed_tokens:Option<&mut Vec<u32>>,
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
            let ids=if let Some(output)=typed_tokens {
                // validate_input_ids already checked nonnegative int32 values.
                *output=ids.as_array().unwrap().iter().map(|id|id.as_i64().unwrap() as u32).collect();
                Value::Null
            }else{ids};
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
                        json!(text.join(&self.config.text_part_separator))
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
            let append_tokens: Option<Vec<u32>> = match request.remove("_reload_append_tokens") {
                None | Some(Value::Null) => None,
                Some(Value::Array(items)) => {
                    let mut parsed = Vec::with_capacity(items.len());
                    for item in items {
                        let id = item
                            .as_u64()
                            .and_then(|v| u32::try_from(v).ok())
                            .ok_or_else(|| invalid("_reload_append_tokens entries must be nonnegative u32"))?;
                        parsed.push(id);
                    }
                    Some(parsed)
                }
                Some(_) => return Err(invalid("_reload_append_tokens must be an array")),
            };
            let ids=if let Some(output)=typed_tokens {
                let mut tokens = self.codec.token_ids_typed(job).map_err(invalid)?;
                if let Some(extra) = append_tokens {
                    tokens.extend(extra);
                }
                *output=tokens;
                Value::Null
            }else{
                let mut tokens = self.codec.token_ids(job).map_err(invalid)?;
                if let Some(extra) = append_tokens {
                    tokens.extend(extra.into_iter().map(|id| json!(id)));
                }
                Value::Array(tokens)
            };
            (ids, media)
        };
        let result=project_request_controls(&input,&mut request,ids,project)?;
        Ok(Prepared {
            fields: result,
            request,
            media,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    pub(super) fn parser(template: &str) -> Parser {
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    [("[UNK]".into(), 0), ("hello".into(), 1), ("f".into(), 2)]
                        .into_iter()
                        .collect(),
                )
                .unk_token("[UNK]".into())
                .build()
                .unwrap(),
        );
        Parser::new(Config {
            tokenizer_json: tokenizer.to_string(false).unwrap(),
            chat_template: Some(template.into()),
            chat_templates: HashMap::new(),
            special_tokens: Map::new(),
            content_formats: HashMap::from([("chat".into(), "string".into())]),
            text_part_separator: " ".into(),
            protected_placeholder_tokens: vec![],
        })
        .unwrap()
    }
    #[test]
    fn complete_request_preserves_sampling_and_history_controls() {
        let parser = parser("{{messages[0].content}}");
        let result=parser.parse(json!({"input_request":{"messages":[{"role":"user","content":[{"type":"text","text":"hello"}]}],
            "max_tokens":4,"step":7,"input_extra_infos":{"custom":true},"response_format":{"type":"json_object"}}}).as_object().unwrap().clone()).unwrap();
        assert_eq!(result["full_text_ids"], json!([1]));
        assert_eq!(result["request_step"], 7);
        assert_eq!(result["max_new_tokens"], 4);
        let sampling: Value =
            serde_json::from_str(result["sampling_params"].as_str().unwrap()).unwrap();
        assert!(sampling["json_schema"].is_string());
        assert!(result.get("json_schema").is_none());
        assert_eq!(
            serde_json::from_str::<Value>(result["input_extra_infos"].as_str().unwrap()).unwrap(),
            json!({"custom":true})
        );
    }
    #[test]
    fn tools_are_rendered_from_full_request_and_media_is_not_silently_dropped() {
        let parser = parser("{{tools[0].function.name}}");
        let mut input = json!({"input_request":{"messages":[{"role":"user","content":"hello"}],"max_tokens":2,
            "tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"tool_choice":"required"}});
        let result = parser.parse(input.as_object().unwrap().clone()).unwrap();
        assert_eq!(result["full_text_ids"], json!([2]));
        let sampling: Value =
            serde_json::from_str(result["sampling_params"].as_str().unwrap()).unwrap();
        assert_eq!(sampling["skip_special_tokens"], false);
        input["input_request"]["messages"][0]["content"] =
            json!([{"type":"image_url","image_url":{"url":"x"}}]);
        assert!(parser
            .parse(input.as_object().unwrap().clone())
            .unwrap_err()
            .to_string()
            .contains("explicit adapter"));
    }
    #[test]
    fn plain_json_string_and_zero_budget_are_supported() {
        let parser = parser("{{messages[0].content}}");
        let request =
            json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":0,"raw_text":true});
        let result = parser
            .parse(
                json!({"input_request":request.to_string()})
                    .as_object()
                    .unwrap()
                    .clone(),
            )
            .unwrap();
        assert_eq!(result["full_text_ids"], json!([1]));
        assert_eq!(result["max_new_tokens"], 0);
        assert_eq!(result["request_step"], -1);
    }
    #[test]
    fn pretokenized_text_is_exact_and_keeps_common_controls() {
        let parser = parser("{{missing_template_value}}");
        for request in [
            json!({"input_ids":[2,0,1,2],"max_tokens":256,"step":3,"input_extra_infos":{"x":7}}),
            json!({"extra_body":{"input_ids":[2,0,1,2]},"max_tokens":256,"step":3,"input_extra_infos":{"x":7}}),
        ] {
            let result = parser
                .parse(
                    json!({"input_request":request})
                        .as_object()
                        .unwrap()
                        .clone(),
                )
                .unwrap();
            assert_eq!(result["full_text_ids"], json!([2, 0, 1, 2]));
            assert_eq!(result["max_new_tokens"], 256);
            assert_eq!(result["request_step"], 3);
            assert_eq!(result["input_extra_infos"], "{\"x\":7}");
        }
    }
    #[test]
    fn pretokenized_text_rejects_ambiguous_or_invalid_inputs() {
        let parser = parser("{{messages[0].content}}");
        for ids in [
            json!([]),
            json!([-1]),
            json!([true]),
            json!([1.0]),
            json!([2147483648u64]),
            json!("1"),
            json!([[1]]),
        ] {
            assert!(parser
                .parse(
                    json!({"input_request":{"input_ids":ids,"max_tokens":1}})
                        .as_object()
                        .unwrap()
                        .clone()
                )
                .is_err());
        }
        for (key, value) in [
            ("messages", json!([{"role":"user","content":"hello"}])),
            (
                "tools",
                json!([{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}]),
            ),
            ("raw_text", json!(true)),
            (
                "chat_template_kwargs",
                json!({"add_generation_prompt":false}),
            ),
        ] {
            let mut request = json!({"input_ids":[1],"max_tokens":1});
            request[key] = value;
            assert!(
                parser
                    .parse(
                        json!({"input_request":request})
                            .as_object()
                            .unwrap()
                            .clone()
                    )
                    .is_err(),
                "{key}"
            );
        }
        assert!(parser
            .prepare(
                json!({"input_request":{"input_ids":[1],"max_tokens":1}})
                    .as_object()
                    .unwrap()
                    .clone(),
                true
            )
            .is_err());
    }
    #[test]
    fn history_step_is_request_control_and_crosses_real_engine_sampling_schema() {
        use omni_flow_llm_engine::{wire, TokenRequest};
        let parser = parser("{{messages[0].content}}");
        for pretokenized in [false, true] {
            for (top, nested, expected) in [
                (None, Some(json!(0)), 0),
                (Some(json!(7)), Some(json!(3)), 7),
                (Some(json!(0)), None, 0),
                (None, None, -1),
                (Some(Value::Null), None, -1),
                (None, Some(Value::Null), -1),
                (Some(Value::Null), Some(json!(61440)), 61440),
                (Some(json!(0)), Some(Value::Null), 0),
                (Some(json!(-2)), None, -2),
                (Some(json!(7)), Some(json!("ignored")), 7),
            ] {
                let mut request =
                    json!({"sampling_params":{"max_new_tokens":4,"temperature":0.0,"top_k":1}});
                if pretokenized {
                    request["input_ids"] = json!([1, 2]);
                } else {
                    request["messages"] = json!([{"role":"user","content":"hello"}]);
                }
                if let Some(step) = top {
                    request["step"] = step;
                }
                if let Some(step) = nested {
                    request["sampling_params"]["step"] = step;
                }
                let prepared = parser
                    .prepare(
                        json!({"input_request":request})
                            .as_object()
                            .unwrap()
                            .clone(),
                        false,
                    )
                    .unwrap();
                assert_eq!(prepared.fields["request_step"], expected);
                assert!(prepared.request["sampling_params"].get("step").is_none());
                let sampling: Value =
                    serde_json::from_str(prepared.fields["sampling_params"].as_str().unwrap())
                        .unwrap();
                let mut engine_request = TokenRequest {
                    rid: "step-handoff".into(),
                    input_ids: prepared.fields["full_text_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|id| i32::try_from(id.as_i64().unwrap()).unwrap())
                        .collect(),
                    max_new_tokens: u32::try_from(
                        prepared.fields["max_new_tokens"].as_u64().unwrap(),
                    )
                    .unwrap(),
                    sampling_params: sampling.as_object().unwrap().clone(),
                    sampling_state: None,
                    vocab_size: 100,
                    input_token_domain: Default::default(),
                    context_len: 128,
                    routed_dp_rank: None,
                    routing_key: None,
                    options: None,
                };
                // wire::request performs actual deny_unknown_fields
                // SamplingParams deserialization and normalizes the real ABI.
                let bytes = wire::request(&engine_request, None).unwrap();
                let wire = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
                assert_eq!(
                    wire.as_array().unwrap()[8].as_array().unwrap()[0].as_u64(),
                    Some(4)
                );
                engine_request
                    .sampling_params
                    .insert("step".into(), json!(expected));
                assert!(wire::request(&engine_request, None)
                    .unwrap_err()
                    .to_string()
                    .contains("unknown field `step`"));
            }
        }
    }
    #[test]
    fn selected_invalid_history_step_is_not_silently_replaced() {
        let parser = parser("{{messages[0].content}}");
        for bad in [
            json!(true),
            json!(1.0),
            json!("7"),
            json!([]),
            json!({}),
            json!(9223372036854775808u64),
        ] {
            for top in [false, true] {
                let mut request =
                    json!({"input_ids":[1,2],"sampling_params":{"max_new_tokens":4,"step":7}});
                if top {
                    request["step"] = bad.clone();
                } else {
                    request["sampling_params"]["step"] = bad.clone();
                }
                let error = parser
                    .prepare(
                        json!({"input_request":request})
                            .as_object()
                            .unwrap()
                            .clone(),
                        false,
                    )
                    .err()
                    .unwrap();
                assert!(
                    error.to_string().contains("step must be an integer"),
                    "{error}"
                );
            }
        }
    }
}

#[cfg(test)]
#[path = "text_request_projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
#[path="../tests/oracle/frozen_r26_text_request.rs"]
mod frozen_r26_text_request;
#[cfg(test)]
mod borrowed_token_tests {
    use super::*;
    fn config()->Config {
        let tokenizer=tokenizers::Tokenizer::new(tokenizers::models::wordlevel::WordLevel::builder()
            .vocab([("[UNK]".into(),0),("hello".into(),1)].into_iter().collect())
            .unk_token("[UNK]".into()).build().unwrap());
        Config {tokenizer_json:tokenizer.to_string(false).unwrap(),chat_template:Some("{{messages[0].content}}".into()),
            chat_templates:HashMap::new(),special_tokens:Map::new(),content_formats:HashMap::from([("chat".into(),"string".into())]),
            text_part_separator:" ".into(),protected_placeholder_tokens:vec![]}
    }
    #[test]
    fn original_parser_oracle_matches_borrowed_controls_and_error_order() {
        let config=config();let candidate=Parser::new(config.clone()).unwrap();
        let oracle=frozen_r26_text_request::Parser::new(serde_json::from_value(serde_json::to_value(config).unwrap()).unwrap()).unwrap();
        for ids in [json!([0,1,2147483647]),json!([]),json!([-1]),json!([2147483648u64]),json!([1.5]),json!([true]),json!("bad")] {
            for extra in [false,true] {for step in [json!(7),json!("bad")] {
                let mut request=json!({"sampling_params":{"max_new_tokens":4,"step":2},"step":step,"input_extra_infos":{"keep":true}});
                if extra {request["extra_body"]=json!({"input_ids":ids.clone()});}else{request["input_ids"]=ids.clone();}
                let input=json!({"input_request":request}).as_object().unwrap().clone();
                let expected=oracle.parse(input.clone());let controls=Parser::pretokenized_controls(input.iter().map(|(k,v)|(k.as_str(),v))).unwrap();
                let actual=candidate.parse_borrowed_tokens(controls,Parser::borrowed_token_ids(&input["input_request"]).unwrap());
                match (expected,actual) {
                    (Ok(mut expected),Ok(actual))=>{expected.shift_remove("full_text_ids");assert_eq!(serde_json::to_string(&actual).unwrap(),serde_json::to_string(&expected).unwrap());},
                    (Err(expected),Err(actual))=>assert_eq!(actual.to_string(),expected.to_string()),
                    (expected,actual)=>panic!("oracle mismatch {expected:?} {actual:?}"),
                }
            }}
        }
        let input=json!({"input_request":"{\"input_ids\":[1],\"max_tokens\":4}"}).as_object().unwrap().clone();
        assert!(Parser::pretokenized_controls(input.iter().map(|(k,v)|(k.as_str(),v))).is_none());
        assert!(oracle.parse(input).is_ok());
    }
}

#[cfg(test)]
mod typed_token_tests {
    use super::*;
    #[test]
    fn typed_column_preserves_request_controls_and_errors() {
        let parser=super::tests::parser("{{messages[0].content}}");
        let requests=[
            json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":3,"step":7,"input_extra_infos":{"x":2}}),
            json!({"messages":[{"role":"user","content":""}],"raw_text":true,"max_tokens":0}),
            json!({"input_ids":[0,1,2147483647],"max_tokens":2}),
            json!({"extra_body":{"input_ids":[1,2]},"max_tokens":2}),
            json!({"input_ids":[2147483648u64],"max_tokens":2}),
            json!({"messages":[{"role":"user","content":"hello"}],"max_tokens":2,"step":"bad"}),
            json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"x"}}]}],"max_tokens":2}),
        ];
        for request in requests {
            for serialized in [false,true] {
                let input=json!({"input_request":if serialized {json!(request.to_string())}else{request.clone()}}).as_object().unwrap().clone();
                match (parser.prepare(input.clone(),false),parser.prepare_tokens(input)) {
                    (Ok(mut expected),Ok((actual,ids)))=>{
                        assert_eq!(expected.fields.shift_remove("full_text_ids").unwrap(),json!(ids));
                        assert_eq!(expected.fields,actual.fields);assert_eq!(expected.request,actual.request);assert_eq!(expected.media,actual.media);
                    },
                    (Err(a),Err(b))=>assert_eq!(a.to_string(),b.to_string()),
                    _=>panic!("typed and owned parser disagree: {request}"),
                }
            }
        }
    }
}
