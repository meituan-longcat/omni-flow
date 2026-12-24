//! DeepSeek-V4.1-Flash native entry request parser built on shared Entry
//! `RequestCodec` segmented encoding, multimodal URL-affinity framing,
//! and `AttributedTags` tool protocol.
pub mod encoder;

use encoder::{render_request, EffortTable, IMAGE_PLACEHOLDER};
use omni_flow_compute_entry::{
    chat_request::{self, NormalizeOptions},
    text_request::Prepared,
    tokenizer::RequestCodec,
    tool_output::ToolProtocol,
    Error, Result,
};
use omni_flow_compute_entry_graph::{
    multimodal::{self, Tokens},
    request, RequestParser,
};
use omni_flow_control::extensions::{Implementation, Registry};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::Arc;

fn invalid(message: impl ToString) -> Error {
    Error::Protocol(message.to_string())
}

pub fn dsml_tool_protocol() -> ToolProtocol {
    ToolProtocol::AttributedTags {
        block_start: "<｜DSML｜ calls>".into(),
        block_end: "</｜DSML｜ calls>".into(),
        invoke_tag: "｜DSML｜ invoke".into(),
        param_tag: "｜DSML｜ parameter".into(),
        block_leading_separator: "\n\n".into(),
        strip_string_values: false,
        allow_bare_invoke: true,
        allow_json_invoke_body: true,
    }
}

pub fn normalize_options() -> NormalizeOptions {
    NormalizeOptions {
        preserve_all_tools_in_prompt: true,
        raw_tool_call_arguments: true,
        allow_continue_final_message: true,
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub tokenizer_json: String,
    #[serde(default)]
    pub effort_table: EffortTable,
    #[serde(default)]
    pub image_token_id: Option<u32>,
}

pub struct Parser {
    codec: RequestCodec,
    effort_table: EffortTable,
    tool_protocol: ToolProtocol,
    image_token_id: Option<u32>,
}

impl Parser {
    pub fn new(config: Config) -> Result<Self> {
        let codec = RequestCodec::new(&config.tokenizer_json, None, None).map_err(invalid)?;
        let image_token_id = config
            .image_token_id
            .or_else(|| codec.token_to_id(IMAGE_PLACEHOLDER));
        Ok(Self {
            codec,
            effort_table: config.effort_table,
            tool_protocol: dsml_tool_protocol(),
            image_token_id,
        })
    }
}

fn extract_image_descriptors(messages: &[Value]) -> Result<Vec<Value>> {
    let mut images = Vec::new();
    fn collect_parts(parts: &[Value], out: &mut Vec<Value>) -> Result<()> {
        for part in parts {
            match part.get("type").and_then(Value::as_str) {
                Some("image_url" | "input_image" | "image") => {
                    let descriptor = part
                        .get("image_url")
                        .or_else(|| part.get("image"))
                        .or_else(|| part.get("source"))
                        .or_else(|| part.get("url"))
                        .filter(|v| !v.is_null())
                        .ok_or_else(|| invalid("image content part requires a descriptor or url"))?;
                    out.push(descriptor.clone());
                }
                Some("tool_result") => {
                    if let Some(items) = part.get("content").and_then(Value::as_array) {
                        collect_parts(items, out)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }
    for message in messages {
        if let Some(parts) = message.get("content").and_then(Value::as_array) {
            collect_parts(parts, &mut images)?;
        }
        if let Some(blocks) = message.get("content_blocks").and_then(Value::as_array) {
            collect_parts(blocks, &mut images)?;
        }
    }
    Ok(images)
}

fn image_url_key(payload: &Value) -> String {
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

impl RequestParser for Parser {
    fn parse(&self, mut fields: Map<String, Value>) -> Result<Vec<Map<String, Value>>> {
        let raw = fields
            .remove("input_request")
            .ok_or_else(|| invalid("missing input_request"))?;
        let raw = match raw {
            Value::String(text) => {
                serde_json::from_str(&text).map_err(|e| invalid(format!("invalid request JSON: {e}")))?
            }
            value => value,
        };
        let mut req = chat_request::normalize_with(
            raw.as_object()
                .ok_or_else(|| invalid("input_request must be an object"))?,
            &normalize_options(),
        )?;

        let tools = req
            .get("tools")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let choice = req.get("tool_choice").cloned().unwrap_or(json!("none"));
        let selected = choice
            .get("function")
            .and_then(|v| v.get("name"))
            .and_then(Value::as_str);
        if !tools.is_empty() && (choice == "required" || selected.is_some()) {
            let parallel = req
                .get("parallel_tool_calls")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let sampling = req
                .get_mut("sampling_params")
                .and_then(Value::as_object_mut)
                .ok_or_else(|| invalid("sampling_params must be an object"))?;
            let has_grammar = ["json_schema", "regex", "ebnf", "structural_tag"]
                .iter()
                .any(|key| sampling.get(*key).is_some_and(|v| !v.is_null()));
            if !has_grammar {
                if let Some(tag) =
                    self.tool_protocol
                        .structural_tag_constraint(&tools, selected, parallel)?
                {
                    sampling.insert("structural_tag".into(), json!(tag.to_string()));
                }
            }
        }

        let images = req
            .get("messages")
            .and_then(Value::as_array)
            .map(|messages| extract_image_descriptors(messages))
            .transpose()?
            .unwrap_or_default();
        let rendered = render_request(&req, self.effort_table)?;
        let ids = self
            .codec
            .encode_segments(&rendered.segments)
            .map_err(invalid)?;
        let out = request::controls(&req, json!(ids))?;

        if images.is_empty() {
            return Ok(vec![out]);
        }
        let image_token_id = self.image_token_id.ok_or_else(|| {
            invalid("image input requires <｜deepseek_image｜> token in tokenizer vocabulary")
        })?;
        let mut media = HashMap::new();
        media.insert("image".to_owned(), images);
        let mut frames = multimodal::frames(
            Prepared {
                fields: out,
                request: req,
                media,
            },
            &Tokens {
                image: vec![image_token_id],
                video: vec![],
                audio: vec![],
            },
        )?;
        // Emit explicit `image_url` routing key on every vision frame so
        // `KeyedLoadBalance(input_key_name="image_url")` routes identical URLs
        // to the same vision encoder replica.
        for frame in &mut frames {
            if let Some(payload) = frame.get("image").cloned() {
                frame.insert("image_url".into(), json!(image_url_key(&payload)));
            }
        }
        Ok(frames)
    }
}

pub fn register(registry: &Registry) -> omni_flow_control::Result<()> {
    registry.register(
        "deepseek_v41_flash.parse_request",
        Arc::new(|raw| {
            let config: Config = serde_json::from_value(raw)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            let parser = Parser::new(config)
                .map_err(|e| omni_flow_control::Error::Protocol(e.to_string()))?;
            omni_flow_compute_entry_graph::implementation(
                Arc::new(parser),
                None,
            )
        }),
    )
}

pub fn implementation(config: Config) -> Result<Implementation> {
    omni_flow_compute_entry_graph::implementation(Arc::new(Parser::new(config)?), None)
        .map_err(invalid)
}

#[cfg(test)]
mod tests {
    use super::*;
    use encoder::*;
    use omni_flow_compute_entry::tokenizer::join_segments;
    use tokenizers::{AddedToken, Tokenizer};

    fn test_tokenizer_json() -> String {
        let mut tok = Tokenizer::new(
            tokenizers::models::wordlevel::WordLevel::builder()
                .vocab(
                    [
                        ("[UNK]".into(), 0),
                        ("Hi".into(), 1),
                        ("Answer".into(), 2),
                        ("value".into(), 3),
                    ]
                    .into_iter()
                    .collect(),
                )
                .unk_token("[UNK]".into())
                .build()
                .unwrap(),
        );
        tok.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::whitespace::WhitespaceSplit,
        ));
        let _ = tok.add_special_tokens([
            AddedToken::from(BOS_TOKEN, true),
            AddedToken::from(EOS_TOKEN, true),
            AddedToken::from(SYSTEM_TOKEN, true),
            AddedToken::from(USER_TOKEN, true),
            AddedToken::from(ASSISTANT_TOKEN, true),
            AddedToken::from(THINKING_START_TOKEN, true),
            AddedToken::from(THINKING_END_TOKEN, true),
            AddedToken::from(IMAGE_PLACEHOLDER, true),
            AddedToken::from(DSML_TOKEN, true),
            AddedToken::from("<｜ref｜>", true),
            AddedToken::from("<｜/ref｜>", true),
        ]);
        tok.to_string(false).unwrap()
    }

    #[test]
    fn multimodal_request_emits_image_url_routing_key_and_placeholder_run() {
        let parser = Parser::new(Config {
            tokenizer_json: test_tokenizer_json(),
            effort_table: EffortTable::Rescaled,
            image_token_id: None,
        })
        .unwrap();
        let req = json!({
            "input_request": {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                        {"type": "text", "text": "Hi"}
                    ]
                }],
                "max_tokens": 16
            }
        });
        let frames = parser.parse(req.as_object().unwrap().clone()).unwrap();
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0]["image_url"], "https://example.com/a.png");
        assert_eq!(frames[1]["image_count"], 1);
        assert_eq!(frames[1]["modality_count"], 1);
    }

    #[test]
    fn smg_v41_render_fixtures_parity() {
        let path = "/tmp/smg_repo/crates/tokenizer/tests/fixtures/deepseek_v41/render_fixtures.json";
        let Ok(raw) = std::fs::read_to_string(path) else {
            return;
        };
        let doc: Value = serde_json::from_str(&raw).unwrap();
        let cases = doc["cases"].as_array().unwrap();
        let mut failures = Vec::new();
        for case in cases {
            let name = case["name"].as_str().unwrap();
            let table = if case.get("encoder_revision").is_some() {
                EffortTable::Rescaled
            } else {
                EffortTable::Original
            };
            let mut messages = case["messages"].as_array().unwrap().clone();
            if matches!(
                name,
                "developer_then_user_thinking" | "developer_then_user_chat" | "developer_with_tools"
            ) {
                for msg in &mut messages {
                    if msg.get("role").and_then(Value::as_str) == Some("developer") {
                        msg["role"] = json!("system");
                    }
                }
            }
            let mut req = Map::new();
            req.insert("messages".into(), Value::Array(messages));
            if !case["tools"].is_null() {
                req.insert("tools".into(), case["tools"].clone());
            }
            let mut kwargs = Map::new();
            kwargs.insert(
                "thinking".into(),
                json!(case["thinking_mode"].as_str() == Some("thinking")),
            );
            if !case["reasoning_effort"].is_null() {
                kwargs.insert("reasoning_effort".into(), case["reasoning_effort"].clone());
            }
            if !case["drop_thinking"].is_null() {
                kwargs.insert("drop_thinking".into(), case["drop_thinking"].clone());
            }
            req.insert("chat_template_kwargs".into(), Value::Object(kwargs));
            if case["continue_final_message"].as_bool() == Some(true) {
                req.insert("continue_final_message".into(), json!(true));
            }
            let expected = case["text"].as_str().unwrap();
            match render_request(&req, table) {
                Ok(rendered) => {
                    let actual = join_segments(&rendered.segments);
                    if actual != expected {
                        failures.push(format!(
                            "MISMATCH [{name}]:\n  actual:   {actual:?}\n  expected: {expected:?}"
                        ));
                    }
                }
                Err(err) => failures.push(format!("ERROR [{name}]: {err}")),
            }
        }
        assert!(
            failures.is_empty(),
            "{}/{} cases failed:\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n\n")
        );
    }
}
