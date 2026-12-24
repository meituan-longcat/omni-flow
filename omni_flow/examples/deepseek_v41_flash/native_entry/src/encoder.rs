//! DeepSeek-V4.1-Flash chat encoder producing isolated `PromptSegment` lists
//! for the shared `RequestCodec`.
use omni_flow_compute_entry::{
    text_request::validate_no_protected_placeholders, tokenizer::PromptSegment, Error, Result,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

pub const BOS_TOKEN: &str = "<｜begin▁of▁sentence｜>";
pub const EOS_TOKEN: &str = "<｜end▁of▁sentence｜>";
pub const SYSTEM_TOKEN: &str = "<｜System｜>";
pub const USER_TOKEN: &str = "<｜User｜>";
pub const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
pub const LATEST_REMINDER_TOKEN: &str = "<｜latest_reminder｜>";
pub const THINKING_START_TOKEN: &str = "<think>";
pub const THINKING_END_TOKEN: &str = "</think>";
pub const IMAGE_PLACEHOLDER: &str = "<｜deepseek_image｜>";
pub const DSML_TOKEN: &str = "｜DSML｜";
pub const DSML_BLOCK_NAME: &str = " calls";
pub const DSML_INVOKE_NAME: &str = " invoke";
pub const DSML_PARAM_NAME: &str = " parameter";

const GROUNDING_TOKENS: [&str; 8] = [
    "<｜ref｜>",
    "<｜/ref｜>",
    "<｜box｜>",
    "<｜/box｜>",
    "<｜point｜>",
    "<｜/point｜>",
    "<｜polygon｜>",
    "<｜/polygon｜>",
];

fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(message.into())
}

fn task_sp_token(task: &str) -> Option<&'static str> {
    match task {
        "action" => Some("<｜action｜>"),
        "query" => Some("<｜query｜>"),
        "authority" => Some("<｜authority｜>"),
        "domain" => Some("<｜domain｜>"),
        "title" => Some("<｜title｜>"),
        "read_url" => Some("<｜read_url｜>"),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EffortTable {
    Original,
    #[default]
    Rescaled,
}

impl EffortTable {
    pub fn detect_from_encoder_source(source: &str) -> Self {
        let Some(after) = source.split_once("REASONING_EFFORT_MAPPINGS").map(|(_, tail)| tail) else {
            return Self::Rescaled;
        };
        let Some(after_low) = after.split_once("\"low\"").map(|(_, tail)| tail) else {
            return Self::Rescaled;
        };
        let digits: String = after_low
            .chars()
            .skip_while(|ch| !ch.is_ascii_digit())
            .take_while(|ch| ch.is_ascii_digit())
            .collect();
        if digits == "25" {
            Self::Original
        } else {
            Self::Rescaled
        }
    }

    pub fn resolve_budget(self, value: &Value) -> Result<Option<u8>> {
        match value {
            Value::Null => Ok(None),
            Value::String(raw) => {
                let trimmed = raw.trim();
                match trimmed {
                    "none" | "minimal" => Ok(None),
                    "low" => Ok(Some(match self {
                        Self::Original => 25,
                        Self::Rescaled => 50,
                    })),
                    "medium" => Ok(Some(match self {
                        Self::Original => 50,
                        Self::Rescaled => 62,
                    })),
                    "high" => Ok(Some(match self {
                        Self::Original => 50,
                        Self::Rescaled => 75,
                    })),
                    "xhigh" => Ok(Some(75)),
                    "max" => Ok(Some(100)),
                    other => {
                        if let Ok(int_val) = other.parse::<u64>() {
                            if (1..=100).contains(&int_val) {
                                return Ok(Some(int_val as u8));
                            }
                        }
                        if let Ok(float_val) = other.parse::<f64>() {
                            if (0.0..=0.99).contains(&float_val) {
                                return Ok(Some((float_val * 100.0).round_ties_even().max(1.0) as u8));
                            }
                        }
                        Err(invalid(format!(
                            "invalid DeepSeek-V4.1 reasoning_effort: {other}"
                        )))
                    }
                }
            }
            Value::Number(number) => {
                if let Some(int_val) = number.as_u64() {
                    if (1..=100).contains(&int_val) {
                        return Ok(Some(int_val as u8));
                    }
                }
                if let Some(float_val) = number.as_f64() {
                    if (0.0..=0.99).contains(&float_val) {
                        return Ok(Some((float_val * 100.0).round_ties_even().max(1.0) as u8));
                    }
                }
                Err(invalid(format!(
                    "invalid numeric DeepSeek-V4.1 reasoning_effort: {number}"
                )))
            }
            _ => Err(invalid("reasoning_effort must be a string or number")),
        }
    }
}

pub struct RenderedPrompt {
    pub segments: Vec<PromptSegment>,
    pub thinking_enabled: bool,
}

pub fn resolve_thinking_mode(request: &Map<String, Value>) -> Result<bool> {
    let kwargs = request
        .get("chat_template_kwargs")
        .and_then(Value::as_object);
    for key in ["thinking", "enable_thinking"] {
        if let Some(value) = kwargs.and_then(|map| map.get(key)).filter(|v| !v.is_null()) {
            return Ok(truthy(value));
        }
    }
    if let Some(effort) = kwargs
        .and_then(|map| map.get("reasoning_effort"))
        .or_else(|| request.get("reasoning_effort"))
        .and_then(Value::as_str)
    {
        let trimmed = effort.trim();
        if matches!(trimmed, "none" | "minimal") {
            return Ok(false);
        }
        if matches!(trimmed, "low" | "medium" | "high" | "xhigh" | "max") {
            return Ok(true);
        }
    }
    if let Some(value) = request.get("thinking").filter(|v| !v.is_null()) {
        return Ok(truthy(value));
    }
    Ok(true)
}

fn truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(v) => *v,
        Value::Number(v) => v.as_f64() != Some(0.0),
        Value::String(v) => !v.is_empty(),
        Value::Array(v) => !v.is_empty(),
        Value::Object(v) => !v.is_empty(),
    }
}

fn push_text_with_grounding(segments: &mut Vec<PromptSegment>, text: &str) {
    if !text.contains('<') {
        if !text.is_empty() {
            segments.push(PromptSegment::text(text));
        }
        return;
    }
    let mut cursor = 0usize;
    while cursor < text.len() {
        let mut next: Option<(usize, &str)> = None;
        for token in GROUNDING_TOKENS {
            if let Some(rel) = text[cursor..].find(token) {
                let pos = cursor + rel;
                if next.is_none_or(|(best, _)| pos < best) {
                    next = Some((pos, token));
                }
            }
        }
        match next {
            Some((pos, token)) => {
                if pos > cursor {
                    segments.push(PromptSegment::text(&text[cursor..pos]));
                }
                segments.push(PromptSegment::control(token));
                cursor = pos + token.len();
            }
            None => {
                segments.push(PromptSegment::text(&text[cursor..]));
                break;
            }
        }
    }
}

fn render_content_parts(parts: &[Value], out: &mut Vec<PromptSegment>) -> Result<()> {
    let mut first = true;
    for part in parts {
        let kind = part.get("type").and_then(Value::as_str).unwrap_or("");
        if !first {
            out.push(PromptSegment::text("\n\n"));
        }
        first = false;
        match kind {
            "text" | "input_text" | "output_text" => {
                let text = part.get("text").and_then(Value::as_str).unwrap_or("");
                if !text.is_empty() {
                    out.push(PromptSegment::text(text));
                }
            }
            "image" | "image_url" | "input_image" => {
                out.push(PromptSegment::control(IMAGE_PLACEHOLDER));
            }
            "image_pil" => {
                out.push(PromptSegment::control(IMAGE_PLACEHOLDER));
            }
            other => {
                return Err(invalid(format!(
                    "unsupported DeepSeek-V4.1 content part type: {other}"
                )));
            }
        }
    }
    Ok(())
}

fn render_tools_block(tools: &[Value], out: &mut Vec<PromptSegment>) -> Result<()> {
    if tools.is_empty() {
        return Ok(());
    }
    out.push(PromptSegment::text(
        "\n\n## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<",
    ));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_BLOCK_NAME}>\" block like the following:\n\n<"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_BLOCK_NAME}>\n<"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_INVOKE_NAME} name=\"$TOOL_NAME\">\n<"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_PARAM_NAME} name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_PARAM_NAME}>\n...\n</"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_INVOKE_NAME}>\n<"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_INVOKE_NAME} name=\"$TOOL_NAME2\">\n...\n</"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_INVOKE_NAME}>\n</"
    )));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!(
        "{DSML_BLOCK_NAME}>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n"
    )));
    for (idx, tool) in tools.iter().enumerate() {
        if idx > 0 {
            out.push(PromptSegment::text("\n"));
        }
        let func = tool
            .get("function")
            .unwrap_or(tool);
        out.push(PromptSegment::text(python_json(func)));
    }
    out.push(PromptSegment::text(
        "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n",
    ));
    Ok(())
}

fn render_response_format(response_format: Option<&Value>, out: &mut Vec<PromptSegment>) {
    let Some(rf) = response_format.filter(|v| truthy(v)) else {
        return;
    };
    let schema = match rf {
        Value::String(s) => s.clone(),
        other => python_json(other),
    };
    out.push(PromptSegment::text(format!(
        "\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n{schema}"
    )));
}

fn render_tool_calls(tool_calls: &[Value], out: &mut Vec<PromptSegment>) -> Result<()> {
    if tool_calls.is_empty() {
        return Ok(());
    }
    out.push(PromptSegment::text("\n\n<"));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!("{DSML_BLOCK_NAME}>\n")));
    for (call_idx, call) in tool_calls.iter().enumerate() {
        if call_idx > 0 {
            out.push(PromptSegment::text("\n"));
        }
        let func = call
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("assistant tool_call requires function object"))?;
        let name = func
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| invalid("assistant tool_call requires function name"))?;
        out.push(PromptSegment::text("<"));
        out.push(PromptSegment::control(DSML_TOKEN));
        out.push(PromptSegment::text(format!(
            "{DSML_INVOKE_NAME} name=\"{name}\">\n"
        )));
        let raw_args = func.get("arguments").unwrap_or(&Value::Null);
        let mut parsed = raw_args.clone();
        for _ in 0..2 {
            let Value::String(text) = &parsed else {
                break;
            };
            match serde_json::from_str::<Value>(text) {
                Ok(val) => parsed = val,
                Err(_) => break,
            }
        }
        let params: Vec<(&str, &Value)> = match parsed.as_object() {
            Some(obj) => obj.iter().map(|(k, v)| (k.as_str(), v)).collect(),
            None => vec![("arguments", raw_args)],
        };
        for (p_idx, (key, value)) in params.iter().enumerate() {
            if p_idx > 0 {
                out.push(PromptSegment::text("\n"));
            }
            let (is_str, rendered) = match value {
                Value::String(s) => ("true", s.clone()),
                other => ("false", python_json(other)),
            };
            out.push(PromptSegment::text("<"));
            out.push(PromptSegment::control(DSML_TOKEN));
            out.push(PromptSegment::text(format!(
                "{DSML_PARAM_NAME} name=\"{key}\" string=\"{is_str}\">{rendered}</"
            )));
            out.push(PromptSegment::control(DSML_TOKEN));
            out.push(PromptSegment::text(format!("{DSML_PARAM_NAME}>")));
        }
        out.push(PromptSegment::text("\n</"));
        out.push(PromptSegment::control(DSML_TOKEN));
        out.push(PromptSegment::text(format!("{DSML_INVOKE_NAME}>")));
    }
    out.push(PromptSegment::text("\n</"));
    out.push(PromptSegment::control(DSML_TOKEN));
    out.push(PromptSegment::text(format!("{DSML_BLOCK_NAME}>")));
    Ok(())
}

fn holds_tool_results_alone(message: &Value) -> bool {
    message
        .get("content_blocks")
        .and_then(Value::as_array)
        .is_some_and(|blocks| {
            !blocks.is_empty()
                && !blocks.iter().any(|block| {
                    matches!(
                        block.get("type").and_then(Value::as_str),
                        Some("text" | "image" | "image_url" | "input_image")
                    )
                })
        })
}

fn find_last_turn_index(messages: &[Value]) -> Option<usize> {
    (0..messages.len()).rev().find(|&index| {
        let message = &messages[index];
        let role = message.get("role").and_then(Value::as_str);
        let counts = matches!(role, Some("user" | "developer")) || (role == Some("system") && index > 0);
        counts && !holds_tool_results_alone(message)
    })
}

fn merge_tool_messages(messages: Vec<Value>) -> Vec<Value> {
    let mut merged: Vec<Value> = Vec::with_capacity(messages.len());
    for msg in messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "tool" {
            let mut block = json!({
                "type": "tool_result",
                "content": msg.get("content").cloned().unwrap_or(json!("")),
            });
            if let Some(id) = msg
                .get("tool_call_id")
                .or_else(|| msg.get("tool_use_id"))
                .and_then(Value::as_str)
            {
                block["tool_use_id"] = json!(id);
            }
            if let Some(prev) = merged.last_mut().filter(|m| m["role"] == "user") {
                let existing_text = prev
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                    .map(str::to_owned);
                let blocks = prev
                    .as_object_mut()
                    .unwrap()
                    .entry("content_blocks")
                    .or_insert_with(|| {
                        let mut existing = Vec::new();
                        if let Some(text) = existing_text {
                            existing.push(json!({"type": "text", "text": text}));
                        }
                        Value::Array(existing)
                    });
                blocks.as_array_mut().unwrap().push(block);
            } else {
                merged.push(json!({
                    "role": "user",
                    "content": "",
                    "content_blocks": [block],
                }));
            }
        } else if role == "user"
            && merged.last().is_some_and(|prev| {
                prev["role"] == "user" && prev.get("task").is_none_or(Value::is_null)
            })
        {
            let prev = merged.last_mut().unwrap();
            if prev.get("content_blocks").is_none() {
                let mut initial = Vec::new();
                match prev.get("content") {
                    Some(Value::String(text)) => {
                        initial.push(json!({"type": "text", "text": text}));
                    }
                    Some(Value::Array(parts)) => initial.extend(parts.iter().cloned()),
                    _ => {}
                }
                prev.as_object_mut()
                    .unwrap()
                    .insert("content_blocks".into(), Value::Array(initial));
            }
            let blocks = prev["content_blocks"].as_array_mut().unwrap();
            match msg.get("content") {
                Some(Value::String(text)) => {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                Some(Value::Array(parts)) => {
                    blocks.extend(parts.iter().cloned());
                }
                _ => {}
            }
        } else {
            merged.push(msg);
        }
    }
    merged
}

fn sort_tool_results_by_call_order(mut messages: Vec<Value>) -> Vec<Value> {
    let mut last_tool_call_order: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    for msg in &mut messages {
        let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "assistant" {
            if let Some(calls) = msg.get("tool_calls").and_then(Value::as_array) {
                last_tool_call_order.clear();
                for (idx, call) in calls.iter().enumerate() {
                    let id = call
                        .get("id")
                        .and_then(Value::as_str)
                        .or_else(|| call.get("function").and_then(|f| f.get("id")).and_then(Value::as_str));
                    if let Some(id) = id {
                        last_tool_call_order.insert(id.to_owned(), idx);
                    }
                }
            }
        } else if role == "user" {
            if let Some(blocks) = msg.get("content_blocks").and_then(Value::as_array) {
                let tool_blocks: Vec<Value> = blocks
                    .iter()
                    .filter(|b| b.get("type").and_then(Value::as_str) == Some("tool_result"))
                    .cloned()
                    .collect();
                if tool_blocks.len() > 1 && !last_tool_call_order.is_empty() {
                    let mut sorted = tool_blocks;
                    sorted.sort_by_key(|b| {
                        b.get("tool_use_id")
                            .and_then(Value::as_str)
                            .and_then(|id| last_tool_call_order.get(id).copied())
                            .unwrap_or(0)
                    });
                    let mut sorted_idx = 0usize;
                    let mut rebuilt = Vec::with_capacity(blocks.len());
                    for block in blocks {
                        if block.get("type").and_then(Value::as_str) == Some("tool_result") {
                            rebuilt.push(sorted[sorted_idx].clone());
                            sorted_idx += 1;
                        } else {
                            rebuilt.push(block.clone());
                        }
                    }
                    msg["content_blocks"] = Value::Array(rebuilt);
                }
            }
        }
    }
    messages
}

/// Render a normalized OpenAI chat request into DeepSeek-V4.1-Flash prompt
/// segments with control-token isolation.
pub fn render_request(
    request: &Map<String, Value>,
    effort_table: EffortTable,
) -> Result<RenderedPrompt> {
    let raw_messages = request
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("messages must be an array"))?;
    if raw_messages.is_empty() {
        return Err(invalid("messages must not be empty"));
    }
    validate_no_protected_placeholders(raw_messages, &[IMAGE_PLACEHOLDER.to_owned()])?;

    let thinking_enabled = resolve_thinking_mode(request)?;
    let kwargs = request
        .get("chat_template_kwargs")
        .and_then(Value::as_object);
    let drop_thinking = kwargs
        .and_then(|map| map.get("drop_thinking"))
        .filter(|v| !v.is_null())
        .map(truthy)
        .unwrap_or(true);
    let effort_value = kwargs
        .and_then(|map| map.get("reasoning_effort"))
        .or_else(|| request.get("reasoning_effort"));
    let effort_budget = match effort_value {
        Some(v) => effort_table.resolve_budget(v)?,
        None => None,
    }
    .unwrap_or_else(|| match effort_table {
        EffortTable::Original => 50,
        EffortTable::Rescaled => 75,
    });
    let continue_final = request
        .get("continue_final_message")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let tools = request
        .get("tools")
        .and_then(Value::as_array)
        .filter(|items| !items.is_empty())
        .cloned();

    let mut messages = sort_tool_results_by_call_order(merge_tool_messages(raw_messages.clone()));
    let effective_drop_thinking = drop_thinking
        && tools.is_none()
        && !messages.iter().any(|m| {
            m.get("tools")
                .and_then(Value::as_array)
                .is_some_and(|t| !t.is_empty())
        });
    if let Some(task) = request.get("task").and_then(Value::as_str) {
        let Some(target) = messages
            .iter_mut()
            .enumerate()
            .rev()
            .find(|(idx, m)| {
                let role = m.get("role").and_then(Value::as_str);
                matches!(role, Some("user" | "developer")) || (role == Some("system") && *idx > 0)
            })
            .map(|(_, m)| m)
        else {
            return Err(invalid("task requires a user, developer, or mid-conversation system message"));
        };
        target.as_object_mut().unwrap().insert("task".into(), json!(task));
    }
    if continue_final
        && messages
            .last()
            .is_some_and(|m| m.get("role").and_then(Value::as_str) == Some("assistant"))
    {
        messages
            .last_mut()
            .unwrap()
            .as_object_mut()
            .unwrap()
            .insert("wo_eos".into(), Value::Bool(true));
    }
    let tool_carrier = if tools.is_some() {
        match messages
            .iter()
            .position(|m| m.get("role").and_then(Value::as_str) == Some("system"))
        {
            Some(idx) => Some(idx),
            None => {
                messages.insert(0, json!({"role": "system", "content": ""}));
                Some(0)
            }
        }
    } else {
        None
    };

    let last_turn_idx = find_last_turn_index(&messages);
    let mut segments = Vec::new();
    segments.push(PromptSegment::control(BOS_TOKEN));

    for (index, message) in messages.iter().enumerate() {
        let role = message.get("role").and_then(Value::as_str).unwrap_or("");
        let effort_prefix = if index == 0 && thinking_enabled {
            Some(format!(
                "Reasoning Effort: {effort_budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n"
            ))
        } else {
            None
        };
        if index == 0 && (effort_prefix.is_some() || role == "system") {
            segments.push(PromptSegment::control(SYSTEM_TOKEN));
        }
        if let Some(prefix) = effort_prefix {
            segments.push(PromptSegment::text(prefix));
        }

        match role {
            "system" => {
                if index > 0 {
                    segments.push(PromptSegment::control(SYSTEM_TOKEN));
                }
                match message.get("content") {
                    Some(Value::String(text)) if !text.is_empty() => {
                        segments.push(PromptSegment::text(text));
                    }
                    Some(Value::Array(parts)) => render_content_parts(parts, &mut segments)?,
                    _ => {}
                }
                let msg_tools = message
                    .get("tools")
                    .and_then(Value::as_array)
                    .filter(|t| !t.is_empty());
                if let Some(mt) = msg_tools {
                    render_tools_block(mt, &mut segments)?;
                } else if tool_carrier == Some(index) {
                    if let Some(tools) = &tools {
                        render_tools_block(tools, &mut segments)?;
                    }
                }
                render_response_format(message.get("response_format"), &mut segments);
            }
            "developer" => {
                let content = message.get("content").and_then(Value::as_str).unwrap_or("");
                if content.is_empty() {
                    return Err(invalid("DeepSeek-V4.1 developer message cannot be empty"));
                }
                segments.push(PromptSegment::control(USER_TOKEN));
                segments.push(PromptSegment::text(content));
                if let Some(mt) = message
                    .get("tools")
                    .and_then(Value::as_array)
                    .filter(|t| !t.is_empty())
                {
                    render_tools_block(mt, &mut segments)?;
                }
                render_response_format(message.get("response_format"), &mut segments);
            }
            "user" => {
                segments.push(PromptSegment::control(USER_TOKEN));
                if let Some(blocks) = message.get("content_blocks").and_then(Value::as_array) {
                    for (block_idx, block) in blocks.iter().enumerate() {
                        if block_idx > 0 {
                            segments.push(PromptSegment::text("\n\n"));
                        }
                        match block.get("type").and_then(Value::as_str) {
                            Some("text" | "input_text" | "output_text") => {
                                if let Some(text) = block.get("text").and_then(Value::as_str) {
                                    segments.push(PromptSegment::text(text));
                                }
                            }
                            Some("image" | "image_url" | "input_image" | "image_pil") => {
                                segments.push(PromptSegment::control(IMAGE_PLACEHOLDER));
                            }
                            Some("tool_result") => {
                                segments.push(PromptSegment::text("<tool_result>"));
                                match block.get("content") {
                                    Some(Value::String(text)) => {
                                        segments.push(PromptSegment::text(text));
                                    }
                                    Some(Value::Array(parts)) => {
                                        render_content_parts(parts, &mut segments)?;
                                    }
                                    Some(other) => {
                                        segments.push(PromptSegment::text(
                                            serde_json::to_string(other)
                                                .map_err(|e| invalid(e.to_string()))?,
                                        ));
                                    }
                                    None => {}
                                }
                                segments.push(PromptSegment::text("</tool_result>"));
                            }
                            Some(other) => {
                                segments.push(PromptSegment::text(format!("[Unsupported {other}]")));
                            }
                            None => {}
                        }
                    }
                } else {
                    match message.get("content") {
                        Some(Value::String(text)) if !text.is_empty() => {
                            segments.push(PromptSegment::text(text));
                        }
                        Some(Value::Array(parts)) => render_content_parts(parts, &mut segments)?,
                        _ => {}
                    }
                }
            }
            "latest_reminder" => {
                segments.push(PromptSegment::control(LATEST_REMINDER_TOKEN));
                if let Some(text) = message.get("content").and_then(Value::as_str) {
                    segments.push(PromptSegment::text(text));
                }
            }
            "assistant" => {
                let keep_reasoning = thinking_enabled
                    && (!effective_drop_thinking || last_turn_idx.is_some_and(|last| index > last));
                if keep_reasoning {
                    if let Some(reasoning) = message
                        .get("reasoning_content")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        push_text_with_grounding(&mut segments, reasoning);
                    }
                    segments.push(PromptSegment::control(THINKING_END_TOKEN));
                }
                if let Some(content) = message.get("content").and_then(Value::as_str) {
                    push_text_with_grounding(&mut segments, content);
                }
                if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                    render_tool_calls(calls, &mut segments)?;
                }
                let wo_eos = message
                    .get("wo_eos")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                if !wo_eos {
                    segments.push(PromptSegment::control(EOS_TOKEN));
                }
            }
            other => return Err(invalid(format!("unsupported message role: {other}"))),
        }

        let emit_transition = match messages.get(index + 1) {
            Some(next) => matches!(
                next.get("role").and_then(Value::as_str),
                Some("assistant" | "latest_reminder")
            ),
            None => true,
        };
        if emit_transition {
            if let Some(task) = message.get("task").and_then(Value::as_str) {
                let token = task_sp_token(task)
                    .ok_or_else(|| invalid(format!("invalid DeepSeek-V4.1 task: {task}")))?;
                if task == "action" {
                    segments.push(PromptSegment::control(ASSISTANT_TOKEN));
                    segments.push(PromptSegment::control(if thinking_enabled {
                        THINKING_START_TOKEN
                    } else {
                        THINKING_END_TOKEN
                    }));
                }
                segments.push(PromptSegment::control(token));
            } else if matches!(role, "user" | "developer") || (role == "system" && index > 0) {
                segments.push(PromptSegment::control(ASSISTANT_TOKEN));
                let opens_thinking = thinking_enabled
                    && (!effective_drop_thinking
                        || last_turn_idx.is_some_and(|last| index >= last));
                segments.push(PromptSegment::control(if opens_thinking {
                    THINKING_START_TOKEN
                } else {
                    THINKING_END_TOKEN
                }));
            }
        }
    }

    Ok(RenderedPrompt {
        segments,
        thinking_enabled,
    })
}
fn python_json(value: &Value) -> String {
    fn write_val(value: &Value, out: &mut String) {
        match value {
            Value::Null => out.push_str("null"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Number(n) => out.push_str(&n.to_string()),
            Value::String(s) => out.push_str(&serde_json::to_string(s).unwrap()),
            Value::Array(items) => {
                out.push('[');
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    write_val(item, out);
                }
                out.push(']');
            }
            Value::Object(map) => {
                out.push('{');
                for (idx, (k, v)) in map.iter().enumerate() {
                    if idx > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(&serde_json::to_string(k).unwrap());
                    out.push_str(": ");
                    write_val(v, out);
                }
                out.push('}');
            }
        }
    }
    let mut out = String::new();
    write_val(value, &mut out);
    out
}
