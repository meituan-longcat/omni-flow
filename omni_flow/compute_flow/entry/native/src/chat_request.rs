//! Request semantics shared by HTTP and graph callers. No transport or model identity.
//! The sole execution policy is sampling_params; tool definitions remain template data.
use crate::{Error, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::HashSet;

/// Explicit normalization policy declared by a caller or protocol adapter.
/// All defaults preserve existing OpenAI/Jinja behavior.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct NormalizeOptions {
    /// Keep all declared request tools in `chat_template_kwargs.tools` even when
    /// `tool_choice` is `"none"` or selects a single function, and do not
    /// auto-inject the JSON-array `json_schema` fallback constraint.
    pub preserve_all_tools_in_prompt: bool,
    /// Keep historical assistant `tool_calls[].function.arguments` strings
    /// verbatim instead of parsing them into JSON objects in `template_messages`.
    pub raw_tool_call_arguments: bool,
    /// Allow `continue_final_message` to be passed through without rejection.
    pub allow_continue_final_message: bool,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::Protocol(message.into())
}
const GRAMMARS: [&str; 4] = ["json_schema", "regex", "ebnf", "structural_tag"];
pub const SAMPLING_FIELDS: &[(&str, &str)] = &[
    ("max_new_tokens", "max_new_tokens"),
    ("max_completion_tokens", "max_new_tokens"),
    ("max_tokens", "max_new_tokens"),
    ("temperature", "temperature"),
    ("top_p", "top_p"),
    ("top_k", "top_k"),
    ("min_p", "min_p"),
    ("repetition_penalty", "repetition_penalty"),
    ("frequency_penalty", "frequency_penalty"),
    ("presence_penalty", "presence_penalty"),
    ("stop", "stop"),
    ("stop_token_ids", "stop_token_ids"),
    ("stop_regex", "stop_regex"),
    ("ignore_eos", "ignore_eos"),
    ("min_new_tokens", "min_new_tokens"),
    ("seed", "sampling_seed"),
];
fn object(value: Option<&Value>, name: &str) -> Result<Map<String, Value>> {
    match value {
        None | Some(Value::Null) => Ok(Map::new()),
        Some(Value::Object(map)) => Ok(map.clone()),
        _ => Err(invalid(format!("{name} must be an object"))),
    }
}
fn grammar_value(key: &str, value: Value) -> Result<Value> {
    match value {
        Value::Null => Ok(Value::Null),
        Value::String(value) if value.is_empty() => Ok(Value::Null),
        Value::String(value) => Ok(Value::String(value)),
        value @ Value::Object(_) if key == "json_schema" || key == "structural_tag" => {
            Ok(json!(value.to_string()))
        }
        _ => Err(invalid(format!(
            "{key} requires a string{}",
            if key == "json_schema" || key == "structural_tag" {
                " or object"
            } else {
                ""
            }
        ))),
    }
}
fn set_grammar(sampling: &mut Map<String, Value>, key: &str, value: Value) -> Result<()> {
    let value = grammar_value(key, value)?;
    if value.is_null() {
        return Ok(());
    }
    if let Some(existing) = sampling.get(key).filter(|v| !v.is_null()) {
        // Compare JSON semantics as well as strings; key order is not a conflict.
        let same = existing == &value
            || ((key == "json_schema" || key == "structural_tag")
                && serde_json::from_str::<Value>(existing.as_str().unwrap_or(""))
                    .ok()
                    .zip(serde_json::from_str::<Value>(value.as_str().unwrap_or("")).ok())
                    .is_some_and(|(a, b)| a == b));
        if !same {
            return Err(invalid(format!("conflicting {key} constraints")));
        }
    } else {
        sampling.insert(key.into(), value);
    }
    Ok(())
}

/// Representation contract shared by native HTTP conversion and graph parsing.
/// Callers check again at each independently callable trust boundary.
pub fn validate_input_ids(request: &Map<String, Value>, ids: &Value) -> Result<()> {
    if request.get("messages").is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|v| !v.is_empty()))
        || request.get("tools").is_some_and(|v| !v.is_null() && v.as_array().is_none_or(|v| !v.is_empty()))
        || request.get("raw_text").is_some_and(|v| !v.is_null() && v != &json!(false))
        || request.get("chat_template_kwargs").is_some_and(|v| !v.is_null() && v.as_object().is_none_or(|v| !v.is_empty())) {
        return Err(invalid("input_ids cannot be combined with messages, tools or tokenization controls"));
    }
    if ids.as_array().is_none_or(|rows| rows.is_empty() || rows.iter().any(|v|
        v.as_u64().is_none_or(|v| v > i32::MAX as u64))) {
        return Err(invalid("input_ids must be a non-empty array of nonnegative int32 IDs"));
    }
    Ok(())
}

/// Keep the complete business request, normalize only shared fields, and never
/// reinterpret a custom model's media/layout fields. Nested sampling wins aliases.
pub fn normalize(payload: &Map<String, Value>) -> Result<Map<String, Value>> {
    normalize_owned(payload.clone())
}

/// Normalize a chat request under explicit protocol options.
pub fn normalize_with(
    payload: &Map<String, Value>,
    options: &NormalizeOptions,
) -> Result<Map<String, Value>> {
    normalize_owned_with(payload.clone(), options)
}

/// Consume a request already owned by the caller; normalization never needs
/// to duplicate unrelated token arrays, media trees or business extensions.
pub fn normalize_owned(request: Map<String, Value>) -> Result<Map<String, Value>> {
    normalize_owned_with(request, &NormalizeOptions::default())
}

pub fn normalize_owned_with(
    request: Map<String, Value>,
    options: &NormalizeOptions,
) -> Result<Map<String, Value>> {
    let mut merged = object(request.get("extra_body"), "extra_body")?;
    merged.extend(request);
    let mut request=merged;
    let messages = request
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| invalid("messages must be an array"))?;
    if messages.iter().any(|v| !v.is_object()) {
        return Err(invalid("each messages item must be an object"));
    }
    let mut kwargs = object(request.get("chat_template_kwargs"), "chat_template_kwargs")?;
    for key in [
        "messages",
        "conversation",
        "tokenize",
        "add_generation_prompt",
        "return_dict",
        "return_tensors",
        "continue_final_message",
    ] {
        if kwargs.contains_key(key) {
            return Err(invalid(
                "chat_template_kwargs cannot override tokenization controls",
            ));
        }
    }
    // Legacy callers may supply tools through template kwargs. Canonicalize them
    // once so templating and output policy see the same definitions.
    if !request.contains_key("tools") {
        if let Some(tools) = kwargs.get("tools") {
            request.insert("tools".into(), tools.clone());
        }
    }
    let tools = match request.get("tools") {
        None | Some(Value::Null) => vec![],
        Some(Value::Array(tools)) => tools.clone(),
        _ => return Err(invalid("tools must be an array")),
    };
    let mut names = HashSet::new();
    for tool in &tools {
        if tool["type"] != "function" {
            return Err(invalid("only function tools are supported"));
        }
        let function = tool
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| invalid("tool.function must be an object"))?;
        let name = function
            .get("name")
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
            .ok_or_else(|| invalid("tool.function.name must be a nonempty string"))?;
        if !names.insert(name.to_owned()) {
            return Err(invalid("duplicate tool function name"));
        }
        if function
            .get("parameters")
            .is_some_and(|v| !v.is_null() && !v.is_object())
        {
            return Err(invalid("tool parameters must be a JSON schema object"));
        }
        if function
            .get("strict")
            .is_some_and(|v| !v.is_null() && !v.is_boolean())
        {
            return Err(invalid("tool strict must be boolean"));
        }
        if function
            .get("defer_loading")
            .is_some_and(|v| !v.is_null() && !v.is_boolean())
            || tool
                .get("defer_loading")
                .is_some_and(|v| !v.is_null() && !v.is_boolean())
        {
            return Err(invalid("tool defer_loading must be boolean"));
        }
    }
    let choice = request
        .get("tool_choice")
        .filter(|v| !v.is_null())
        .cloned()
        .unwrap_or_else(|| json!(if tools.is_empty() { "none" } else { "auto" }));
    let selected = match &choice {
        Value::String(value) if ["auto", "none", "required"].contains(&value.as_str()) => None,
        Value::Object(value) if value.get("type").and_then(Value::as_str) == Some("function") => {
            let name = value
                .get("function")
                .and_then(|v| v.get("name"))
                .and_then(Value::as_str)
                .ok_or_else(|| invalid("tool_choice.function.name is required"))?;
            if !names.contains(name) {
                return Err(invalid("tool_choice references an undeclared function"));
            }
            Some(name.to_owned())
        }
        _ => return Err(invalid("invalid tool_choice")),
    };
    if tools.is_empty() && choice == "required" {
        return Err(invalid("tool_choice required needs tools"));
    }
    if request
        .get("parallel_tool_calls")
        .is_some_and(|v| !v.is_null() && !v.is_boolean())
    {
        return Err(invalid("parallel_tool_calls must be boolean"));
    }
    if request.get("tools").is_some() || request.get("tool_choice").is_some() {
        request.insert("tool_choice".into(), choice.clone());
        // Top-level policy is authoritative; templates cannot reactivate tools.
        let effective: Vec<_> = if options.preserve_all_tools_in_prompt {
            tools.clone()
        } else {
            tools
                .iter()
                .filter(|tool| {
                    choice != "none"
                        && selected
                            .as_ref()
                            .is_none_or(|name| tool["function"]["name"].as_str() == Some(name))
                })
                .cloned()
                .collect()
        };
        kwargs.insert(
            "tools".into(),
            if effective.is_empty() {
                Value::Null
            } else {
                json!(effective)
            },
        );
        kwargs.insert("tool_choice".into(), choice.clone());
    }
    if let Some(value) = request.get("reasoning_effort").filter(|v| !v.is_null()) {
        kwargs
            .entry("reasoning_effort".to_owned())
            .or_insert_with(|| value.clone());
    }
    if let Some(value) = request.get("parallel_tool_calls") {
        kwargs.insert("parallel_tool_calls".into(), value.clone());
    }
    if request.get("raw_text").and_then(Value::as_bool) == Some(true)
        && (!tools.is_empty() && choice != "none"
            || messages_have_tools(request.get("messages").unwrap()))
    {
        return Err(invalid(
            "raw_text cannot preserve tool definitions or tool history; use a chat template",
        ));
    }
    let mut sampling = object(request.get("sampling_params"), "sampling_params")?;
    for &(source, target) in SAMPLING_FIELDS {
        if let Some(value) = request.get(source).filter(|v| !v.is_null()) {
            sampling.entry(target).or_insert_with(|| value.clone());
        }
    }
    for key in GRAMMARS {
        if let Some(value) = sampling.remove(key) {
            set_grammar(&mut sampling, key, value)?;
        }
        if let Some(value) = request.remove(key) {
            set_grammar(&mut sampling, key, value)?;
        }
    }
    if let Some(format) = request.get("response_format").filter(|v| !v.is_null()) {
        match format.get("type").and_then(Value::as_str) {
            Some("text") => {}
            Some("json_object") => {
                set_grammar(&mut sampling, "json_schema", json!({"type":"object"}))?
            }
            Some("json_schema") => {
                let schema = format
                    .get("json_schema")
                    .and_then(|v| v.get("schema"))
                    .filter(|v| v.is_object())
                    .ok_or_else(|| {
                        invalid("response_format.json_schema.schema must be an object")
                    })?;
                set_grammar(&mut sampling, "json_schema", schema.clone())?;
            }
            _ => return Err(invalid("unsupported response_format type")),
        }
    }
    // Match SGLang's no-tool-parser fallback for required/named choices. An
    // explicit protocol adapter may already supply EBNF/structural_tag instead.
    if !options.preserve_all_tools_in_prompt
        && (choice == "required" || selected.is_some())
        && !GRAMMARS
            .iter()
            .any(|key| sampling.get(*key).is_some_and(|v| !v.is_null()))
    {
        let schema = json_tool_constraint(
            &tools,
            selected.as_deref(),
            request
                .get("parallel_tool_calls")
                .and_then(Value::as_bool)
                .unwrap_or(true),
        )?;
        set_grammar(&mut sampling, "json_schema", schema)?;
    }
    if !tools.is_empty() && choice != "none" {
        sampling.insert("skip_special_tokens".into(), json!(false));
    }
    if GRAMMARS
        .iter()
        .filter(|key| sampling.get(**key).is_some_and(|v| !v.is_null()))
        .count()
        > 1
    {
        return Err(invalid(
            "Only one of json_schema, regex, ebnf, or structural_tag can be set",
        ));
    }
    request.insert("sampling_params".into(), json!(sampling));
    if !kwargs.is_empty() || request.contains_key("chat_template_kwargs") {
        request.insert("chat_template_kwargs".into(), json!(kwargs));
    }
    Ok(request)
}
/// SGLang function_call.utils.get_json_schema_constraint's JSON fallback.
/// This is a wire protocol, not a model-specific algorithm. Native-tag formats
/// supply their own constraint through sampling_params via the business hook.
fn json_tool_constraint(tools: &[Value], selected: Option<&str>, parallel: bool) -> Result<Value> {
    let mut schemas = Vec::new();
    let mut definitions = Map::new();
    for tool in tools {
        let function = &tool["function"];
        if selected.is_some_and(|name| function["name"].as_str() != Some(name)) {
            continue;
        }
        let parameters = function
            .get("parameters")
            .filter(|value| !value.is_null() && **value != json!({}))
            .cloned()
            .unwrap_or_else(|| json!({"type":"object","properties":{}}));
        if selected.is_none() {
            if let Some(defs) = parameters.get("$defs") {
                for (name, value) in defs
                    .as_object()
                    .ok_or_else(|| invalid("tool $defs must be an object"))?
                {
                    if definitions
                        .get(name)
                        .is_some_and(|previous| previous != value)
                    {
                        return Err(invalid(format!("conflicting tool definition {name}")));
                    }
                    definitions.insert(name.clone(), value.clone());
                }
            }
        }
        schemas.push(
            json!({"properties":{"name":{"type":"string","enum":[function["name"]]},
            "parameters":parameters},"required":["name","parameters"]}),
        );
    }
    let items = if selected.is_some() {
        schemas
            .into_iter()
            .next()
            .ok_or_else(|| invalid("selected tool is absent"))?
    } else {
        json!({"type":"object","anyOf":schemas})
    };
    let mut schema = json!({"type":"array","minItems":1,"items":items});
    if !parallel {
        schema["maxItems"] = json!(1);
    }
    if !definitions.is_empty() {
        schema["$defs"] = json!(definitions);
    }
    Ok(schema)
}

fn messages_have_tools(messages: &Value) -> bool {
    messages.as_array().is_some_and(|messages| {
        messages.iter().any(|message| {
            message.get("tool_calls").is_some_and(|v| !v.is_null()) || message["role"] == "tool"
        })
    })
}
/// The request retains original OpenAI argument strings. Only template input
/// converts them to JSON objects, matching SGLang's strict history normalization.
pub fn template_messages(request: &Map<String, Value>) -> Result<Value> {
    let mut messages = request
        .get("messages")
        .cloned()
        .ok_or_else(|| invalid("missing messages"))?;
    for message in messages
        .as_array_mut()
        .ok_or_else(|| invalid("messages must be an array"))?
    {
        if message["role"] != "assistant" {
            continue;
        }
        if let Some(calls) = message.get_mut("tool_calls").filter(|v| !v.is_null()) {
            for call in calls
                .as_array_mut()
                .ok_or_else(|| invalid("tool_calls must be an array"))?
            {
                let function = call
                    .get_mut("function")
                    .and_then(Value::as_object_mut)
                    .ok_or_else(|| invalid("tool call requires function"))?;
                if let Some(Value::String(arguments)) = function.get("arguments") {
                    let parsed: Value = serde_json::from_str(arguments)
                        .map_err(|_| invalid("tool arguments must be valid JSON"))?;
                    if !parsed.is_object() {
                        return Err(invalid("tool arguments must be a JSON object"));
                    }
                    function.insert("arguments".into(), parsed);
                }
            }
        }
    }
    Ok(messages)
}
/// Custom input converters own their business edits. Fields they do not touch
/// survive from the original body (including future extension fields).
pub fn merge(
    original: &Map<String, Value>,
    converted: &Map<String, Value>,
) -> Result<Map<String, Value>> {
    merge_owned(original.clone(), converted.clone())
}
pub fn merge_owned(mut original: Map<String, Value>, converted: Map<String, Value>) -> Result<Map<String, Value>> {
    // Keep converter sampling defaults, but never lose explicit grammar fields.
    let mut sampling = object(original.get("sampling_params"), "sampling_params")?;
    sampling.extend(object(converted.get("sampling_params"), "sampling_params")?);
    original.extend(converted);
    original.insert("sampling_params".into(), json!(sampling));
    normalize_owned(original)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn tool(name: &str) -> Value {
        json!({"type":"function","function":{"name":name,"parameters":{"type":"object","properties":{"city":{"type":"string"}}}}})
    }
    fn request() -> Map<String, Value> {
        json!({"messages":[{"role":"user","content":"weather?"}],"tools":[tool("weather")]})
            .as_object()
            .unwrap()
            .clone()
    }
    #[test]
    fn full_request_is_preserved_and_normalization_is_idempotent() {
        let mut body = request();
        body.insert("model_extension".into(), json!({"layout":[1,2]}));
        body.insert("max_tokens".into(), json!(20));
        body.insert("max_completion_tokens".into(), json!(30));
        body.insert("seed".into(), json!(7));
        body.insert("sampling_params".into(), json!({"temperature":0.2}));
        let result = normalize(&body).unwrap();
        assert_eq!(
            result["sampling_params"],
            json!({"max_new_tokens":30,"temperature":0.2,"sampling_seed":7,"skip_special_tokens":false})
        );
        assert_eq!(result["tools"], body["tools"]);
        assert_eq!(result["model_extension"], body["model_extension"]);
        assert_eq!(normalize(&result).unwrap(), result);
        assert!(!body.contains_key("tool_choice"));
    }
    #[test]
    fn grammar_has_one_execution_location_and_conflicts_are_rejected() {
        let mut body = request();
        body.insert("response_format".into(),json!({"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}}));
        let result = normalize(&body).unwrap();
        assert_eq!(
            result["sampling_params"]["json_schema"],
            r#"{"type":"object"}"#
        );
        body.insert(
            "sampling_params".into(),
            json!({"json_schema":{"type":"object"}}),
        );
        assert_eq!(normalize(&body).unwrap(), result);
        body.insert("sampling_params".into(), json!({"regex":".*"}));
        assert!(normalize(&body).is_err());
        body.insert(
            "sampling_params".into(),
            json!({"json_schema":{"type":"array"}}),
        );
        assert!(normalize(&body).is_err());
        body.remove("response_format");
        body.remove("sampling_params");
        body.insert(
            "structural_tag".into(),
            json!({"type":"structural_tag","format":{}}),
        );
        let result = normalize(&body).unwrap();
        assert!(!result.contains_key("structural_tag"));
        assert!(result["sampling_params"]["structural_tag"].is_string());
    }
    #[test]
    fn tool_selection_changes_template_context_not_original_definitions() {
        let mut body = request();
        body.insert("tools".into(), json!([tool("weather"), tool("clock")]));
        body.insert(
            "tool_choice".into(),
            json!({"type":"function","function":{"name":"clock"}}),
        );
        let result = normalize(&body).unwrap();
        assert_eq!(result["tools"].as_array().unwrap().len(), 2);
        assert_eq!(
            result["chat_template_kwargs"]["tools"],
            json!([tool("clock")])
        );
        body.insert("tool_choice".into(), json!("none"));
        body.insert(
            "chat_template_kwargs".into(),
            json!({"tools":[tool("override")]}),
        );
        assert!(normalize(&body).unwrap()["chat_template_kwargs"]["tools"].is_null());
    }
    #[test]
    fn history_arguments_are_normalized_only_for_template_input() {
        let mut body = request();
        body.insert("messages".into(),json!([
            {"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"weather","arguments":"{\"city\":\"北京\"}"}}]},
            {"role":"tool","tool_call_id":"call_1","name":"weather","content":"sunny"}]));
        let result = normalize(&body).unwrap();
        let messages = template_messages(&result).unwrap();
        assert_eq!(
            messages[0]["tool_calls"][0]["function"]["arguments"],
            json!({"city":"北京"})
        );
        assert!(result["messages"][0]["tool_calls"][0]["function"]["arguments"].is_string());
        assert_eq!(messages[1], body["messages"][1]);
        let mut invalid = result;
        invalid.get_mut("messages").unwrap()[0]["tool_calls"][0]["function"]["arguments"] =
            json!("[]");
        assert!(template_messages(&invalid).is_err());
    }
    #[test]
    fn invalid_tool_requests_are_not_silently_downgraded() {
        for (key, value) in [
            ("tools", json!({})),
            ("tools", json!([tool("x"), tool("x")])),
            (
                "tool_choice",
                json!({"type":"function","function":{"name":"missing"}}),
            ),
            ("tool_choice", json!("invalid")),
            ("parallel_tool_calls", json!("true")),
            ("raw_text", json!(true)),
            ("chat_template_kwargs", json!({"tokenize":false})),
        ] {
            let mut body = request();
            body.insert(key.into(), value);
            assert!(normalize(&body).is_err(), "accepted {key}");
        }
    }
    #[test]
    fn custom_converter_retains_extensions_tools_and_grammar() {
        let mut original = request();
        original.insert(
            "sampling_params".into(),
            json!({"json_schema":{"type":"object"}}),
        );
        let converted = json!({"messages":[{"role":"user","content":"adapted"}],"sampling_params":{"max_new_tokens":10},"media_layout":[4]});
        let result = merge(&original, converted.as_object().unwrap()).unwrap();
        assert_eq!(result["messages"], converted["messages"]);
        assert_eq!(result["tools"], original["tools"]);
        assert_eq!(result["sampling_params"]["max_new_tokens"], 10);
        assert!(result["sampling_params"]["json_schema"].is_string());
        assert_eq!(result["media_layout"], json!([4]));
    }

    #[test]
    fn resolve_initial_in_reasoning_respects_template_kwargs_and_effort() {
        let obj = |v: Value| v.as_object().unwrap().clone();
        assert!(resolve_initial_in_reasoning(&obj(json!({})), None));
        assert!(!resolve_initial_in_reasoning(&obj(json!({})), Some(false)));
        assert!(!resolve_initial_in_reasoning(
            &obj(json!({"reasoning_effort": "none"})),
            Some(true),
        ));
        assert!(!resolve_initial_in_reasoning(
            &obj(json!({"reasoning_effort": "minimal"})),
            Some(true),
        ));
        assert!(resolve_initial_in_reasoning(
            &obj(json!({"reasoning_effort": "high"})),
            Some(false),
        ));
        assert!(!resolve_initial_in_reasoning(
            &obj(json!({"chat_template_kwargs": {"enable_thinking": false}})),
            Some(true),
        ));
        assert!(resolve_initial_in_reasoning(
            &obj(json!({"chat_template_kwargs": {"thinking": true}, "reasoning_effort": "none"})),
            Some(false),
        ));
        assert!(!resolve_initial_in_reasoning(
            &obj(json!({"thinking": false})),
            Some(true),
        ));
    }
}

/// Select output framing from the actual request contract, never a model name.
pub fn output_protocol(
    request: &Map<String, Value>,
    declared: Option<crate::tool_output::ToolProtocol>,
) -> Result<(Option<crate::tool_output::ToolProtocol>, Vec<String>, bool)> {
    let request = normalize_owned(output_request(request)?)?;
    output_protocol_normalized(&request, declared)
}
/// Output policy depends only on shared chat controls, never model tensors or
/// unrelated business payload. Keep this dependency projection beside normalize
/// so all output consumers use exactly the same validation and precedence.
pub fn output_request(request: &Map<String, Value>) -> Result<Map<String, Value>> {
    fn selected(request: &Map<String, Value>) -> Map<String, Value> {
        request.iter().filter(|(name, _)| matches!(name.as_str(),
            "messages" | "tools" | "tool_choice" | "parallel_tool_calls" |
            "raw_text" | "chat_template_kwargs" | "sampling_params" | "response_format" |
            "reasoning_effort" | "thinking")
            || GRAMMARS.contains(&name.as_str())
            || SAMPLING_FIELDS.iter().any(|(source, _)| *source == name.as_str()))
            .map(|(name, value)| (name.clone(), value.clone())).collect()
    }
    let mut fields = selected(request);
    match request.get("extra_body") {
        None | Some(Value::Null) => {},
        Some(Value::Object(extra)) => { fields.insert("extra_body".into(), Value::Object(selected(extra))); },
        _ => return Err(invalid("extra_body must be an object")),
    }
    Ok(fields)
}
/// Resolve whether an assistant turn begins inside an implicit reasoning block
/// from standard request controls (`chat_template_kwargs.{thinking,enable_thinking}`,
/// `reasoning_effort`, or top-level `thinking`). Falls back to `default_value`
/// (or `true` when omitted).
pub fn resolve_initial_in_reasoning(
    request: &Map<String, Value>,
    default_value: Option<bool>,
) -> bool {
    let effort_from = |obj: &Map<String, Value>| -> Option<bool> {
        let raw = obj.get("reasoning_effort")?.as_str()?.trim();
        match raw {
            "none" | "minimal" => Some(false),
            "low" | "medium" | "high" | "xhigh" | "max" => Some(true),
            _ => None,
        }
    };
    let containers = [
        Some(request),
        request.get("extra_body").and_then(Value::as_object),
    ];
    for container in containers.into_iter().flatten() {
        if let Some(kwargs) = container.get("chat_template_kwargs").and_then(Value::as_object) {
            for key in ["thinking", "enable_thinking"] {
                if let Some(val) = kwargs.get(key).filter(|v| !v.is_null()) {
                    if let Some(b) = val.as_bool() {
                        return b;
                    }
                }
            }
            if let Some(enabled) = effort_from(kwargs) {
                return enabled;
            }
        }
        if let Some(enabled) = effort_from(container) {
            return enabled;
        }
        if let Some(b) = container.get("thinking").and_then(Value::as_bool) {
            return b;
        }
    }
    default_value.unwrap_or(true)
}

pub(crate) fn output_protocol_normalized(
    request: &Map<String, Value>,
    declared: Option<crate::tool_output::ToolProtocol>,
) -> Result<(Option<crate::tool_output::ToolProtocol>, Vec<String>, bool)> {
    let tools = request
        .get("tools")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let choice = request.get("tool_choice").cloned().unwrap_or(json!("none"));
    let parallel = request
        .get("parallel_tool_calls")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    if tools.is_empty() || choice == "none" {
        return Ok((None, vec![], parallel));
    }
    let selected = choice
        .get("function")
        .and_then(|v| v.get("name"))
        .and_then(Value::as_str);
    let names = tools
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .filter(|name| selected.is_none_or(|selected| selected == *name))
        .map(str::to_owned)
        .collect();
    if choice == "required" || selected.is_some() {
        let expected = json_tool_constraint(&tools, selected, parallel)?;
        if request["sampling_params"]["json_schema"]
            .as_str()
            .and_then(|s| serde_json::from_str::<Value>(s).ok())
            .as_ref()
            == Some(&expected)
        {
            return Ok((
                Some(crate::tool_output::ToolProtocol::JsonArray),
                names,
                parallel,
            ));
        }
    }
    let mut protocol = declared.ok_or_else(|| {
        invalid("active tools require an explicit output tool_protocol; no model-name inference")
    })?;
    protocol.validate()?;
    protocol.bind_tools(&tools)?;
    Ok((Some(protocol), names, parallel))
}
